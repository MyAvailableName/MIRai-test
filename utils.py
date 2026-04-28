import torch
import torch.nn.functional as F
from tqdm import tqdm


class ActivationStats:
    """Accumulates per-channel activation statistics for outlier detection."""

    def __init__(self):
        self.max_abs = None
        self.mean = None
        self.n_samples = 0

    def update(self, tensor):
        # Flatten batch and sequence dims, keep channel dim last
        data = tensor.abs().view(-1, tensor.shape[-1]) if tensor.dim() == 3 else tensor.abs()
        current_max = data.max(dim=0).values.cpu()
        current_mean = data.mean(dim=0).cpu()

        if self.max_abs is None:
            self.max_abs = current_max
            self.mean = current_mean
        else:
            self.max_abs = torch.maximum(self.max_abs, current_max)
            total = self.n_samples + data.shape[0]
            self.mean = (self.mean * self.n_samples + current_mean * data.shape[0]) / total

        self.n_samples += data.shape[0]

    def get_outliers(self, threshold=6.0):
        """Returns (indices, ratio) where max/mean ratio exceeds threshold."""
        if self.max_abs is None:
            return [], None
        ratio = self.max_abs / (self.mean + 1e-5)
        return torch.where(ratio > threshold)[0].tolist(), ratio


def analyze_model_with_activations(model, encodings, device, layers_to_watch=5):
    """
    Single-pass evaluation: returns perplexity, per-layer activation stats, and logits.

    Returns:
        ppl: scalar tensor
        activation_stats: dict mapping "layer_i_self_attn" / "layer_i_ffn" -> ActivationStats
        logits: list of float32 CPU tensors, one per sliding window
    """
    model.eval()
    activation_stats = {}
    logits_store = []
    hooks = []

    def make_hook(name):
        def hook_fn(module, input, output):
            if name not in activation_stats:
                activation_stats[name] = ActivationStats()
            act = output[0] if isinstance(output, tuple) else output
            activation_stats[name].update(act)
        return hook_fn

    for i in range(layers_to_watch):
        if i >= len(model.model.layers):
            break
        layer = model.model.layers[i]
        if hasattr(layer, "self_attn"):
            hooks.append(layer.self_attn.register_forward_hook(make_hook(f"layer_{i}_self_attn")))
        ff = getattr(layer, "feed_forward", getattr(layer, "mlp", None))
        if ff:
            hooks.append(ff.register_forward_hook(make_hook(f"layer_{i}_ffn")))

    max_length, stride = 1024, 512
    seq_len = encodings.input_ids.size(1)
    nll_sum, n_tokens, prev_end_loc = 0.0, 0, 0

    try:
        for begin_loc in tqdm(range(0, seq_len, stride)):
            end_loc = min(begin_loc + max_length, seq_len)
            trg_len = end_loc - prev_end_loc
            input_ids = encodings.input_ids[:, begin_loc:end_loc].to(device)
            target_ids = input_ids.clone()
            target_ids[:, :-trg_len] = -100

            with torch.no_grad():
                outputs = model(input_ids, labels=target_ids)
                logits_store.append(outputs.logits.detach().float().cpu())
                num_loss_tokens = (target_ids != -100).sum().item() - target_ids.size(0)
                nll_sum += outputs.loss * num_loss_tokens
                n_tokens += num_loss_tokens

            prev_end_loc = end_loc
            if end_loc == seq_len:
                break
    finally:
        for h in hooks:
            h.remove()

    ppl = torch.exp(nll_sum / n_tokens)
    return ppl, activation_stats, logits_store


def perplexity(nll_sum, n_tokens):
    return torch.exp(nll_sum / n_tokens)


def kl_divergence(q_logits, p_logits):
    """KL(p ‖ q) — how much the modified model q diverges from original p."""
    p_probs = torch.softmax(p_logits, dim=-1)
    q_log_probs = torch.log_softmax(q_logits, dim=-1)
    return (p_probs * (torch.log(p_probs + 1e-10) - q_log_probs)).sum(dim=-1).mean().item()


def evaluate(orig_logits, model, encodings, orig_ppl, device, max_length=1024, stride=512):
    """
    Compute PPL and KL divergence for a modified model against cached original logits.

    Args:
        orig_logits: list of float32 CPU tensors from analyze_model_with_activations
        model: the modified / quantized / pruned model to evaluate
        encodings: tokenizer output (has .input_ids)
        orig_ppl: baseline perplexity scalar
        device: target device string

    Returns:
        dict with keys: ppl_original, ppl_modified, kl_divergence
    """
    model.eval()
    seq_len = encodings.input_ids.size(1)
    kl_sum, n_batches, nll_sum, n_tokens, prev_end_loc = 0.0, 0, 0.0, 0, 0

    for window_idx, begin_loc in enumerate(range(0, seq_len, stride)):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc
        input_ids = encodings.input_ids[:, begin_loc:end_loc].to(device)
        target_ids = input_ids.clone()
        target_ids[:, :-trg_len] = -100

        with torch.no_grad():
            q_output = model(input_ids, labels=target_ids)
            p_logits = orig_logits[window_idx].to(device)
            valid_mask = target_ids != -100
            kl_sum += kl_divergence(q_output.logits[valid_mask], p_logits[valid_mask])
            n_batches += 1
            num_loss_tokens = (target_ids != -100).sum().item() - target_ids.size(0)
            nll_sum += q_output.loss * num_loss_tokens
            n_tokens += num_loss_tokens

        prev_end_loc = end_loc
        if end_loc == seq_len:
            break

    return {
        "ppl_original": orig_ppl,
        "ppl_modified": perplexity(nll_sum, n_tokens),
        "kl_divergence": kl_sum / n_batches,
    }


def calculate_size_mb(model, bits_per_param, group_size=128, rotation_matrix=None):
    """
    Report model size in MB with a breakdown of quantization and rotation overhead.

    Args:
        model: PyTorch model
        bits_per_param: 16 for fp16/bf16, 8 for int8, 4 for int4
        group_size: group size used in group-wise quantization (default 128)
        rotation_matrix: optional tensor; its storage cost is added as overhead

    Returns:
        dict:
            model_mb          — weight bytes only
            quant_overhead_mb — scale/zero-point storage for group-wise quant
            rotation_overhead_mb — rotation matrix bytes (float16)
            total_mb          — sum of all three
            compression_vs_fp16 — ratio relative to fp16 baseline
    """
    total_params = sum(p.numel() for p in model.parameters())

    model_bytes = total_params * bits_per_param / 8

    # Scale + zero-point per quantization group (float16, 2 bytes each)
    quant_overhead = 0.0
    if bits_per_param < 16:
        n_groups = total_params / group_size
        bytes_per_group = 2  # float16 scale
        if bits_per_param == 4:
            bytes_per_group *= 2  # add float16 zero-point for int4
        quant_overhead = n_groups * bytes_per_group

    # Rotation matrix stored in float16
    rot_overhead = rotation_matrix.numel() * 2 if rotation_matrix is not None else 0.0

    total_bytes = model_bytes + quant_overhead + rot_overhead
    fp16_bytes = total_params * 2  # baseline for compression ratio

    return {
        "model_mb": model_bytes / (1024 ** 2),
        "quant_overhead_mb": quant_overhead / (1024 ** 2),
        "rotation_overhead_mb": rot_overhead / (1024 ** 2),
        "total_mb": total_bytes / (1024 ** 2),
        "compression_vs_fp16": fp16_bytes / total_bytes,
    }
