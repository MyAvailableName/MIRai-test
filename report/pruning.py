import torch
from tqdm import tqdm


def apply_random_mask(model, sparsity):
    """
    Randomly zero out `sparsity` fraction of weights in all FFN linear layers.

    Returns a dict of original weight tensors so you can call restore_weights later.
    """
    saved = {}
    for name, param in model.named_parameters():
        if "feed_forward" in name and "weight" in name:
            saved[name] = param.data.clone()
            mask = torch.rand_like(param.data) > sparsity
            param.data.mul_(mask.float())
    return saved


def magnitude_pruning(model, sparsity):
    """
    Zero out the lowest-magnitude `sparsity` fraction of weights in FFN layers
    (unstructured pruning — individual weights, not whole neurons).

    Returns saved weights for restore_weights.
    """
    saved = {}
    for name, param in model.named_parameters():
        if "feed_forward" in name and "weight" in name:
            saved[name] = param.data.clone()
            abs_weights_f32 = param.data.abs().to(torch.float32)
            threshold = torch.quantile(abs_weights_f32.view(-1), sparsity).to(param.dtype)
            mask = param.data.abs() >= threshold
            param.data.mul_(mask.float())
    return saved


def structured_pruning_ffn(model, sparsity):
    """
    Structured neuron pruning for FFN layers.

    Importance of each intermediate neuron is estimated as the sum of L2 norms
    of its row in w1 and w3 (the gating and up-projection matrices).
    The lowest-importance `sparsity` fraction of neurons is removed by zeroing
    the corresponding rows in w1 and w3 and the corresponding columns in w2.

    Returns saved weights for restore_weights.
    """
    saved = {}

    for layer in model.model.layers:
        ffn = layer.feed_forward

        for attr in ("w1", "w2", "w3"):
            w = getattr(ffn, attr)
            key = f"{id(ffn)}.{attr}"
            saved[key] = w.weight.data.clone()

        importance = ffn.w1.weight.data.norm(dim=1) + ffn.w3.weight.data.norm(dim=1)
        n_prune = int(importance.size(0) * sparsity)
        prune_idx = importance.argsort()[:n_prune]

        with torch.no_grad():
            ffn.w1.weight.data[prune_idx] = 0.0
            ffn.w3.weight.data[prune_idx] = 0.0
            ffn.w2.weight.data[:, prune_idx] = 0.0

    return saved


def profile_ffn_intermediate_activations(model, encodings, device, n_layers=None):
    """
    Collect mean absolute activations of each intermediate FFN neuron
    (u = silu(w1(x)) * w3(x)) by hooking the input to w2.

    Returns:
        dict mapping layer_index -> float32 CPU tensor of shape [intermediate_size]
    """
    if n_layers is None:
        n_layers = len(model.model.layers)

    mean_u = {}
    n_seen = {}
    hooks = []

    def make_hook(i):
        def hook_fn(module, input, output):
            # input[0]: [batch, seq_len, intermediate_size]
            batch_mean = input[0].detach().float().abs().mean(dim=(0, 1)).cpu()
            if i not in mean_u:
                mean_u[i] = batch_mean
                n_seen[i] = 1
            else:
                mean_u[i] = (mean_u[i] * n_seen[i] + batch_mean) / (n_seen[i] + 1)
                n_seen[i] += 1
        return hook_fn

    model.eval()
    for i in range(min(n_layers, len(model.model.layers))):
        ffn = getattr(model.model.layers[i], "feed_forward", None)
        if ffn and hasattr(ffn, "w2"):
            hooks.append(ffn.w2.register_forward_hook(make_hook(i)))

    max_length, stride = 1024, 512
    seq_len = encodings.input_ids.size(1)
    prev_end_loc = 0

    try:
        for begin_loc in tqdm(range(0, seq_len, stride), desc="Profiling intermediates"):
            end_loc = min(begin_loc + max_length, seq_len)
            input_ids = encodings.input_ids[:, begin_loc:end_loc].to(device)
            with torch.no_grad():
                model(input_ids)
            prev_end_loc = end_loc
            if end_loc == seq_len:
                break
    finally:
        for h in hooks:
            h.remove()

    return mean_u


def selective_structured_pruning_ffn(model, mean_u_per_layer, sparsity):
    """
    Structured pruning with activation-weighted importance score:

        score_i = mean_u_i * ||w2[:, i]||_2

    where mean_u_i is the mean absolute activation of intermediate neuron i
    (from profile_ffn_intermediate_activations) and ||w2[:, i]|| is the L2 norm
    of the corresponding column in the down-projection matrix.

    Neurons with the lowest scores are zeroed out across w1, w3 (rows) and w2 (columns).

    Args:
        mean_u_per_layer: dict from profile_ffn_intermediate_activations()
        sparsity: fraction of neurons to prune per layer

    Returns saved weights for restore_weights.
    """
    saved = {}

    for i, layer in enumerate(model.model.layers):
        ffn = getattr(layer, "feed_forward", None)
        if ffn is None:
            continue

        for attr in ("w1", "w2", "w3"):
            key = f"{id(ffn)}.{attr}"
            saved[key] = getattr(ffn, attr).weight.data.clone()

        mean_u = mean_u_per_layer.get(i)
        if mean_u is None:
            continue

        w2_col_norms = ffn.w2.weight.data.float().norm(dim=0).cpu()  # [intermediate_size]
        score = mean_u * w2_col_norms

        n_prune = int(score.size(0) * sparsity)
        prune_idx = score.argsort()[:n_prune]

        with torch.no_grad():
            ffn.w1.weight.data[prune_idx] = 0.0
            ffn.w3.weight.data[prune_idx] = 0.0
            ffn.w2.weight.data[:, prune_idx] = 0.0

    return saved


def restore_weights(model, saved):
    """
    Restore weights from the dict returned by any pruning function.

    Works for both named-parameter keys (apply_random_mask, magnitude_pruning)
    and id-based keys (structured_pruning_ffn).
    """
    named = dict(model.named_parameters())
    for key, data in saved.items():
        if key in named:
            named[key].data.copy_(data)
            continue
        # structured pruning stores keys as f"{id(ffn)}.{attr}"
        obj_id_str, attr = key.rsplit(".", 1)
        obj_id = int(obj_id_str)
        for layer in model.model.layers:
            ffn = layer.feed_forward
            if id(ffn) == obj_id:
                getattr(ffn, attr).weight.data.copy_(data)
                break
