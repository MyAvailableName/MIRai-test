import torch
import torch.nn as nn


def quantize_int8(model, group_size=128):
    """
    Apply int8 weight-only quantization to all linear layers using torchao.
    Modifies the model in-place and returns it.
    """
    from torchao.quantization import quantize_, Int8WeightOnlyConfig
    quantize_(model, Int8WeightOnlyConfig(group_size=group_size))
    return model


def replace_with_4bit_linear(module, mode="nf4", compute_dtype=torch.float16):
    """
    Recursively replace every nn.Linear with a bitsandbytes Linear4bit layer.
    Weights are copied on CPU before the swap; the caller is responsible for
    moving the module to the target device afterwards.

    Args:
        module: the model (or sub-module) to process
        mode: NF4 quantization type — "nf4" (default) or "fp4"
        compute_dtype: dtype used during the forward pass computation
    """
    import bitsandbytes as bnb

    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            new_layer = bnb.nn.Linear4bit(
                child.in_features,
                child.out_features,
                bias=child.bias is not None,
                compute_dtype=compute_dtype,
                compress_statistics=True,
                quant_type=mode,
            )
            new_layer.weight.data = child.weight.data.cpu()
            if child.bias is not None:
                new_layer.bias.data = child.bias.data.cpu()
            setattr(module, name, new_layer)
        else:
            replace_with_4bit_linear(child, mode, compute_dtype)

    return module


def quantize_int4_bnb(model, device, mode="nf4", compute_dtype=torch.float16):
    """
    Quantize all linear layers to 4-bit NF4 using bitsandbytes.

    Moves the model to CPU for the layer swap, then back to device.
    This avoids CUDA OOM during the replacement loop.

    Args:
        model: model to quantize (modified in-place)
        device: target device string, e.g. "cuda:0"
        mode: NF4 type, "nf4" or "fp4"
        compute_dtype: forward-pass compute dtype

    Returns:
        quantized model on the target device
    """
    model = model.cpu()
    model = replace_with_4bit_linear(model, mode=mode, compute_dtype=compute_dtype)
    return model.to(device)
