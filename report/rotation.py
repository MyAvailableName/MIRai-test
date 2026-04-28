import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_hadamard_matrix(n):
    """
    Recursively builds a normalized n×n Hadamard matrix.
    n must be a positive power of 2.
    """
    assert n > 0 and (n & (n - 1)) == 0, "n must be a positive power of 2"
    if n == 1:
        return torch.ones(1, 1)
    H_half = get_hadamard_matrix(n // 2)
    H = torch.stack([
        torch.cat([H_half,  H_half], dim=1),
        torch.cat([H_half, -H_half], dim=1),
    ]).view(n, n)
    return H / math.sqrt(2)


def create_block_diag_hadamard(n, block_size=32):
    """
    Block-diagonal rotation: each block_size×block_size block along the diagonal
    is a Hadamard matrix. Dimensions within a block are mixed; different blocks
    are independent (cheaper to store than full Hadamard).

    n must be divisible by block_size, and block_size must be a power of 2.
    """
    assert n % block_size == 0, "n must be divisible by block_size"
    H_block = get_hadamard_matrix(block_size)
    R = torch.zeros(n, n)
    for i in range(0, n, block_size):
        R[i:i + block_size, i:i + block_size] = H_block
    return R


def create_pairwise_rotation(n):
    """
    Two-pass butterfly rotation built from 2×2 Hadamard blocks.

    Pass 1 rotates even adjacent pairs: (0,1), (2,3), (4,5), ...
    Pass 2 rotates odd  adjacent pairs: (1,2), (3,4), (5,6), ...

    The composition R = R2 @ R1 is orthogonal and has at most 4 non-zero
    entries per row — more mixing than block-diagonal (which never crosses
    block boundaries) while using far less memory than full Hadamard.

    n must be even.
    """
    assert n % 2 == 0, "n must be even"
    H2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]]) / math.sqrt(2)

    R1 = torch.eye(n)
    for i in range(0, n - 1, 2):
        R1[i:i + 2, i:i + 2] = H2

    R2 = torch.eye(n)
    for i in range(1, n - 1, 2):
        R2[i:i + 2, i:i + 2] = H2

    return R2 @ R1  # compose: first R1 then R2


class RotatedFFN(nn.Module):
    """
    Drop-in replacement for an FFN block that pre-applies a rotation H to its input.

    The rotation is absorbed into the weight matrices at construction time:
        w1.weight ← original_w1.weight @ H
        w3.weight ← original_w3.weight @ H
        w2.weight ← unchanged

    At runtime, the forward pass applies H to the input activations and then
    runs the standard SwiGLU: w2(silu(w1(x_rot)) * w3(x_rot)).

    H is stored as a buffer (accessible as self.H) but does not require grad.
    """

    def __init__(self, original_ffn, H):
        super().__init__()
        dev = original_ffn.w1.weight.device
        dtype = original_ffn.w1.weight.dtype

        self.w1 = nn.Linear(original_ffn.w1.in_features,  original_ffn.w1.out_features,  bias=False)
        self.w2 = nn.Linear(original_ffn.w2.in_features,  original_ffn.w2.out_features,  bias=False)
        self.w3 = nn.Linear(original_ffn.w3.in_features,  original_ffn.w3.out_features,  bias=False)

        for layer in (self.w1, self.w2, self.w3):
            layer.to(device=dev, dtype=dtype)

        with torch.no_grad():
            H = H.to(device=dev, dtype=dtype)
            self.w1.weight.data = original_ffn.w1.weight.data @ H
            self.w2.weight.data = original_ffn.w2.weight.data.clone()
            self.w3.weight.data = original_ffn.w3.weight.data @ H

        self.register_buffer("H", H)

    def forward(self, x):
        x_rot = x @ self.H.to(dtype=x.dtype)
        return self.w2(F.silu(self.w1(x_rot)) * self.w3(x_rot))


def apply_rotation_to_ffn(model, H):
    """
    Replace every feed_forward layer in the model with a RotatedFFN.
    Modifies model in-place and returns it.

    Works with any rotation matrix H produced by get_hadamard_matrix,
    create_block_diag_hadamard, or create_pairwise_rotation.
    """
    for layer in model.model.layers:
        layer.feed_forward = RotatedFFN(layer.feed_forward, H)
    return model
