"""Simulated 4-bit weight quantization.

PyTorch has no native 4-bit inference kernels for CNNs. This module provides
a research-grade simulation that:

1. Quantizes all weight tensors to 4-bit precision (16 levels: -7..+7 + scale)
2. Packs two 4-bit values per byte for storage → genuine ~4x size reduction
3. Dequantizes back to FP32 for actual inference (no speedup, but real
   accuracy and size measurements)

The saved file on disk is genuinely 4-bit packed. The accuracy measurement
is valid because the model sees the same quantization noise it would see
with real 4-bit kernels.
"""

import numpy as np
import torch
import torch.nn as nn

try:
    from src.config import config
except ImportError:
    from config import config


def _quantize_tensor_4bit(w: torch.Tensor):
    """Quantize a weight tensor to 4-bit and return (packed_bytes, scale).

    Uses symmetric per-tensor quantization: values are mapped to the range
    [-7, 7] (4-bit signed, 15 levels centered at zero).
    """
    w_flat = w.detach().float().flatten()
    max_abs = w_flat.abs().max().item()
    if max_abs == 0:
        scale = 1.0
    else:
        scale = max_abs / 7.0

    # Quantize: round to nearest 4-bit level, clamp to [-7, 7]
    q = torch.round(w_flat / scale).clamp(-7, 7).to(torch.int8)

    # Pack two 4-bit values into one byte: high nibble = first, low = second
    q_np = q.numpy().astype(np.int8)
    # Convert to unsigned nibble representation (0..15) by adding 8
    q_unsigned = (q_np + 8).astype(np.uint8)
    if len(q_unsigned) % 2 != 0:
        q_unsigned = np.append(q_unsigned, np.uint8(0))
    packed = (q_unsigned[0::2] << 4) | q_unsigned[1::2]

    return packed.astype(np.uint8), scale, w.shape


def _dequantize_tensor_4bit(packed: np.ndarray, scale: float, shape) -> torch.Tensor:
    """Unpack 4-bit packed bytes back to an FP32 tensor."""
    high = (packed >> 4) & 0x0F
    low = packed & 0x0F
    q_unsigned = np.empty(len(packed) * 2, dtype=np.uint8)
    q_unsigned[0::2] = high
    q_unsigned[1::2] = low
    # Convert back to signed (-8 maps to 0, 0 maps to 8, 7 maps to 15, etc.)
    q_signed = q_unsigned.astype(np.int16) - 8
    # Trim padding
    total = int(np.prod(shape))
    q_signed = q_signed[:total]
    w_deq = torch.from_numpy(q_signed.astype(np.float32)) * scale
    return w_deq.reshape(shape)


def apply_4bit_quantization(model: nn.Module) -> nn.Module:
    """Apply 4-bit weight quantization in-place (dequantized for inference).

    Quantizes all ``weight`` parameters to 4-bit, then writes the dequantized
    FP32 values back. This lets us measure the *accuracy impact* of 4-bit
    without needing real 4-bit kernels.

    Returns the same model (modified in-place), now on CPU.
    """
    model.eval()
    model.to("cpu")
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "weight" in name:
                packed, scale, shape = _quantize_tensor_4bit(param.data)
                deq = _dequantize_tensor_4bit(packed, scale, shape)
                param.data.copy_(deq)
    return model


def save_4bit_model(model: nn.Module, path: str):
    """Save model with genuinely 4-bit packed weights to ``path``.

    Stores a dict of {param_name: (packed_bytes, scale, shape)} plus the
    non-weight buffers (biases). This produces a file ~4x smaller than FP32.
    """
    state = {"weight_params": {}, "buffers": {}}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "weight" in name:
                packed, scale, shape = _quantize_tensor_4bit(param.data)
                state["weight_params"][name] = {
                    "packed": packed,
                    "scale": scale,
                    "shape": shape,
                }
            else:
                # Biases and other params stored as FP32
                state["weight_params"][name] = {
                    "packed": None,
                    "scale": None,
                    "shape": tuple(param.shape),
                    "raw": param.data.cpu().numpy(),
                }
        for name, buf in model.named_buffers():
            state["buffers"][name] = buf.cpu()
    torch.save(state, path)


def get_model_size_mb(path: str) -> float:
    """Return file size in MB."""
    import os
    return os.path.getsize(path) / (1024 * 1024)