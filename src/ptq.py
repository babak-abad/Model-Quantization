import warnings

import torch
import torch.quantization as quant
from torch.quantization import get_default_qconfig

# Silence the PyTorch-internal deprecation notice about `reduce_range`
# (it is emitted by the default fbgemm observers and is out of our control).
warnings.filterwarnings("ignore", message=".*reduce_range will be deprecated.*")

try:
    from src.config import config
except ImportError:
    from config import config


def apply_ptq_static(model, calib_loader):
    """Post-Training Static Quantization (int8, weights + activations).

    Uses calibration data to determine activation ranges, then converts to
    a real int8 model via the ``fbgemm`` CPU backend.
    """
    pc = config.ptq
    mc = config.model
    backend = pc.backend
    quant.backend_default = backend
    model.qconfig = get_default_qconfig(backend)

    quant.fuse_modules(model, mc.fuse_modules, inplace=True)

    model.eval()
    quant.prepare(model, inplace=True)

    with torch.no_grad():
        for images, _ in calib_loader:
            model(images)

    quant.convert(model, inplace=True)
    # The fbgemm backend only provides CPU int8 kernels — keep the converted
    # model on CPU so callers cannot accidentally trigger a CUDA segfault.
    model.to("cpu")
    return model


# Backward-compatible alias
apply_ptq = apply_ptq_static


def apply_ptq_dynamic(model):
    """Post-Training Dynamic Quantization (int8 weights, FP32 activations).

    Quantizes only the weights of ``config.ptq.dynamic_layers`` (default:
    ``nn.Linear``) to int8. Activations are quantized dynamically at runtime.
    No calibration data needed — simpler but less aggressive than static PTQ.

    Dynamic quantization works best on models dominated by Linear/RNN layers.
    For CNNs, only the FC layers get quantized; Conv layers remain FP32.
    """
    pc = config.ptq
    model.eval()
    quantized_model = quant.quantize_dynamic(
        model,
        qconfig_spec=pc.dynamic_layers,
        dtype=torch.qint8,
    )
    # Dynamic quantization produces a CPU model
    quantized_model.to("cpu")
    return quantized_model
