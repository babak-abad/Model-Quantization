"""Centralized configuration for the Model-Quantization project.

All hard-coded values that were previously scattered across modules live here.
Import the singleton ``config`` instance anywhere you need a setting:

    from src.config import config
    print(config.hyperparams.epochs)
"""

import torch
import torch.nn as nn
from dataclasses import dataclass, field
from typing import List, Tuple, Set


# --------------------------------------------------------------------------- #
# Shared training / learning hyperparameters
# --------------------------------------------------------------------------- #
@dataclass
class TrainingHyperparameters:
    """Single source of truth for batch size and learning hyperparameters.

    These values are shared across every training stage (FP32 baseline, QAT)
    and evaluation so that the batch size, learning rate, schedule, etc. never
    drift out of sync between modules.
    """

    batch_size: int = 64
    epochs: int = 10
    lr: float = 1e-3
    scheduler_factor: float = 0.1
    scheduler_patience: int = 3
    grad_clip: float = 1.0


# --------------------------------------------------------------------------- #
# Data pipeline
# --------------------------------------------------------------------------- #
@dataclass
class DataConfig:
    data_dir: str = "./data"
    val_split: float = 0.2          # fraction of the dataset used for validation
    calib_samples: int = 200        # number of calibration images for PTQ
    calib_batch_size: int = 32
    # Windows + CUDA can BSOD when DataLoader spawns many worker processes.
    # Keep this at 0 unless you've confirmed stability on your machine.
    num_workers: int = 0
    pin_memory: bool = False          # auto-enabled for CUDA in get_dataloaders
    persistent_workers: bool = False  # only takes effect when num_workers > 0
    drop_last: bool = True            # drop irregular final batch (training)
    image_size: Tuple[int, int] = (128, 128)
    target_type: str = "category"
    download: bool = False
    # ImageNet normalization statistics (works well for transfer / general images)
    normalize_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    normalize_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- #
# Model architecture
# --------------------------------------------------------------------------- #
@dataclass
class ModelConfig:
    num_classes: int = 101
    input_channels: int = 3
    conv_channels: List[int] = field(default_factory=lambda: [32, 64, 128])
    fc_hidden: int = 256
    kernel_size: int = 3
    padding: int = 1
    # (conv → relu → maxpool) pairs, each pool halves spatial dims
    num_pool_layers: int = 3
    # Module groups to fuse during quantization
    fuse_modules: List[List[str]] = field(
        default_factory=lambda: [
            ["conv1", "relu1"],
            ["conv2", "relu2"],
            ["conv3", "relu3"],
            ["fc1", "relu4"],
        ]
    )

    def flattened_size(self, image_size: Tuple[int, int]) -> int:
        """Compute the flattened feature-map size after all conv/pool layers."""
        out_channels = self.conv_channels[-1]
        spatial = image_size[0] // (2 ** self.num_pool_layers)
        return out_channels * spatial * spatial


# --------------------------------------------------------------------------- #
# FP32 baseline training
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    checkpoint_filename: str = "fp32.pth"
    cpu_checkpoint_filename: str = "fp32_cpu.pth"


# --------------------------------------------------------------------------- #
# Post-Training Quantization (Static + Dynamic)
# --------------------------------------------------------------------------- #
@dataclass
class PTQConfig:
    backend: str = "fbgemm"
    # Layer types to quantize in dynamic PTQ (weights only, activations stay fp32)
    dynamic_layers: Set[type] = field(default_factory=lambda: {nn.Linear})


# --------------------------------------------------------------------------- #
# Quantization-Aware Training
# --------------------------------------------------------------------------- #
@dataclass
class QATConfig:
    backend: str = "fbgemm"


# --------------------------------------------------------------------------- #
# Half-precision GPU quantization (FP16 / BF16)
# --------------------------------------------------------------------------- #
@dataclass
class Float16Config:
    """Configuration for FP16 and BF16 post-training GPU quantization."""
    # If False, skip BF16 even on supported hardware (useful for debugging)
    enable_bf16: bool = True


# --------------------------------------------------------------------------- #
# Simulated 4-bit weight quantization
# --------------------------------------------------------------------------- #
@dataclass
class Quant4BitConfig:
    """Configuration for simulated 4-bit weight quantization.

    PyTorch has no native 4-bit inference kernels for CNNs. This method
    quantizes weights to 4-bit precision, packs them (2 values per byte),
    and dequantizes back to FP32 for actual inference. The file on disk is
    genuinely 4-bit packed (real size savings), but there is no speedup
    because inference runs as dequantized FP32.
    """
    bits: int = 4


# --------------------------------------------------------------------------- #
# Evaluation / benchmarking
# --------------------------------------------------------------------------- #
@dataclass
class EvalConfig:
    num_batches: int = 50           # batches to time in measure_inference_time
    warmup_batches: int = 5         # untimed warmup iterations before timing
    average: str = "macro"
    zero_division: int = 0
    single_batch_size: int = 1      # batch size for single-image inference timing


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
@dataclass
class PathConfig:
    models_dir: str = "models"      # where trained weights are saved
    fig_dir: str = "figures"        # where comparison figures are saved
    docs_dir: str = "docs"          # where markdown documentation is saved


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
@dataclass
class PlotConfig:
    fig_dir: str = "figures"
    format: str = "jpg"
    quality: int = 20               # JPEG compression quality


# --------------------------------------------------------------------------- #
# Aggregate config
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    hyperparams: TrainingHyperparameters = field(default_factory=TrainingHyperparameters)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    ptq: PTQConfig = field(default_factory=PTQConfig)
    qat: QATConfig = field(default_factory=QATConfig)
    float16: Float16Config = field(default_factory=Float16Config)
    quant4bit: Quant4BitConfig = field(default_factory=Quant4BitConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    plot: PlotConfig = field(default_factory=PlotConfig)
    paths: PathConfig = field(default_factory=PathConfig)

    @staticmethod
    def get_device() -> torch.device:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @staticmethod
    def get_quant_device() -> torch.device:
        """Device for truly-quantized (int8) inference.

        The ``fbgemm`` backend only ships CPU kernels, so PTQ/QAT *converted*
        models must run on CPU. FP32 baseline and QAT *training* still use
        :meth:`get_device` (e.g. CUDA).
        """
        return torch.device("cpu")

    @staticmethod
    def bf16_supported() -> bool:
        """Check if BF16 is supported on the current GPU (requires Ampere+)."""
        if not torch.cuda.is_available():
            return False
        major, minor = torch.cuda.get_device_capability()
        # Ampere = SM 8.0+ (RTX 30xx, A100, etc.)
        return major >= 8


# Singleton instance imported across the project
config = Config()