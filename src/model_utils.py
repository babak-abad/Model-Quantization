"""Utilities for saving, loading, and measuring model weights on disk."""

import os

import torch
import torch.nn as nn

try:
    from src.config import config
except ImportError:
    from config import config


def ensure_dir(path: str):
    """Create directory if it does not exist."""
    os.makedirs(path, exist_ok=True)


def save_model(model: nn.Module, filename: str) -> str:
    """Save model state_dict to ``config.paths.models_dir/<filename>``.

    Returns the full path to the saved file.
    """
    models_dir = config.paths.models_dir
    ensure_dir(models_dir)
    path = os.path.join(models_dir, filename)
    torch.save(model.state_dict(), path)
    return path


def load_model(model: nn.Module, filename: str, device=None) -> nn.Module:
    """Load a state_dict from ``config.paths.models_dir/<filename>``.

    If ``device`` is None, uses ``config.get_device()``.
    """
    if device is None:
        device = config.get_device()
    path = os.path.join(config.paths.models_dir, filename)
    state_dict = torch.load(path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    return model


def get_file_size_mb(path: str) -> float:
    """Return the size of a file in megabytes (MiB)."""
    return os.path.getsize(path) / (1024 * 1024)


def get_model_size_mb(model: nn.Module, filename: str, save_fn=None) -> float:
    """Save a model to disk and measure its actual file size in MB.

    Parameters
    ----------
    model : nn.Module
        The model to save.
    filename : str
        File name inside ``config.paths.models_dir``.
    save_fn : callable, optional
        Custom save function ``save_fn(model, path)`` for non-standard
        formats (e.g. 4-bit packed). Defaults to ``save_model``.
    """
    models_dir = config.paths.models_dir
    ensure_dir(models_dir)
    path = os.path.join(models_dir, filename)
    if save_fn is not None:
        save_fn(model, path)
    else:
        save_model(model, filename)
    return get_file_size_mb(path)