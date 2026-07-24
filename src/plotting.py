"""Comparison figure generation for all model quantization approaches.

``generate_comparison_figures`` consumes the ``results`` dict produced by
``src/main.py`` and writes one bar chart per metric into ``config.plot.fig_dir``.

Visual encoding:
    • Color → device:    Blue = GPU,  Orange = CPU
    • Hatching → train:  Solid = during training,  Hatched = after training
"""

import os
from typing import Dict, List, Optional

try:
    from src.config import config
except ImportError:  # allow running as `python plotting.py` from inside src/
    from config import config

# Guard the matplotlib import so the rest of the pipeline still runs even if
# matplotlib is not installed (we just skip plotting in that case).
try:
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend → safe on headless machines
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - environment-dependent
    plt = None


# Full method order (matches the pipeline in src/main.py)
ALL_METHODS = ["FP32", "FP32 (CPU)", "FP16", "BF16", "PTQ-Dynamic",
               "PTQ-Static", "QAT", "4-bit Sim"]

# Device classification — determines bar color
GPU_METHODS = {"FP32", "FP16", "BF16"}
CPU_METHODS = {"FP32 (CPU)", "PTQ-Dynamic", "PTQ-Static", "QAT", "4-bit Sim"}

# Training classification — determines hatching
DURING_TRAINING = {"FP32", "FP32 (CPU)", "QAT"}
AFTER_TRAINING = {"FP16", "BF16", "PTQ-Dynamic", "PTQ-Static", "4-bit Sim"}

# Colors
COLOR_GPU = "#4C72B0"   # blue
COLOR_CPU = "#DD8452"   # orange

# Per-metric presentation hints.
METRIC_SPECS = {
    "accuracy":       {"title": "Accuracy Comparison",            "ylabel": "Accuracy (%)",     "lower_better": False},
    "precision":      {"title": "Precision Comparison",           "ylabel": "Precision (%)",    "lower_better": False},
    "f1":             {"title": "F1 Score Comparison",            "ylabel": "F1 Score (%)",     "lower_better": False},
    "single_time_ms": {"title": "Single-Image Inference Time",    "ylabel": "Time (ms)",        "lower_better": True},
    "batch_time_ms":  {"title": "Batch Inference Time",           "ylabel": "Time (ms)",        "lower_better": True},
    "training_time_s":{"title": "Training / Conversion Time",     "ylabel": "Time (s)",         "lower_better": True},
    "model_size_mb":  {"title": "Model Size on Disk",             "ylabel": "Size (MB)",        "lower_better": True},
}


def _get_style(method: str):
    """Return (color, hatch) for a given method name."""
    color = COLOR_GPU if method in GPU_METHODS else COLOR_CPU
    hatch = "" if method in DURING_TRAINING else "///"
    return color, hatch


def _add_legend_annotation(fig):
    """Add explanatory text below the chart explaining color and hatching."""
    legend_text = (
        "■ Blue = GPU methods    ■ Orange = CPU methods\n"
        "Solid = trained from scratch    /// = post-training (after training)"
    )
    fig.text(0.5, -0.02, legend_text,
             ha="center", va="top", fontsize=8, style="italic",
             color="#555555",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0F0F0",
                       edgecolor="#CCCCCC"))


def generate_comparison_figures(results: Dict[str, List[float]],
                                 active_methods: Optional[List[str]] = None
                                 ) -> List[str]:
    """Save one bar chart per metric in ``results``.

    Parameters
    ----------
    results : dict
        Maps a metric name (see :data:`METRIC_SPECS`) to a list of values
        ordered to match ``active_methods``.
    active_methods : list[str], optional
        Names of methods that were actually run (BF16 may be skipped).
        Defaults to :data:`ALL_METHODS`.

    Returns
    -------
    list[str]
        Paths to the figures that were written. Empty if matplotlib is missing
        or ``results`` contains no known metrics.
    """
    if plt is None:
        print("[plotting] matplotlib is not available — skipping figure generation.")
        return []

    if active_methods is None:
        active_methods = ALL_METHODS

    pc = config.plot
    os.makedirs(pc.fig_dir, exist_ok=True)

    saved_paths: List[str] = []
    for metric, values in results.items():
        spec = METRIC_SPECS.get(metric)
        if spec is None:
            spec = {"title": metric.replace("_", " ").title(),
                    "ylabel": metric, "lower_better": False}

        # Trim/pad values to the active method count just in case.
        vals = list(values)[: len(active_methods)]
        while len(vals) < len(active_methods):
            vals.append(0.0)

        # Dynamic figure width based on number of methods
        fig_width = max(6, 1.5 * len(active_methods))
        fig, ax = plt.subplots(figsize=(fig_width, 5))

        colors = [_get_style(m)[0] for m in active_methods]
        hatches = [_get_style(m)[1] for m in active_methods]

        bars = ax.bar(active_methods, vals, color=colors, width=0.6,
                      edgecolor="#333333", linewidth=0.5)

        # Apply hatching to bars
        for bar, hatch in zip(bars, hatches):
            bar.set_hatch(hatch)

        ax.set_title(spec["title"], fontsize=13, fontweight="bold")
        ax.set_ylabel(spec["ylabel"], fontsize=11)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        # Rotate x-tick labels for readability
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=9)

        # Annotate each bar with its value.
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    f"{v:.2f}",
                    ha="center", va="bottom", fontsize=9)

        # Add device/train legend annotation below chart
        _add_legend_annotation(fig)

        fig.tight_layout()

        fname = f"{metric}_comparison.{pc.format}"
        out_path = os.path.join(pc.fig_dir, fname)
        pil_kwargs = {}
        if pc.format.lower() in ("jpg", "jpeg"):
            pil_kwargs["quality"] = pc.quality
        # Use bbox_inches='tight' to include the annotation below the chart
        fig.savefig(out_path, format=pc.format,
                    pil_kwargs=pil_kwargs or None,
                    bbox_inches="tight", dpi=150)
        plt.close(fig)
        saved_paths.append(out_path)

    if saved_paths:
        print(f"[plotting] Saved {len(saved_paths)} figure(s) to '{pc.fig_dir}/':")
        for p in saved_paths:
            print(f"  - {p}")

    return saved_paths


if __name__ == "__main__":
    # Smoke test with dummy data so this file can be run standalone.
    demo_methods = ["FP32", "FP32 (CPU)", "FP16", "BF16", "PTQ-Dynamic",
                    "PTQ-Static", "QAT", "4-bit Sim"]
    demo = {
        "accuracy":        [70.0, 70.0, 69.5, 69.8, 68.0, 65.0, 68.5, 60.0],
        "precision":       [69.0, 69.0, 68.5, 68.8, 67.0, 64.0, 67.5, 59.0],
        "f1":              [68.0, 68.0, 67.5, 67.8, 66.0, 63.0, 66.5, 58.0],
        "single_time_ms":  [5.0, 20.0, 3.0, 3.2, 8.0, 2.5, 2.8, 5.0],
        "batch_time_ms":   [50.0, 200.0, 30.0, 32.0, 80.0, 25.0, 28.0, 50.0],
        "training_time_s": [120.0, 600.0, 0.0, 0.0, 0.0, 5.0, 60.0, 0.0],
        "model_size_mb":   [1.50, 1.50, 0.75, 0.75, 1.10, 0.40, 0.40, 0.20],
    }
    generate_comparison_figures(demo, demo_methods)