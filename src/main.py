"""Main pipeline: compare 8 model quantization approaches.

Execution order:
    1. FP32        — train from scratch (GPU)
    2. FP32 (CPU)  — train from scratch on CPU (shows CPU training cost)
    3. FP16        — cast FP32 weights to half (GPU)
    4. BF16        — cast FP32 weights to bfloat16 (GPU, if supported)
    5. PTQ-Dynamic — dynamic int8 quantization (CPU)
    6. PTQ-Static  — static int8 quantization with calibration (CPU)
    7. QAT         — quantization-aware training from scratch (CPU)
    8. 4-bit Sim   — simulated 4-bit weight quantization (CPU)
"""

import gc
import os
import sys
import time

# Allow running as both `python src/main.py` and `python -m src.main`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader

from src.config import config
from src.model import Fusable_Simple_CNN
from src.data_loader import get_dataloaders
from src.train import train_baseline
from src.ptq import apply_ptq_static, apply_ptq_dynamic
from src.qat import apply_qat
from src.quant_4bit import apply_4bit_quantization, save_4bit_model
from src.evaluate import evaluate, measure_inference_time
from src.model_utils import save_model, load_model, get_file_size_mb
from src.plotting import generate_comparison_figures


def cleanup_gpu(*vars_to_delete):
    """Release GPU VRAM between pipeline stages.

    Deletes any variables passed in, runs the Python garbage collector, and
    empties the CUDA caching allocator. This prevents VRAM from accumulating
    across the 8 model stages (each stage instantiates a fresh model).
    """
    for v in vars_to_delete:
        del v
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    dc = config.data
    ec = config.eval
    hp = config.hyperparams

    train_loader, val_loader, calib_loader, num_classes = get_dataloaders(
        data_dir=dc.data_dir,
        batch_size=hp.batch_size,
        val_split=dc.val_split,
        calib_samples=dc.calib_samples,
    )

    device = config.get_device()
    quant_device = config.get_quant_device()
    print(f"Using device: {device} (training & FP16/BF16 eval) | "
          f"{quant_device} (int8 eval)")
    print(f"BF16 support: {config.bf16_supported()}")

    # Prepare timing loaders (created once, reused for all models)
    single_loader = DataLoader(val_loader.dataset, batch_size=ec.single_batch_size,
                               shuffle=False)
    batch_loader = DataLoader(val_loader.dataset, batch_size=hp.batch_size,
                              shuffle=False)

    # Results containers — order: FP32, FP32(CPU), FP16, BF16, PTQ-Dyn, PTQ-Static, QAT, 4-bit
    results = {
        "accuracy": [],
        "precision": [],
        "f1": [],
        "single_time_ms": [],
        "batch_time_ms": [],
        "training_time_s": [],
        "model_size_mb": [],
    }
    # Track which methods ran (BF16 may be skipped)
    active_methods = []

    # ------------------------------------------------------------------ #
    # 1. FP32 Baseline — train from scratch on GPU
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 70)
    print("1/8  FP32 BASELINE — Training from scratch (GPU)")
    print("=" * 70)
    model_fp32 = Fusable_Simple_CNN(num_classes=num_classes)
    t0 = time.perf_counter()
    model_fp32 = train_baseline(model_fp32, train_loader, val_loader, device=device)
    train_time_fp32 = time.perf_counter() - t0

    acc, prec, f1 = evaluate(model_fp32, val_loader, device)
    t_single = measure_inference_time(model_fp32, single_loader, device) * 1000
    t_batch = measure_inference_time(model_fp32, batch_loader, device) * 1000
    size_fp32 = get_file_size_mb(
        os.path.join(config.paths.models_dir, config.train.checkpoint_filename)
    ) if os.path.exists(os.path.join(config.paths.models_dir, config.train.checkpoint_filename)) else 0.0

    print(f"  Acc={acc:.2f}%, Prec={prec:.2f}%, F1={f1:.2f}%")
    print(f"  Single={t_single:.2f}ms, Batch={t_batch:.2f}ms, Size={size_fp32:.2f}MB")
    results["accuracy"].append(acc)
    results["precision"].append(prec)
    results["f1"].append(f1)
    results["single_time_ms"].append(t_single)
    results["batch_time_ms"].append(t_batch)
    results["training_time_s"].append(train_time_fp32)
    results["model_size_mb"].append(size_fp32)
    active_methods.append("FP32")
    cleanup_gpu(model_fp32)

    # ------------------------------------------------------------------ #
    # 2. FP32 (CPU) — train from scratch on CPU
    #    Shows CPU training cost vs GPU training cost.
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 70)
    print("2/8  FP32 (CPU) — Training from scratch (CPU)")
    print("=" * 70)
    model_fp32_cpu = Fusable_Simple_CNN(num_classes=num_classes)
    t0 = time.perf_counter()
    model_fp32_cpu = train_baseline(
        model_fp32_cpu, train_loader, val_loader,
        device=quant_device,
        checkpoint_filename=config.train.cpu_checkpoint_filename,
    )
    train_time_fp32_cpu = time.perf_counter() - t0

    acc, prec, f1 = evaluate(model_fp32_cpu, val_loader, quant_device)
    t_single = measure_inference_time(model_fp32_cpu, single_loader, quant_device) * 1000
    t_batch = measure_inference_time(model_fp32_cpu, batch_loader, quant_device) * 1000
    size_fp32_cpu = get_file_size_mb(
        os.path.join(config.paths.models_dir, config.train.cpu_checkpoint_filename)
    ) if os.path.exists(
        os.path.join(config.paths.models_dir, config.train.cpu_checkpoint_filename)
    ) else 0.0

    print(f"  Acc={acc:.2f}%, Prec={prec:.2f}%, F1={f1:.2f}%")
    print(f"  Single={t_single:.2f}ms, Batch={t_batch:.2f}ms, Size={size_fp32_cpu:.2f}MB")
    print(f"  Train Time={train_time_fp32_cpu:.1f}s (vs GPU {train_time_fp32:.1f}s)")
    results["accuracy"].append(acc)
    results["precision"].append(prec)
    results["f1"].append(f1)
    results["single_time_ms"].append(t_single)
    results["batch_time_ms"].append(t_batch)
    results["training_time_s"].append(train_time_fp32_cpu)
    results["model_size_mb"].append(size_fp32_cpu)
    active_methods.append("FP32 (CPU)")
    cleanup_gpu(model_fp32_cpu)

    # ------------------------------------------------------------------ #
    # 3. FP16 — cast FP32 weights to half precision (GPU)
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 70)
    print("3/8  FP16 — Half-precision cast of FP32 weights (GPU)")
    print("=" * 70)
    model_fp16 = Fusable_Simple_CNN(num_classes=num_classes)
    load_model(model_fp16, config.train.checkpoint_filename, device=device)
    model_fp16.half()
    model_fp16.to(device)

    acc, prec, f1 = evaluate_fp(model_fp16, val_loader, device, half=True)
    t_single = measure_inference_time_fp(model_fp16, single_loader, device, half=True) * 1000
    t_batch = measure_inference_time_fp(model_fp16, batch_loader, device, half=True) * 1000
    save_model(model_fp16.float(), "fp16.pth")
    size_fp16 = get_file_size_mb(os.path.join(config.paths.models_dir, "fp16.pth"))

    print(f"  Acc={acc:.2f}%, Prec={prec:.2f}%, F1={f1:.2f}%")
    print(f"  Single={t_single:.2f}ms, Batch={t_batch:.2f}ms, Size={size_fp16:.2f}MB")
    results["accuracy"].append(acc)
    results["precision"].append(prec)
    results["f1"].append(f1)
    results["single_time_ms"].append(t_single)
    results["batch_time_ms"].append(t_batch)
    results["training_time_s"].append(0.0)  # post-training, no training time
    results["model_size_mb"].append(size_fp16)
    active_methods.append("FP16")
    cleanup_gpu(model_fp16)

    # ------------------------------------------------------------------ #
    # 4. BF16 — cast FP32 weights to bfloat16 (GPU, if supported)
    # ------------------------------------------------------------------ #
    bf16_enabled = config.float16.enable_bf16 and config.bf16_supported()
    if bf16_enabled:
        print("\n" + "=" * 70)
        print("4/8  BF16 — Bfloat16 cast of FP32 weights (GPU)")
        print("=" * 70)
        model_bf16 = Fusable_Simple_CNN(num_classes=num_classes)
        load_model(model_bf16, config.train.checkpoint_filename, device=device)
        model_bf16.to(dtype=torch.bfloat16, device=device)

        acc, prec, f1 = evaluate_fp(model_bf16, val_loader, device,
                                     dtype=torch.bfloat16)
        t_single = measure_inference_time_fp(model_bf16, single_loader, device,
                                              dtype=torch.bfloat16) * 1000
        t_batch = measure_inference_time_fp(model_bf16, batch_loader, device,
                                             dtype=torch.bfloat16) * 1000
        save_model(model_bf16.float(), "bf16.pth")
        size_bf16 = get_file_size_mb(os.path.join(config.paths.models_dir, "bf16.pth"))

        print(f"  Acc={acc:.2f}%, Prec={prec:.2f}%, F1={f1:.2f}%")
        print(f"  Single={t_single:.2f}ms, Batch={t_batch:.2f}ms, Size={size_bf16:.2f}MB")
        results["accuracy"].append(acc)
        results["precision"].append(prec)
        results["f1"].append(f1)
        results["single_time_ms"].append(t_single)
        results["batch_time_ms"].append(t_batch)
        results["training_time_s"].append(0.0)
        results["model_size_mb"].append(size_bf16)
        active_methods.append("BF16")
        cleanup_gpu(model_bf16)
    else:
        print("\n4/8  BF16 — SKIPPED (not supported on this GPU)")

    # ------------------------------------------------------------------ #
    # 5. PTQ-Dynamic — dynamic int8 quantization (CPU)
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 70)
    print(f"{'5' if bf16_enabled else '4'}/8  PTQ-DYNAMIC — Dynamic int8 quantization (CPU)")
    print("=" * 70)
    model_ptq_dyn = Fusable_Simple_CNN(num_classes=num_classes)
    load_model(model_ptq_dyn, config.train.checkpoint_filename, device="cpu")
    model_ptq_dyn = apply_ptq_dynamic(model_ptq_dyn)

    acc, prec, f1 = evaluate(model_ptq_dyn, val_loader, quant_device)
    t_single = measure_inference_time(model_ptq_dyn, single_loader, quant_device) * 1000
    t_batch = measure_inference_time(model_ptq_dyn, batch_loader, quant_device) * 1000
    save_model(model_ptq_dyn, "ptq_dynamic.pth")
    size_ptq_dyn = get_file_size_mb(os.path.join(config.paths.models_dir, "ptq_dynamic.pth"))

    print(f"  Acc={acc:.2f}%, Prec={prec:.2f}%, F1={f1:.2f}%")
    print(f"  Single={t_single:.2f}ms, Batch={t_batch:.2f}ms, Size={size_ptq_dyn:.2f}MB")
    results["accuracy"].append(acc)
    results["precision"].append(prec)
    results["f1"].append(f1)
    results["single_time_ms"].append(t_single)
    results["batch_time_ms"].append(t_batch)
    results["training_time_s"].append(0.0)
    results["model_size_mb"].append(size_ptq_dyn)
    active_methods.append("PTQ-Dynamic")
    cleanup_gpu(model_ptq_dyn)

    # ------------------------------------------------------------------ #
    # 6. PTQ-Static — static int8 quantization with calibration (CPU)
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 70)
    print(f"{'6' if bf16_enabled else '5'}/8  PTQ-STATIC — Static int8 quantization (CPU)")
    print("=" * 70)
    model_ptq_static = Fusable_Simple_CNN(num_classes=num_classes)
    load_model(model_ptq_static, config.train.checkpoint_filename, device="cpu")
    t0 = time.perf_counter()
    model_ptq_static = apply_ptq_static(model_ptq_static, calib_loader)
    ptq_time = time.perf_counter() - t0

    acc, prec, f1 = evaluate(model_ptq_static, val_loader, quant_device)
    t_single = measure_inference_time(model_ptq_static, single_loader, quant_device) * 1000
    t_batch = measure_inference_time(model_ptq_static, batch_loader, quant_device) * 1000
    save_model(model_ptq_static, "ptq_static.pth")
    size_ptq_static = get_file_size_mb(os.path.join(config.paths.models_dir, "ptq_static.pth"))

    print(f"  Acc={acc:.2f}%, Prec={prec:.2f}%, F1={f1:.2f}%")
    print(f"  Single={t_single:.2f}ms, Batch={t_batch:.2f}ms, Size={size_ptq_static:.2f}MB")
    results["accuracy"].append(acc)
    results["precision"].append(prec)
    results["f1"].append(f1)
    results["single_time_ms"].append(t_single)
    results["batch_time_ms"].append(t_batch)
    results["training_time_s"].append(ptq_time)
    results["model_size_mb"].append(size_ptq_static)
    active_methods.append("PTQ-Static")
    cleanup_gpu(model_ptq_static)

    # ------------------------------------------------------------------ #
    # 7. QAT — quantization-aware training from scratch (trains on GPU, evals on CPU)
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 70)
    print(f"{'7' if bf16_enabled else '6'}/8  QAT — Quantization-aware training from scratch")
    print("=" * 70)
    model_qat = Fusable_Simple_CNN(num_classes=num_classes)  # fresh, no pre-trained weights
    t0 = time.perf_counter()
    model_qat = apply_qat(model_qat, train_loader, val_loader, device=device)
    train_time_qat = time.perf_counter() - t0

    acc, prec, f1 = evaluate(model_qat, val_loader, quant_device)
    t_single = measure_inference_time(model_qat, single_loader, quant_device) * 1000
    t_batch = measure_inference_time(model_qat, batch_loader, quant_device) * 1000
    save_model(model_qat, "qat.pth")
    size_qat = get_file_size_mb(os.path.join(config.paths.models_dir, "qat.pth"))

    print(f"  Acc={acc:.2f}%, Prec={prec:.2f}%, F1={f1:.2f}%")
    print(f"  Single={t_single:.2f}ms, Batch={t_batch:.2f}ms, Size={size_qat:.2f}MB")
    results["accuracy"].append(acc)
    results["precision"].append(prec)
    results["f1"].append(f1)
    results["single_time_ms"].append(t_single)
    results["batch_time_ms"].append(t_batch)
    results["training_time_s"].append(train_time_qat)
    results["model_size_mb"].append(size_qat)
    active_methods.append("QAT")
    cleanup_gpu(model_qat)

    # ------------------------------------------------------------------ #
    # 8. 4-bit Simulated — 4-bit weight quantization (CPU, dequantized inference)
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 70)
    print(f"{'8' if bf16_enabled else '7'}/8  4-BIT SIM — Simulated 4-bit weight quantization (CPU)")
    print("=" * 70)
    print("  NOTE: weights are dequantized to FP32 for inference (no speedup).")
    print("        File size is genuinely 4-bit packed; accuracy reflects real 4-bit noise.")
    model_4bit = Fusable_Simple_CNN(num_classes=num_classes)
    load_model(model_4bit, config.train.checkpoint_filename, device="cpu")
    model_4bit = apply_4bit_quantization(model_4bit)

    acc, prec, f1 = evaluate(model_4bit, val_loader, quant_device)
    t_single = measure_inference_time(model_4bit, single_loader, quant_device) * 1000
    t_batch = measure_inference_time(model_4bit, batch_loader, quant_device) * 1000
    # Save with genuine 4-bit packed weights
    save_4bit_model(model_4bit, os.path.join(config.paths.models_dir, "quant_4bit.pth"))
    size_4bit = get_file_size_mb(os.path.join(config.paths.models_dir, "quant_4bit.pth"))

    print(f"  Acc={acc:.2f}%, Prec={prec:.2f}%, F1={f1:.2f}%")
    print(f"  Single={t_single:.2f}ms, Batch={t_batch:.2f}ms, Size={size_4bit:.2f}MB")
    results["accuracy"].append(acc)
    results["precision"].append(prec)
    results["f1"].append(f1)
    results["single_time_ms"].append(t_single)
    results["batch_time_ms"].append(t_batch)
    results["training_time_s"].append(0.0)
    results["model_size_mb"].append(size_4bit)
    active_methods.append("4-bit Sim")
    cleanup_gpu(model_4bit)

    # ------------------------------------------------------------------ #
    # Final comparison table
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 100)
    print("FINAL COMPARISON")
    print("=" * 100)
    header = (f"{'Method':<14} {'Acc(%)':<8} {'Prec(%)':<8} {'F1(%)':<8} "
              f"{'Single(ms)':<12} {'Batch(ms)':<12} {'Size(MB)':<10} {'Train(s)':<10}")
    print(header)
    print("-" * 100)
    for i, name in enumerate(active_methods):
        print(f"{name:<14} {results['accuracy'][i]:<8.2f} {results['precision'][i]:<8.2f} "
              f"{results['f1'][i]:<8.2f} {results['single_time_ms'][i]:<12.2f} "
              f"{results['batch_time_ms'][i]:<12.2f} {results['model_size_mb'][i]:<10.2f} "
              f"{results['training_time_s'][i]:<10.1f}")
    print("=" * 100)

    # ------------------------------------------------------------------ #
    # Generate comparison figures
    # ------------------------------------------------------------------ #
    saved_figures = generate_comparison_figures(results, active_methods)
    if saved_figures:
        print("\nFigures saved:")
        for fig_path in saved_figures:
            print(f"  - {fig_path}")


def evaluate_fp(model, loader, device, half=False, dtype=None):
    """Evaluate a half/bfloat16 precision model on GPU.

    Casts inputs to match the model's dtype before forward pass.
    """
    import torch
    model.eval()
    from sklearn.metrics import precision_recall_fscore_support
    ec = config.eval
    correct, total = 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if dtype is not None:
                images = images.to(dtype)
            elif half:
                images = images.half()
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    acc = 100 * correct / total
    prec, rec, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average=ec.average, zero_division=ec.zero_division
    )
    return acc, prec, f1


def measure_inference_time_fp(model, loader, device, half=False, dtype=None,
                               num_batches=None):
    """Measure inference time for a half/bfloat16 model on GPU.

    Uses ``torch.cuda.synchronize()`` to wait for asynchronous GPU kernels to
    finish before stopping the timer, so the measurement reflects actual
    compute time rather than CPU kernel-launch overhead.
    """
    import time
    ec = config.eval
    num_batches = ec.num_batches if num_batches is None else num_batches
    use_cuda = device.type == "cuda"
    model.eval()
    times = []
    with torch.no_grad():
        # Warmup (untimed)
        for i, (images, _) in enumerate(loader):
            if i >= ec.warmup_batches:
                break
            images = images.to(device)
            if dtype is not None:
                images = images.to(dtype)
            elif half:
                images = images.half()
            _ = model(images)
            if use_cuda:
                torch.cuda.synchronize()

        # Timed runs
        for i, (images, _) in enumerate(loader):
            if i >= num_batches:
                break
            images = images.to(device)
            if dtype is not None:
                images = images.to(dtype)
            elif half:
                images = images.half()
            if use_cuda:
                torch.cuda.synchronize()
            start = time.perf_counter()
            _ = model(images)
            if use_cuda:
                torch.cuda.synchronize()  # wait for GPU to finish
            end = time.perf_counter()
            times.append(end - start)
    return sum(times) / len(times)


if __name__ == '__main__':
    main()