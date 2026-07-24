import torch
import time
from sklearn.metrics import precision_recall_fscore_support

try:
    from src.config import config
except ImportError:
    from config import config


def evaluate(model, loader, device):
    ec = config.eval
    model.eval()
    correct, total = 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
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


def measure_inference_time(model, loader, device, num_batches=None):
    """Measure average per-batch inference time with correct GPU synchronization.

    CUDA operations are asynchronous, so we must call ``torch.cuda.synchronize()``
    before stopping the timer to wait for all GPU work to complete. Without this,
    the measured time only reflects kernel-launch overhead, not real compute time.
    A few untimed warmup iterations are also run so that cuDNN algorithm
    selection and caching effects don't skew the first measurements.
    """
    ec = config.eval
    num_batches = ec.num_batches if num_batches is None else num_batches
    use_cuda = device.type == "cuda"
    model.eval()
    times = []
    with torch.no_grad():
        # Warmup (untimed) — stabilizes cuDNN autotuning and cache
        for i, (images, _) in enumerate(loader):
            if i >= ec.warmup_batches:
                break
            images = images.to(device)
            _ = model(images)
            if use_cuda:
                torch.cuda.synchronize()

        # Timed runs
        for i, (images, _) in enumerate(loader):
            if i >= num_batches:
                break
            images = images.to(device)
            if use_cuda:
                torch.cuda.synchronize()
            start = time.perf_counter()
            _ = model(images)
            if use_cuda:
                torch.cuda.synchronize()  # wait for GPU to finish
            end = time.perf_counter()
            times.append(end - start)
    return sum(times) / len(times)  # average time per batch
