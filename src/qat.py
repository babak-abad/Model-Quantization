import torch
import torch.nn as nn
import torch.optim as optim
import torch.quantization as quant
from torch.quantization import get_default_qconfig
from torch.optim.lr_scheduler import ReduceLROnPlateau

try:
    from src.config import config
    from src.evaluate import evaluate
except ImportError:
    from config import config
    from evaluate import evaluate


def apply_qat(model, train_loader, val_loader, epochs=None, lr=None, device=None):
    qc = config.qat
    mc = config.model
    hp = config.hyperparams
    epochs = hp.epochs if epochs is None else epochs
    lr = hp.lr if lr is None else lr
    if device is None:
        device = config.get_device()

    model.qconfig = get_default_qconfig(qc.backend)

    quant.fuse_modules(model, mc.fuse_modules, inplace=True)

    quant.prepare_qat(model, inplace=True)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(
        optimizer, mode='min', factor=hp.scheduler_factor, patience=hp.scheduler_patience
    )

    for epoch in range(epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            del outputs, loss

        val_acc, val_prec, val_f1 = evaluate(model, val_loader, device)
        scheduler.step(100 - val_acc)
        print(f'QAT Epoch {epoch+1}: Val Acc {val_acc:.2f}%, Prec {val_prec:.2f}%, F1 {val_f1:.2f}%')

    # Real int8 ops (fbgemm) are CPU-only. Training above ran with fake-quant
    # on `device` (e.g. CUDA); move to CPU BEFORE convert() because the
    # per_channel_affine weight packing in fbgemm is not supported on CUDA.
    model.to("cpu")
    model.eval()
    quant.convert(model, inplace=True)
    return model
