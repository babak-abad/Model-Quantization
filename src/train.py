import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

try:
    from src.config import config
    from src.evaluate import evaluate
    from src.model_utils import save_model
except ImportError:
    from config import config
    from evaluate import evaluate
    from model_utils import save_model


def train_baseline(model, train_loader, val_loader, epochs=None, lr=None,
                   device=None, checkpoint_filename=None):
    tc = config.train
    hp = config.hyperparams
    epochs = hp.epochs if epochs is None else epochs
    lr = hp.lr if lr is None else lr
    if device is None:
        device = config.get_device()
    if checkpoint_filename is None:
        checkpoint_filename = tc.checkpoint_filename
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(
        optimizer, mode='min', factor=hp.scheduler_factor, patience=hp.scheduler_patience
    )

    best_acc = 0.0
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), hp.grad_clip)
            optimizer.step()
            running_loss += loss.item()
            del outputs, loss

        val_acc, val_prec, val_f1 = evaluate(model, val_loader, device)
        scheduler.step(100 - val_acc)
        if val_acc > best_acc:
            best_acc = val_acc
            save_model(model, checkpoint_filename)
        print(f'Epoch {epoch+1}: Loss {running_loss/len(train_loader):.4f}, '
              f'Val Acc {val_acc:.2f}%, Prec {val_prec:.2f}%, F1 {val_f1:.2f}%')

    return model


if __name__ == '__main__':
    try:
        from src.data_loader import get_dataloaders
        from src.model import Fusable_Simple_CNN
    except ImportError:
        from data_loader import get_dataloaders
        from model import Fusable_Simple_CNN

    train_loader, val_loader, calib_loader, num_classes = get_dataloaders()

    device = config.get_device()
    print(f"Using device: {device}")

    model = Fusable_Simple_CNN(num_classes=num_classes)
    model = train_baseline(model, train_loader, val_loader, device=device)

    acc, prec, f1 = evaluate(model, val_loader, device)
    print(f"\nFinal FP32 model — Acc {acc:.2f}%, Prec {prec:.2f}%, F1 {f1:.2f}%")