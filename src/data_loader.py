import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split, Subset

try:
    from src.config import config
except ImportError:
    from config import config


class _ConvertToRGB:
    """Picklable transform that converts images to RGB (handles grayscale images)."""
    def __call__(self, img):
        return img.convert('RGB')


def get_dataloaders(data_dir=None, batch_size=None, val_split=None,
                    calib_samples=None, num_workers=None):
    dc = config.data
    hp = config.hyperparams
    data_dir = dc.data_dir if data_dir is None else data_dir
    batch_size = hp.batch_size if batch_size is None else batch_size
    val_split = dc.val_split if val_split is None else val_split
    calib_samples = dc.calib_samples if calib_samples is None else calib_samples
    num_workers = dc.num_workers if num_workers is None else num_workers

    transform = transforms.Compose([
        _ConvertToRGB(),
        transforms.Resize(dc.image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=dc.normalize_mean, std=dc.normalize_std)
    ])
    full_dataset = datasets.Caltech101(
        root=data_dir, target_type=dc.target_type,
        transform=transform, download=dc.download
    )
    num_classes = len(full_dataset.categories)
    val_size = int(val_split * len(full_dataset))
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    # Auto-enable pin_memory on CUDA for faster host→GPU copies.
    use_pin_memory = dc.pin_memory and torch.cuda.is_available()
    # persistent_workers is only valid when num_workers > 0.
    use_persistent = dc.persistent_workers and num_workers > 0

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=use_pin_memory,
        persistent_workers=use_persistent, drop_last=dc.drop_last,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=use_pin_memory,
        persistent_workers=use_persistent,
    )
    calib_subset = Subset(train_dataset, range(min(calib_samples, len(train_dataset))))
    calib_loader = DataLoader(
        calib_subset, batch_size=dc.calib_batch_size, shuffle=False,
        num_workers=0,  # calibration is short — no need for worker processes
    )
    return train_loader, val_loader, calib_loader, num_classes
