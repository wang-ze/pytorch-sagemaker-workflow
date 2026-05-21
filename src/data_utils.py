"""Data loading utilities for CIFAR-10."""
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def build_transforms(train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def get_dataloaders(
    data_dir: str,
    batch_size: int = 128,
    num_workers: int = 2,
    download: bool = False,
) -> tuple[DataLoader, DataLoader]:
    data_dir = str(Path(data_dir))
    train_ds = datasets.CIFAR10(
        data_dir, train=True, download=download, transform=build_transforms(train=True)
    )
    test_ds = datasets.CIFAR10(
        data_dir, train=False, download=download, transform=build_transforms(train=False)
    )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    return train_loader, test_loader
