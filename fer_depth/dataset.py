"""PyTorch dataset loading and preprocessing for Kaggle FER2013."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import kagglehub
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

FER2013_CLASSES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
]

CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
SIGLIP_MEAN = [0.5, 0.5, 0.5]
SIGLIP_STD = [0.5, 0.5, 0.5]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_backbone_norm(backbone_name: str) -> tuple[list[float], list[float]]:
    """Return channel normalization (mean, std) expected by the visual backbone."""
    if "siglip" in backbone_name:
        return SIGLIP_MEAN, SIGLIP_STD
    if "clip" in backbone_name or backbone_name.startswith("eva02"):
        return CLIP_MEAN, CLIP_STD
    return IMAGENET_MEAN, IMAGENET_STD


def get_fer2013_path(dataset_slug: str = "msambare/fer2013") -> Path:
    """Download (or retrieve cached) FER2013 dataset from Kaggle via kagglehub."""
    dataset_dir = Path(kagglehub.dataset_download(dataset_slug))
    if not (dataset_dir / "train").is_dir() or not (dataset_dir / "test").is_dir():
        raise FileNotFoundError(
            f"Expected 'train' and 'test' subdirectories in {dataset_dir}"
        )
    return dataset_dir


def crop_square_face(
    rgb: np.ndarray,
    bbox: tuple[int, int, int, int],
    margin: float = 0.12,
) -> Image.Image:
    """Crop a square padded region around a detected face to match FER2013 framing."""
    img_h, img_w = rgb.shape[:2]
    x, y, w, h = bbox
    side = int(max(w, h) * (1.0 + 2.0 * margin))
    cx = x + w // 2
    cy = y + h // 2
    x1 = max(0, cx - side // 2)
    y1 = max(0, cy - side // 2)
    x2 = min(img_w, x1 + side)
    y2 = min(img_h, y1 + side)
    return Image.fromarray(rgb[y1:y2, x1:x2])


def build_fer_transforms(
    image_size: int = 224,
    augment: bool = False,
    backbone_name: str = "clip_vit_l14",
) -> transforms.Compose:
    """Build PyTorch preprocessing pipeline for FER2013 images.

    Converts to 3-channel grayscale (matching FER2013 domain on color webcams)
    and applies backbone-specific normalization (CLIP, SigLIP, or ImageNet).
    """
    mean, std = get_backbone_norm(backbone_name)

    ops = [
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((image_size, image_size), antialias=True),
    ]
    if augment:
        ops.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
        ])
    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return transforms.Compose(ops)


def get_fer2013_dataloaders(
    batch_size: int = 128,
    image_size: int = 224,
    backbone_name: str = "clip_vit_l14",
    num_workers: int = 0,
    max_train_samples: int | None = None,
    max_test_samples: int | None = None,
    augment_train: bool = False,
) -> Tuple[DataLoader, DataLoader, list[str]]:
    """Create PyTorch DataLoaders for FER2013 train and test splits."""
    root = get_fer2013_path()

    train_ds = datasets.ImageFolder(
        root=str(root / "train"),
        transform=build_fer_transforms(
            image_size=image_size,
            augment=augment_train,
            backbone_name=backbone_name,
        ),
    )
    test_ds = datasets.ImageFolder(
        root=str(root / "test"),
        transform=build_fer_transforms(
            image_size=image_size,
            augment=False,
            backbone_name=backbone_name,
        ),
    )

    if max_train_samples is not None and max_train_samples < len(train_ds):
        indices = torch.randperm(
            len(train_ds), generator=torch.Generator().manual_seed(42)
        )[:max_train_samples].tolist()
        train_ds = Subset(train_ds, indices)

    if max_test_samples is not None and max_test_samples < len(test_ds):
        indices = torch.randperm(
            len(test_ds), generator=torch.Generator().manual_seed(42)
        )[:max_test_samples].tolist()
        test_ds = Subset(test_ds, indices)

    pin_mem = torch.cuda.is_available()
    loader_kwargs: dict = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": pin_mem,
        "persistent_workers": num_workers > 0,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 4

    train_loader = DataLoader(train_ds, **loader_kwargs)
    test_loader = DataLoader(test_ds, **loader_kwargs)
    classes = (
        list(test_ds.dataset.classes)
        if isinstance(test_ds, Subset)
        else list(test_ds.classes)
    )
    return train_loader, test_loader, classes
