"""Batched GPU feature extraction fusing CLIP ViT-L/14 (or ResNet) with Apple Depth Pro 2."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from depth_pro_2 import create_model_and_transforms
from torchvision import models
from tqdm import tqdm

from fer_depth.dataset import get_backbone_norm


def get_best_device() -> torch.device:
    """Return CUDA on NVIDIA GPUs, MPS on Apple Silicon, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def extract_depth_statistics_batch(depth_maps: torch.Tensor, grid_size: int = 4) -> torch.Tensor:
    """Vectorized GPU extraction of 20-d scale-invariant 3D facial relief features.

    Uses per-crop zero-mean unit-variance inverse depth (disparity) so that
    training (FER2013 crops) and inference (webcam metric depth in meters)
    share the exact same feature distribution regardless of camera distance.
    """
    if depth_maps.ndim == 3:
        depth_maps = depth_maps.unsqueeze(1)
    depth_f = torch.nan_to_num(
        depth_maps.float(), nan=1.0, posinf=100.0, neginf=0.1
    ).clamp(min=1e-3, max=100.0)
    disparity = 1.0 / depth_f

    b, _, h, w = disparity.shape
    flat = disparity.view(b, -1)
    d_mean = flat.mean(dim=1).view(b, 1, 1, 1)
    d_std = flat.std(dim=1).clamp(min=1e-6).view(b, 1, 1, 1)
    norm_disp = (disparity - d_mean) / d_std

    pooled = F.adaptive_avg_pool2d(norm_disp, output_size=(grid_size, grid_size)).view(b, -1)

    center = norm_disp[:, :, h // 4 : 3 * h // 4, w // 4 : 3 * w // 4].mean(dim=(1, 2, 3))
    upper = norm_disp[:, :, : max(1, h // 2), :].mean(dim=(1, 2, 3))
    lower = norm_disp[:, :, max(1, h // 2) :, :].mean(dim=(1, 2, 3))
    upper_lower_diff = upper - lower
    grad_x = (norm_disp[:, :, :, 1:] - norm_disp[:, :, :, :-1]).abs().mean(dim=(1, 2, 3))
    grad_y = (norm_disp[:, :, 1:, :] - norm_disp[:, :, :-1, :]).abs().mean(dim=(1, 2, 3))

    stats = torch.stack([center, upper_lower_diff, grad_x, grad_y], dim=1)
    return torch.cat([pooled, stats], dim=1)


def extract_depth_statistics(depth_map: torch.Tensor, grid_size: int = 4) -> np.ndarray:
    """Single-map wrapper returning a 20-d scale-invariant numpy vector."""
    if depth_map.ndim == 2:
        depth_map = depth_map.unsqueeze(0)
    return (
        extract_depth_statistics_batch(depth_map.unsqueeze(0), grid_size=grid_size)[0]
        .cpu()
        .numpy()
        .astype(np.float32)
    )


def _build_visual_backbone(name: str) -> nn.Module:
    if name == "siglip2_b16":
        return timm.create_model(
            "vit_base_patch16_siglip_224.v2_webli",
            pretrained=True,
            num_classes=0,
        )
    if name == "eva02_clip_l14":
        return timm.create_model(
            "eva02_large_patch14_clip_224.merged2b",
            pretrained=True,
            num_classes=0,
        )
    if name == "siglip2_so400m":
        return timm.create_model(
            "vit_so400m_patch14_siglip_224.v2_webli",
            pretrained=True,
            num_classes=0,
        )
    if name == "clip_vit_l14":
        return timm.create_model(
            "vit_large_patch14_clip_224.openai",
            pretrained=True,
            num_classes=0,
        )
    if name == "clip_vit_b16":
        return timm.create_model(
            "vit_base_patch16_clip_224.openai",
            pretrained=True,
            num_classes=0,
        )
    if name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        m.fc = nn.Identity()
        return m
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    m.fc = nn.Identity()
    return m


class FusedFeatureExtractor:
    """Extracts batched fused (CLIP ViT-L/14 + scale-invariant Depth Pro 2) features on GPU."""

    def __init__(
        self,
        depth_preset: str = "depthpro2-s",
        backbone_name: str = "clip_vit_l14",
        device: torch.device | None = None,
        use_depth: bool = True,
    ) -> None:
        self.device = device or get_best_device()
        self.use_depth = use_depth
        self.backbone_name = backbone_name
        self.depth_preset = depth_preset

        if self.device.type == "cuda":
            self.depth_dtype = torch.bfloat16
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
        elif self.device.type == "mps":
            self.depth_dtype = torch.float16
        else:
            self.depth_dtype = torch.float32

        self.visual_backbone = _build_visual_backbone(backbone_name).to(self.device).eval()

        self.depth_model = None
        self.depth_transform = None
        if self.use_depth:
            self.depth_model, self.depth_transform = create_model_and_transforms(
                depth_preset,
                device=self.device,
                precision=self.depth_dtype,
            )
            self.depth_model.eval()

        mean, std = get_backbone_norm(backbone_name)
        self._img_mean = torch.tensor(mean, device=self.device).view(1, 3, 1, 1)
        self._img_std = torch.tensor(std, device=self.device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def infer_scene_depth(
        self,
        rgb: np.ndarray,
        f_px: torch.Tensor | None = None,
        max_width: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run Depth Pro 2 on an RGB image, keeping the resulting depth tensor on device."""
        if not self.use_depth or self.depth_model is None or self.depth_transform is None:
            raise RuntimeError("Depth Pro 2 is disabled on this FusedFeatureExtractor.")
        depth_rgb = rgb
        if max_width is not None and max_width > 0 and rgb.shape[1] > max_width:
            h, w = rgb.shape[:2]
            target_h = max(32, int(round(h * max_width / w)))
            depth_rgb = cv2.resize(rgb, (max_width, target_h), interpolation=cv2.INTER_AREA)

        x_scene = self.depth_transform(depth_rgb).unsqueeze(0).to(
            device=self.device,
            dtype=self.depth_dtype,
        )
        out = self.depth_model.infer(x_scene, f_px=f_px)
        return out["depth"].squeeze(0).float(), out.get("focallength_px")

    @torch.inference_mode()
    def extract_visual_batch(self, images: torch.Tensor) -> torch.Tensor:
        """Extract L2-normalized visual embeddings on GPU."""
        images_dev = images.to(self.device, non_blocking=True)
        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=self.depth_dtype,
            enabled=self.device.type in ("cuda", "mps"),
        ):
            feats = self.visual_backbone(images_dev)
        return F.normalize(feats.float(), p=2, dim=1)

    @torch.inference_mode()
    def extract_batch(self, images: torch.Tensor) -> np.ndarray:
        """Extract fused features for a batch of PyTorch-preprocessed images (B, 3, H, W)."""
        images_dev = images.to(self.device, non_blocking=True)
        visual_feats = self.extract_visual_batch(images_dev)

        if not self.use_depth or self.depth_model is None:
            return visual_feats.cpu().numpy().astype(np.float32)

        rgb_01 = torch.clamp(images_dev * self._img_std + self._img_mean, 0.0, 1.0)
        depth_in = F.interpolate(rgb_01, size=(256, 256), mode="bilinear", align_corners=False)
        depth_in = (depth_in * 2.0 - 1.0).to(dtype=self.depth_dtype)

        inv_depth = self.depth_model(depth_in)
        pseudo_depth = 1.0 / torch.clamp(inv_depth.float().abs(), min=1e-3)
        depth_feats = extract_depth_statistics_batch(pseudo_depth)

        fused = torch.cat([visual_feats, depth_feats], dim=1)
        return np.nan_to_num(
            fused.cpu().numpy().astype(np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )


def extract_dataset_features(
    loader: torch.utils.data.DataLoader,
    extractor: FusedFeatureExtractor,
    desc: str = "Extracting features",
    cache_path: str | Path | None = None,
    augment_flip: bool = False,
    tta_flip: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run batched GPU feature extraction over a PyTorch DataLoader with .npz caching.

    - augment_flip=True: doubles the training set by appending horizontally flipped samples.
    - tta_flip=True: averages features of original + horizontally flipped images (Test-Time Augmentation).
    """
    if cache_path is not None and Path(cache_path).exists():
        data = np.load(cache_path)
        return data["X"], data["y"]

    all_x, all_y = [], []
    for images, labels in tqdm(loader, desc=desc):
        feats = extractor.extract_batch(images)
        if tta_flip:
            flipped = torch.flip(images, dims=[3])
            feats_flip = extractor.extract_batch(flipped)
            all_x.append(0.5 * (feats + feats_flip))
            all_y.append(labels.numpy())
        elif augment_flip:
            flipped = torch.flip(images, dims=[3])
            feats_flip = extractor.extract_batch(flipped)
            all_x.append(feats)
            all_y.append(labels.numpy())
            all_x.append(feats_flip)
            all_y.append(labels.numpy())
        else:
            all_x.append(feats)
            all_y.append(labels.numpy())

    X = np.concatenate(all_x, axis=0)
    y = np.concatenate(all_y, axis=0)

    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, X=X, y=y)

    return X, y
