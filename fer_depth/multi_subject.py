"""Multi-subject facial expression + metric depth inference using Depth Pro 2 + MLX/PyTorch."""

from __future__ import annotations

import importlib.util
import platform
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch
from PIL import Image

from fer_depth.dataset import build_fer_transforms, crop_square_face
from fer_depth.features import (
    FusedFeatureExtractor,
    extract_depth_statistics_batch,
)
from fer_depth.model import load_trained_logreg

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_PATH = Path("artifacts/models/face_detection_yunet_2023mar.onnx")
_YUNET_DETECTOR = None


@dataclass
class SubjectPrediction:
    subject_id: int
    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    emotion: str
    confidence: float
    distance_m: float
    is_foreground: bool


def _get_yunet_detector(width: int, height: int):
    global _YUNET_DETECTOR
    if _YUNET_DETECTOR is None:
        if not YUNET_PATH.exists():
            YUNET_PATH.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(YUNET_URL, str(YUNET_PATH))
        _YUNET_DETECTOR = cv2.FaceDetectorYN_create(
            str(YUNET_PATH),
            "",
            (width, height),
            score_threshold=0.55,
            nms_threshold=0.3,
            top_k=50,
        )
    else:
        _YUNET_DETECTOR.setInputSize((width, height))
    return _YUNET_DETECTOR


def detect_faces(rgb_image: np.ndarray) -> List[tuple[int, int, int, int]]:
    """Detect all faces in an RGB image using OpenCV YuNet CNN (with Haar fallback)."""
    img_h, img_w = rgb_image.shape[:2]
    try:
        bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        detector = _get_yunet_detector(img_w, img_h)
        _, raw_faces = detector.detect(bgr)
        if raw_faces is None or len(raw_faces) == 0:
            return []
        boxes: List[tuple[int, int, int, int]] = []
        for det in raw_faces:
            x, y, w, h = int(det[0]), int(det[1]), int(det[2]), int(det[3])
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(img_w, x + w)
            y2 = min(img_h, y + h)
            if x2 - x1 >= 20 and y2 - y1 >= 20:
                boxes.append((x1, y1, x2 - x1, y2 - y1))
        return boxes
    except Exception:
        gray = cv2.equalizeHist(cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY))
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        face_cascade = cv2.CascadeClassifier(cascade_path)
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=3,
            minSize=(28, 28),
        )
        if len(faces) == 0:
            return []
        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]


def resolve_default_checkpoint(fast: bool = False) -> Path:
    """Pick the best local checkpoint format (MLX on Apple Silicon Mac, PyTorch elsewhere)."""
    is_apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
    has_mlx = is_apple_silicon and importlib.util.find_spec("mlx") is not None

    if has_mlx:
        candidates = (
            [
                Path("artifacts/fer_depth_logreg_fast_mlx.safetensors"),
                Path("artifacts/fer_depth_logreg_mlx.safetensors"),
            ]
            if fast
            else [Path("artifacts/fer_depth_logreg_mlx.safetensors")]
        )
    else:
        candidates = (
            [
                Path("artifacts/fer_depth_logreg_fast.pt"),
                Path("artifacts/fer_depth_logreg.pt"),
            ]
            if fast
            else [Path("artifacts/fer_depth_logreg.pt")]
        )

    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[-1]


@torch.inference_mode()
def analyze_multi_subject_scene(
    image_path: str | Path,
    checkpoint_path: str | Path = "auto",
    output_image_path: str | Path | None = "artifacts/multi_subject_output.jpg",
    depth_preset: str = "depthpro2-s",
    use_tta: bool = True,
    depth_max_width: int | None = None,
) -> List[SubjectPrediction]:
    """Detect multiple subjects, estimate metric depth with Depth Pro 2, and classify expressions."""
    rgb = np.array(Image.open(image_path).convert("RGB"))
    boxes = detect_faces(rgb)
    if not boxes:
        return []

    ckpt_path = (
        resolve_default_checkpoint()
        if str(checkpoint_path) == "auto"
        else Path(checkpoint_path)
    )
    use_mlx = ckpt_path.suffix == ".safetensors"
    if use_mlx:
        from fer_depth.mlx_model import load_mlx_logreg

        logreg, scaler, class_names, meta = load_mlx_logreg(ckpt_path)
    else:
        logreg, scaler, class_names, meta = load_trained_logreg(ckpt_path, device="cpu")

    backbone_name = meta["backbone_name"]
    image_size = meta["image_size"]
    extractor = FusedFeatureExtractor(
        depth_preset=depth_preset,
        backbone_name=backbone_name,
        use_depth=True,
    )
    fer_transform = build_fer_transforms(
        image_size=image_size,
        augment=False,
        backbone_name=backbone_name,
    )

    # Full-scene metric depth estimation via Depth Pro 2 (kept on device)
    scene_depth, _ = extractor.infer_scene_depth(rgb, max_width=depth_max_width)
    depth_h, depth_w = scene_depth.shape
    img_h, img_w = rgb.shape[:2]

    crops = [fer_transform(crop_square_face(rgb, box, margin=0.12)) for box in boxes]
    crop_batch = torch.stack(crops, dim=0)
    if use_tta:
        n_faces = crop_batch.size(0)
        both = torch.cat([crop_batch, torch.flip(crop_batch, dims=[3])], dim=0)
        vis_both = extractor.extract_visual_batch(both)
        visual_feats = (0.5 * (vis_both[:n_faces] + vis_both[n_faces:])).cpu().numpy().astype(np.float32)
    else:
        visual_feats = extractor.extract_visual_batch(crop_batch).cpu().numpy().astype(np.float32)

    depth_feats_list = []
    distances: list[float] = []
    for x, y, w, h in boxes:
        dx1 = max(0, int(x * depth_w / img_w))
        dx2 = min(depth_w, max(dx1 + 1, int((x + w) * depth_w / img_w)))
        dy1 = max(0, int(y * depth_h / img_h))
        dy2 = min(depth_h, max(dy1 + 1, int((y + h) * depth_h / img_h)))
        face_depth = scene_depth[dy1:dy2, dx1:dx2]
        depth_feats_list.append(extract_depth_statistics_batch(face_depth.unsqueeze(0))[0])
        distances.append(float(face_depth.median().item()))

    depth_feats = torch.stack(depth_feats_list, dim=0).cpu().numpy().astype(np.float32)
    fused = np.nan_to_num(np.concatenate([visual_feats, depth_feats], axis=1), nan=0.0, posinf=0.0, neginf=0.0)
    fused_scaled = scaler.transform(fused).astype(np.float32)

    if use_mlx:
        import mlx.core as mx
        import mlx.nn as mlx_nn

        probs_mx = mlx_nn.softmax(logreg(mx.array(fused_scaled)), axis=1)
        mx.eval(probs_mx)
        probs_np = np.array(probs_mx)
    else:
        probs_np = torch.softmax(logreg(torch.from_numpy(fused_scaled)), dim=1).numpy()

    predictions: List[SubjectPrediction] = []
    for idx, box in enumerate(boxes):
        pred_idx = int(np.argmax(probs_np[idx]))
        predictions.append(
            SubjectPrediction(
                subject_id=idx + 1,
                bbox=box,
                emotion=class_names[pred_idx],
                confidence=float(probs_np[idx, pred_idx]),
                distance_m=distances[idx],
                is_foreground=False,
            )
        )

    predictions.sort(key=lambda p: p.distance_m)
    if predictions:
        predictions[0].is_foreground = True

    if output_image_path is not None:
        annotated = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for p in predictions:
            x, y, w, h = p.bbox
            color = (0, 220, 0) if p.is_foreground else (255, 165, 0)
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            tag = "FG" if p.is_foreground else "BG"
            label = f"[{tag}] {p.emotion} ({p.confidence:.0%}) | {p.distance_m:.2f}m"
            cv2.putText(
                annotated,
                label,
                (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )
        out_path = Path(output_image_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), annotated)

    return predictions
