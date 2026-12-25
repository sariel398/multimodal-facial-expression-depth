"""Remote RTX 5070 webhook/HTTP inference server for FER + Depth Pro 2."""

from __future__ import annotations

import base64
import os
from contextlib import asynccontextmanager
from typing import Any

import cv2
import numpy as np
import requests
import torch
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from fer_depth.dataset import build_fer_transforms, crop_square_face
from fer_depth.features import FusedFeatureExtractor, extract_depth_statistics_batch
from fer_depth.model import load_trained_logreg
from fer_depth.multi_subject import detect_faces

STATE: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: Starlette):
    # Prevent PyTorch from spinning all 24/32 threads on i9-14900KF
    torch.set_num_threads(2)
    ckpt_path = os.getenv("FER_CHECKPOINT", "artifacts/fer_depth_logreg.pt")
    depth_preset = os.getenv("DEPTH_PRESET", "depthpro2-s")
    logreg, scaler, class_names, meta = load_trained_logreg(ckpt_path, device="cpu")
    backbone_name = meta["backbone_name"]
    image_size = meta["image_size"]
    extractor = FusedFeatureExtractor(
        depth_preset=depth_preset,
        backbone_name=backbone_name,
        use_depth=True,
    )
    dev = extractor.device
    STATE["extractor"] = extractor
    STATE["logreg"] = logreg.to(dev).eval()
    STATE["scaler_mean"] = torch.from_numpy(scaler.mean_.astype(np.float32)).to(dev)
    STATE["scaler_scale"] = torch.from_numpy(scaler.scale_.astype(np.float32)).to(dev)
    STATE["class_names"] = class_names
    STATE["fer_transform"] = build_fer_transforms(
        image_size=image_size,
        augment=False,
        backbone_name=backbone_name,
    )
    STATE["depth_max_width"] = int(os.getenv("DEPTH_WIDTH", "384"))
    STATE["cached_f_px"] = None
    STATE["cached_shape"] = None
    print(f"[pc_server] Loaded {backbone_name} + {depth_preset} on {dev} (full GPU offload)")
    yield
    STATE.clear()


@torch.inference_mode()
def run_inference(
    rgb: np.ndarray,
    return_annotated: bool = True,
    return_heatmap: bool = False,
) -> dict[str, Any]:
    boxes = detect_faces(rgb)
    if not boxes and not return_heatmap:
        return {"subjects": [], "annotated_jpeg_b64": None, "heatmap_jpeg_b64": None}

    extractor: FusedFeatureExtractor = STATE["extractor"]
    logreg = STATE["logreg"]
    scaler_mean: torch.Tensor = STATE["scaler_mean"]
    scaler_scale: torch.Tensor = STATE["scaler_scale"]
    class_names = STATE["class_names"]
    fer_transform = STATE["fer_transform"]
    depth_max_width = STATE.get("depth_max_width", 384)

    img_h, img_w = rgb.shape[:2]
    if STATE.get("cached_shape") != (img_h, img_w):
        STATE["cached_f_px"] = None
        STATE["cached_shape"] = (img_h, img_w)

    scene_depth, new_f_px = extractor.infer_scene_depth(
        rgb,
        f_px=STATE.get("cached_f_px"),
        max_width=depth_max_width if depth_max_width > 0 else None,
    )
    if STATE.get("cached_f_px") is None and new_f_px is not None:
        STATE["cached_f_px"] = new_f_px.detach()
    depth_h, depth_w = scene_depth.shape

    subjects = []
    if boxes:
        crops = [fer_transform(crop_square_face(rgb, box, margin=0.12)) for box in boxes]
        crop_batch = torch.stack(crops, dim=0)
        n_faces = crop_batch.size(0)
        both = torch.cat([crop_batch, torch.flip(crop_batch, dims=[3])], dim=0)
        vis_both = extractor.extract_visual_batch(both)
        visual_feats = 0.5 * (vis_both[:n_faces] + vis_both[n_faces:])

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

        depth_feats = torch.stack(depth_feats_list, dim=0)
        fused = torch.nan_to_num(
            torch.cat([visual_feats, depth_feats], dim=1),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        fused_scaled = (fused - scaler_mean) / scaler_scale
        probs = torch.softmax(logreg(fused_scaled), dim=1)

        for idx, (x, y, w, h) in enumerate(boxes):
            pred_idx = int(probs[idx].argmax().item())
            subjects.append({
                "subject_id": idx + 1,
                "bbox": [x, y, w, h],
                "emotion": class_names[pred_idx],
                "confidence": round(float(probs[idx, pred_idx].item()), 4),
                "distance_m": round(distances[idx], 3),
                "is_foreground": False,
            })

    subjects.sort(key=lambda s: s["distance_m"])
    if subjects:
        subjects[0]["is_foreground"] = True

    annotated_b64 = None
    if return_annotated:
        annotated = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for s in subjects:
            x, y, w, h = s["bbox"]
            color = (0, 220, 0) if s["is_foreground"] else (255, 165, 0)
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            tag = "FG" if s["is_foreground"] else "BG"
            label = f"[{tag}] {s['emotion']} ({s['confidence']:.0%}) | {s['distance_m']:.2f}m"
            cv2.putText(
                annotated,
                label,
                (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )
        ok, buf = cv2.imencode(".jpg", annotated)
        if ok:
            annotated_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    heatmap_b64 = None
    if return_heatmap:
        inv = 1.0 / torch.clamp(scene_depth, min=0.25, max=10.0)
        inv_min = inv.min()
        inv_max = inv.max()
        norm = ((inv - inv_min) / torch.clamp(inv_max - inv_min, min=1e-6) * 255.0).byte().cpu().numpy()
        heatmap_bgr = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
        if heatmap_bgr.shape[:2] != (img_h, img_w):
            heatmap_bgr = cv2.resize(heatmap_bgr, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
        ok_hm, buf_hm = cv2.imencode(".jpg", heatmap_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if ok_hm:
            heatmap_b64 = base64.b64encode(buf_hm.tobytes()).decode("ascii")

    return {
        "subjects": subjects,
        "annotated_jpeg_b64": annotated_b64,
        "heatmap_jpeg_b64": heatmap_b64,
    }


async def health(request: Request) -> JSONResponse:
    extractor: FusedFeatureExtractor = STATE["extractor"]
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return JSONResponse({
        "status": "ok",
        "device": str(extractor.device),
        "gpu": gpu_name,
        "backbone": extractor.backbone_name,
    })


async def webhook_analyze(request: Request) -> JSONResponse:
    form = await request.form()
    upload = form.get("image")
    if upload is None:
        return JSONResponse({"error": "Missing 'image' file field"}, status_code=400)

    raw_bytes = await upload.read()
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return JSONResponse({"error": "Invalid image data"}, status_code=400)

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    annotate_param = form.get("annotate") or request.query_params.get("annotate", "1")
    want_annotated = str(annotate_param).lower() not in ("0", "false", "no")
    heatmap_param = form.get("heatmap") or request.query_params.get("heatmap", "0")
    want_heatmap = str(heatmap_param).lower() in ("1", "true", "yes")
    result = run_inference(rgb, return_annotated=want_annotated, return_heatmap=want_heatmap)

    callback_url = form.get("callback_url") or request.query_params.get("callback_url")
    if callback_url:
        try:
            requests.post(
                str(callback_url),
                json={"subjects": result["subjects"]},
                timeout=5,
            )
        except Exception as exc:
            result["callback_error"] = str(exc)

    return JSONResponse(result)


app = Starlette(
    routes=[
        Route("/health", health, methods=["GET"]),
        Route("/webhook/analyze", webhook_analyze, methods=["POST"]),
    ],
    lifespan=lifespan,
)


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
