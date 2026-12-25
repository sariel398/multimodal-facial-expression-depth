"""Run optimized real-time FER + Depth Pro 2 multi-subject inference locally (MLX/MPS/CUDA/CPU + optional Ollama)."""

from __future__ import annotations

import argparse
import os
import platform
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from fer_depth.dataset import build_fer_transforms, crop_square_face
from fer_depth.features import FusedFeatureExtractor, extract_depth_statistics_batch
from fer_depth.model import load_trained_logreg
from fer_depth.multi_subject import (
    analyze_multi_subject_scene,
    detect_faces,
    resolve_default_checkpoint,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optimized local real-time inference with Depth Pro 2 + Logistic Regression (MLX or PyTorch)."
    )
    parser.add_argument("--image", type=str, default=None, help="Path to an input image.")
    parser.add_argument("--webcam", action="store_true", help="Run real-time webcam video.")
    parser.add_argument("--camera-id", type=int, default=0)
    parser.add_argument(
        "--send-width",
        type=int,
        default=640,
        help="Resize frame width for faster local inference (0 = keep original).",
    )
    parser.add_argument(
        "--depth-width",
        type=int,
        default=384,
        help="Max width passed to Depth Pro 2 during webcam inference (0 = same as send-width).",
    )
    parser.add_argument(
        "--depth-every",
        type=int,
        default=0,
        help="Run Depth Pro 2 every N frames in webcam mode (0 = auto: 1 on GPU/MPS, 2 on CPU).",
    )
    parser.add_argument(
        "--tta",
        action="store_true",
        help="Enable horizontal-flip TTA in webcam mode (slower, slightly more accurate).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Prefer the fast lightweight checkpoint (if available) for CPU/laptop speed.",
    )
    parser.add_argument(
        "--smooth",
        type=float,
        default=0.45,
        help="Temporal EMA smoothing factor for webcam predictions (0 = disabled).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="auto",
        help="Checkpoint path (.safetensors or .pt), or 'auto' for OS detection.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="artifacts/mac_local_output.jpg",
    )
    parser.add_argument(
        "--ollama-model",
        type=str,
        default=None,
        help="Optional Ollama LLM model (e.g. qwen2.5:3b) for scene commentary.",
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        help="Ollama server URL (default: http://localhost:11434).",
    )
    return parser.parse_args()


def _resolve_checkpoint(checkpoint_arg: str, fast: bool) -> Path:
    if checkpoint_arg == "auto":
        return resolve_default_checkpoint(fast=fast)
    return Path(checkpoint_arg)


def _runtime_label(device: torch.device, use_mlx: bool, backbone_name: str) -> str:
    if use_mlx and device.type == "mps":
        backend = "Mac MLX+MPS"
    elif use_mlx:
        backend = f"Mac MLX+{device.type.upper()}"
    elif device.type == "cuda":
        backend = "CUDA"
    elif device.type == "mps":
        backend = "PyTorch MPS"
    else:
        backend = "CPU"
    return f"{backend} ({backbone_name})"


def _match_prev_track(
    bbox: list[int],
    prev_tracks: list[dict[str, Any]],
) -> dict[str, Any] | None:
    x, y, w, h = bbox
    cx, cy = x + 0.5 * w, y + 0.5 * h
    best_track = None
    best_dist = float("inf")
    max_dist = max(w, h) * 0.9
    for tr in prev_tracks:
        px, py, pw, ph = tr["bbox"]
        pcx, pcy = px + 0.5 * pw, py + 0.5 * ph
        dist = ((cx - pcx) ** 2 + (cy - pcy) ** 2) ** 0.5
        if dist < max_dist and dist < best_dist:
            best_dist = dist
            best_track = tr
    return best_track


def _render_depth_heatmap_bgr(
    scene_depth: torch.Tensor,
    target_w: int,
    target_h: int,
) -> np.ndarray | None:
    inv = 1.0 / torch.clamp(scene_depth, min=0.25, max=10.0)
    inv_min = inv.min()
    inv_max = inv.max()
    norm = ((inv - inv_min) / torch.clamp(inv_max - inv_min, min=1e-6) * 255.0).byte().cpu().numpy()
    heatmap_bgr = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    if heatmap_bgr.shape[:2] != (target_h, target_w):
        heatmap_bgr = cv2.resize(heatmap_bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return heatmap_bgr


def run_image(
    image_path: str,
    checkpoint: str,
    output_path: str,
    fast: bool = False,
    ollama_model: str | None = None,
    ollama_url: str = "http://localhost:11434",
) -> None:
    ckpt_path = _resolve_checkpoint(checkpoint, fast=fast)
    preds = analyze_multi_subject_scene(
        image_path=image_path,
        checkpoint_path=ckpt_path,
        output_image_path=output_path,
        use_tta=not fast,
    )
    if not preds:
        print("Aucun visage détecté.")
        return

    subjects_dicts = []
    for p in preds:
        role = "Premier plan" if p.is_foreground else "Arrière-plan"
        print(
            f"Sujet #{p.subject_id} [{role}] : {p.emotion} "
            f"({p.confidence:.1%}) | distance = {p.distance_m:.2f} m | bbox={p.bbox}"
        )
        subjects_dicts.append({
            "subject_id": p.subject_id,
            "bbox": list(p.bbox),
            "emotion": p.emotion,
            "confidence": p.confidence,
            "distance_m": p.distance_m,
            "is_foreground": p.is_foreground,
        })
    print(f"Image annotée sauvegardée : {output_path}")

    if ollama_model:
        from fer_depth.ollama_client import check_ollama_status, summarize_detections_with_ollama

        ok, msg = check_ollama_status(ollama_model, base_url=ollama_url)
        if not ok:
            print(f"[Ollama] {msg}")
        else:
            summary = summarize_detections_with_ollama(
                subjects_dicts,
                model=ollama_model,
                base_url=ollama_url,
            )
            print(f"\n[Ollama - {ollama_model}]\n{summary}")


def draw_subjects_overlay(
    frame: np.ndarray,
    subjects: list[dict[str, Any]],
    scale_x: float,
    scale_y: float,
    latency_ms: float | None,
    runtime_tag: str,
    heatmap_on: bool,
    ollama_enabled: bool,
    ollama_text: str | None = None,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    for s in subjects:
        x, y, w, h = s["bbox"]
        rx, ry = int(x * scale_x), int(y * scale_y)
        rw, rh = int(w * scale_x), int(h * scale_y)
        color = (0, 220, 0) if s["is_foreground"] else (0, 165, 255)
        cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), color, 2)
        tag = "FG" if s["is_foreground"] else "BG"
        label = f"[{tag}] {s['emotion']} ({s['confidence']:.0%}) | {s['distance_m']:.2f}m"
        cv2.putText(
            frame,
            label,
            (rx, max(24, ry - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

    hud = f"{runtime_tag} | {len(subjects)} sujet(s)"
    if latency_ms is not None:
        hud += f" | {latency_ms:.0f} ms ({1000.0 / max(latency_ms, 1.0):.1f} FPS)"
    cv2.putText(frame, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    fh, fw = frame.shape[:2]
    bx1, by1, bx2, by2 = fw - 210, 10, fw - 12, 46
    btn_color = (0, 140, 255) if heatmap_on else (60, 60, 60)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), btn_color, -1)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (255, 255, 255), 1)
    btn_text = "[H] Heatmap: ON" if heatmap_on else "[H] Heatmap: OFF"
    cv2.putText(frame, btn_text, (bx1 + 10, by1 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)

    obtn = (0, 0, 0, 0)
    if ollama_enabled:
        ox1, oy1, ox2, oy2 = fw - 210, 54, fw - 12, 90
        cv2.rectangle(frame, (ox1, oy1), (ox2, oy2), (80, 130, 50), -1)
        cv2.rectangle(frame, (ox1, oy1), (ox2, oy2), (255, 255, 255), 1)
        cv2.putText(frame, "[O] Analyse Ollama", (ox1 + 10, oy1 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)
        obtn = (ox1, oy1, ox2, oy2)

    if ollama_text:
        short = ollama_text.replace("\n", " ").strip()
        if len(short) > 105:
            short = short[:102] + "..."
        cv2.rectangle(frame, (8, fh - 40), (fw - 8, fh - 8), (20, 20, 20), -1)
        cv2.putText(frame, short, (14, fh - 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 255, 220), 1)

    return (bx1, by1, bx2, by2), obtn


@torch.inference_mode()
def run_webcam_realtime(
    camera_id: int,
    checkpoint: str,
    send_width: int,
    depth_width: int,
    depth_every: int,
    use_tta: bool,
    fast: bool,
    smooth_alpha: float,
    ollama_model: str | None,
    ollama_url: str,
) -> None:
    ckpt_path = _resolve_checkpoint(checkpoint, fast=fast)
    use_mlx = ckpt_path.suffix == ".safetensors"
    print(f"Chargement du modèle ({ckpt_path.name}, {'MLX' if use_mlx else 'PyTorch'})...")
    if use_mlx:
        from fer_depth.mlx_model import load_mlx_logreg

        logreg, scaler, class_names, meta = load_mlx_logreg(ckpt_path)
    else:
        logreg, scaler, class_names, meta = load_trained_logreg(ckpt_path, device="cpu")

    backbone_name = meta["backbone_name"]
    image_size = meta["image_size"]
    extractor = FusedFeatureExtractor(
        depth_preset="depthpro2-s",
        backbone_name=backbone_name,
        use_depth=True,
    )
    fer_transform = build_fer_transforms(
        image_size=image_size,
        augment=False,
        backbone_name=backbone_name,
    )
    runtime_tag = _runtime_label(extractor.device, use_mlx, backbone_name)
    effective_depth_every = depth_every if depth_every > 0 else (2 if extractor.device.type == "cpu" else 1)

    if ollama_model:
        from fer_depth.ollama_client import check_ollama_status

        ok_ol, msg_ol = check_ollama_status(ollama_model, base_url=ollama_url)
        print(f"[Ollama] {msg_ol}")

    if platform.system() == "Darwin":
        cap = cv2.VideoCapture(camera_id, cv2.CAP_AVFOUNDATION)
    elif platform.system() == "Windows":
        cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir la caméra {camera_id}")

    lock = threading.Lock()
    stop_event = threading.Event()
    shared: dict[str, Any] = {
        "latest_rgb": None,
        "scale_x": 1.0,
        "scale_y": 1.0,
        "subjects": [],
        "latency_ms": None,
        "heatmap_on": False,
        "heatmap_bgr": None,
        "btn_rect": (0, 0, 0, 0),
        "ollama_btn_rect": (0, 0, 0, 0),
        "ollama_text": None,
        "ollama_busy": False,
    }

    win_name = f"FER + Depth Pro 2 ({runtime_tag}) - h=Heatmap, q=Quitter"
    cv2.namedWindow(win_name)

    def trigger_ollama_summary() -> None:
        if not ollama_model:
            return
        with lock:
            if shared["ollama_busy"]:
                return
            snapshot = list(shared["subjects"])
            shared["ollama_busy"] = True
            shared["ollama_text"] = "Analyse Ollama en cours..."

        def _bg_ollama() -> None:
            from fer_depth.ollama_client import summarize_detections_with_ollama

            try:
                text = summarize_detections_with_ollama(
                    snapshot,
                    model=ollama_model,
                    base_url=ollama_url,
                )
                print(f"\n[Ollama - {ollama_model}] {text}")
            except Exception as exc:
                text = f"Erreur Ollama: {exc}"
            finally:
                with lock:
                    shared["ollama_text"] = text
                    shared["ollama_busy"] = False

        threading.Thread(target=_bg_ollama, daemon=True).start()

    def on_mouse(event, mx, my, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            bx1, by1, bx2, by2 = shared["btn_rect"]
            if bx1 <= mx <= bx2 and by1 <= my <= by2:
                with lock:
                    shared["heatmap_on"] = not shared["heatmap_on"]
                    if not shared["heatmap_on"]:
                        shared["heatmap_bgr"] = None
                return
            ox1, oy1, ox2, oy2 = shared["ollama_btn_rect"]
            if ollama_model and ox1 <= mx <= ox2 and oy1 <= my <= oy2:
                trigger_ollama_summary()

    cv2.setMouseCallback(win_name, on_mouse)

    def worker() -> None:
        cached_f_px: torch.Tensor | None = None
        cached_shape: tuple[int, int] | None = None
        cached_depth: torch.Tensor | None = None
        prev_tracks: list[dict[str, Any]] = []
        frame_idx = 0

        while not stop_event.is_set():
            with lock:
                rgb = shared["latest_rgb"]
                shared["latest_rgb"] = None
                want_hm = shared["heatmap_on"]
            if rgb is None:
                time.sleep(0.005)
                continue

            t0 = time.perf_counter()
            try:
                img_h, img_w = rgb.shape[:2]
                boxes = detect_faces(rgb)

                need_depth = (
                    cached_depth is None
                    or want_hm
                    or (frame_idx % effective_depth_every == 0)
                    or cached_shape != (img_h, img_w)
                )
                frame_idx += 1

                if boxes or want_hm:
                    if need_depth:
                        if cached_shape != (img_h, img_w):
                            cached_f_px = None
                            cached_shape = (img_h, img_w)
                        scene_depth, new_f_px = extractor.infer_scene_depth(
                            rgb,
                            f_px=cached_f_px,
                            max_width=depth_width if depth_width > 0 else None,
                        )
                        if cached_f_px is None and new_f_px is not None:
                            cached_f_px = new_f_px.detach()
                        cached_depth = scene_depth
                    else:
                        scene_depth = cached_depth

                if not boxes:
                    hm_bgr = (
                        _render_depth_heatmap_bgr(cached_depth, img_w, img_h)
                        if (want_hm and cached_depth is not None)
                        else None
                    )
                    prev_tracks = []
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    with lock:
                        shared["subjects"] = []
                        shared["latency_ms"] = dt_ms
                        shared["heatmap_bgr"] = hm_bgr if shared["heatmap_on"] else None
                    continue

                depth_h, depth_w = scene_depth.shape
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
                raw_distances: list[float] = []
                for x, y, w, h in boxes:
                    dx1 = max(0, int(x * depth_w / img_w))
                    dx2 = min(depth_w, max(dx1 + 1, int((x + w) * depth_w / img_w)))
                    dy1 = max(0, int(y * depth_h / img_h))
                    dy2 = min(depth_h, max(dy1 + 1, int((y + h) * depth_h / img_h)))
                    face_depth = scene_depth[dy1:dy2, dx1:dx2]
                    depth_feats_list.append(extract_depth_statistics_batch(face_depth.unsqueeze(0))[0])
                    raw_distances.append(float(face_depth.median().item()))

                depth_feats = torch.stack(depth_feats_list, dim=0).cpu().numpy().astype(np.float32)
                fused = np.nan_to_num(
                    np.concatenate([visual_feats, depth_feats], axis=1),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                fused_scaled = scaler.transform(fused).astype(np.float32)

                if use_mlx:
                    import mlx.core as mx
                    import mlx.nn as mlx_nn

                    probs_mx = mlx_nn.softmax(logreg(mx.array(fused_scaled)), axis=1)
                    mx.eval(probs_mx)
                    probs_np = np.array(probs_mx)
                else:
                    probs_np = torch.softmax(logreg(torch.from_numpy(fused_scaled)), dim=1).numpy()

                subjects: list[dict[str, Any]] = []
                new_tracks: list[dict[str, Any]] = []
                alpha = max(0.0, min(1.0, smooth_alpha))
                for idx, (x, y, w, h) in enumerate(boxes):
                    bbox_list = [x, y, w, h]
                    cur_probs = probs_np[idx]
                    cur_dist = raw_distances[idx]
                    if alpha > 0.0 and prev_tracks:
                        matched = _match_prev_track(bbox_list, prev_tracks)
                        if matched is not None:
                            cur_probs = alpha * matched["probs"] + (1.0 - alpha) * cur_probs
                            cur_dist = alpha * matched["dist"] + (1.0 - alpha) * cur_dist

                    pred_idx = int(np.argmax(cur_probs))
                    subjects.append({
                        "subject_id": idx + 1,
                        "bbox": bbox_list,
                        "emotion": class_names[pred_idx],
                        "confidence": float(cur_probs[pred_idx]),
                        "distance_m": float(cur_dist),
                        "is_foreground": False,
                    })
                    new_tracks.append({"bbox": bbox_list, "probs": cur_probs, "dist": cur_dist})

                prev_tracks = new_tracks
                subjects.sort(key=lambda s: s["distance_m"])
                if subjects:
                    subjects[0]["is_foreground"] = True

                hm_bgr = (
                    _render_depth_heatmap_bgr(scene_depth, img_w, img_h)
                    if want_hm
                    else None
                )

                dt_ms = (time.perf_counter() - t0) * 1000.0
                with lock:
                    shared["subjects"] = subjects
                    shared["latency_ms"] = dt_ms
                    shared["heatmap_bgr"] = hm_bgr if shared["heatmap_on"] else None
            except Exception as exc:
                print(f"[warn] Erreur inférence locale: {exc}")
                time.sleep(0.1)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    hints = "'h'=Heatmap, 'q'=quitter" + (", 'o'=Ollama" if ollama_model else "")
    print(f"Vidéo temps réel locale ({runtime_tag}). {hints}.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            h, w = frame.shape[:2]
            if send_width > 0 and w > send_width:
                target_h = int(h * (send_width / w))
                resized = cv2.resize(frame, (send_width, target_h))
                sx, sy = w / send_width, h / target_h
            else:
                resized = frame
                sx, sy = 1.0, 1.0

            with lock:
                if shared["latest_rgb"] is None:
                    shared["latest_rgb"] = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                    shared["scale_x"] = sx
                    shared["scale_y"] = sy
                subjects = list(shared["subjects"])
                latency_ms = shared["latency_ms"]
                draw_sx = shared["scale_x"]
                draw_sy = shared["scale_y"]
                heatmap_on = shared["heatmap_on"]
                hm_bgr = shared["heatmap_bgr"]
                ollama_text = shared["ollama_text"]

            if heatmap_on and hm_bgr is not None:
                if hm_bgr.shape[:2] != (h, w):
                    hm_bgr = cv2.resize(hm_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
                frame = cv2.addWeighted(frame, 0.55, hm_bgr, 0.45, 0)

            btn_rect, obtn_rect = draw_subjects_overlay(
                frame,
                subjects,
                draw_sx,
                draw_sy,
                latency_ms,
                runtime_tag,
                heatmap_on,
                ollama_enabled=bool(ollama_model),
                ollama_text=ollama_text,
            )
            shared["btn_rect"] = btn_rect
            shared["ollama_btn_rect"] = obtn_rect

            cv2.imshow(win_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("h"):
                with lock:
                    shared["heatmap_on"] = not shared["heatmap_on"]
                    if not shared["heatmap_on"]:
                        shared["heatmap_bgr"] = None
            if key == ord("o") and ollama_model:
                trigger_ollama_summary()
    finally:
        stop_event.set()
        thread.join(timeout=2.0)
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    if args.webcam:
        run_webcam_realtime(
            camera_id=args.camera_id,
            checkpoint=args.checkpoint,
            send_width=args.send_width,
            depth_width=args.depth_width,
            depth_every=args.depth_every,
            use_tta=args.tta,
            fast=args.fast,
            smooth_alpha=args.smooth,
            ollama_model=args.ollama_model,
            ollama_url=args.ollama_url,
        )
    elif args.image:
        run_image(
            image_path=args.image,
            checkpoint=args.checkpoint,
            output_path=args.output,
            fast=args.fast,
            ollama_model=args.ollama_model,
            ollama_url=args.ollama_url,
        )
    else:
        raise SystemExit("Spécifie --image <chemin> ou --webcam")


if __name__ == "__main__":
    main()
