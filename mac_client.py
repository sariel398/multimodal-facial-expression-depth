"""Mac input/output client sending images or real-time webcam video to the RTX 5070 PC."""

from __future__ import annotations

import argparse
import base64
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mac client (input/output) -> PC RTX 5070 webhook (real-time processing)."
    )
    parser.add_argument(
        "--server",
        type=str,
        default="http://127.0.0.1:8000",
        help="Base URL of the PC webhook server.",
    )
    parser.add_argument("--image", type=str, default=None, help="Path to an image file.")
    parser.add_argument("--webcam", action="store_true", help="Run real-time webcam video via PC.")
    parser.add_argument("--camera-id", type=int, default=0)
    parser.add_argument(
        "--send-width",
        type=int,
        default=640,
        help="Resize frame width before sending to PC for lower latency (0 = keep original).",
    )
    parser.add_argument("--callback-url", type=str, default=None, help="Optional webhook callback URL.")
    parser.add_argument("--output", type=str, default="artifacts/pc_webhook_output.jpg")
    return parser.parse_args()


def send_frame_bytes(
    server_url: str,
    jpeg_bytes: bytes,
    output_path: str | None = None,
    callback_url: str | None = None,
    session: requests.Session | None = None,
    annotate: bool = True,
    heatmap: bool = False,
) -> dict[str, Any]:
    url = f"{server_url.rstrip('/')}/webhook/analyze"
    files = {"image": ("frame.jpg", jpeg_bytes, "image/jpeg")}
    data: dict[str, str] = {
        "annotate": "1" if annotate else "0",
        "heatmap": "1" if heatmap else "0",
    }
    if callback_url:
        data["callback_url"] = callback_url
    client = session or requests
    resp = client.post(url, files=files, data=data, timeout=30)
    resp.raise_for_status()
    payload = resp.json()

    if output_path and payload.get("annotated_jpeg_b64"):
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(base64.b64decode(payload["annotated_jpeg_b64"]))
    return payload


def draw_subjects_overlay(
    frame,
    subjects: list[dict[str, Any]],
    scale_x: float,
    scale_y: float,
    latency_ms: float | None,
    heatmap_on: bool,
) -> tuple[int, int, int, int]:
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

    hud = f"RTX 5070 | {len(subjects)} sujet(s)"
    if latency_ms is not None:
        hud += f" | {latency_ms:.0f} ms ({1000.0 / max(latency_ms, 1.0):.1f} FPS)"
    cv2.putText(frame, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Clickable Heatmap toggle button in top-right corner
    fh, fw = frame.shape[:2]
    bx1, by1, bx2, by2 = fw - 210, 10, fw - 12, 46
    btn_color = (0, 140, 255) if heatmap_on else (60, 60, 60)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), btn_color, -1)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (255, 255, 255), 1)
    btn_text = "[H] Heatmap: ON" if heatmap_on else "[H] Heatmap: OFF"
    cv2.putText(frame, btn_text, (bx1 + 10, by1 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return (bx1, by1, bx2, by2)


def run_webcam_realtime(
    server_url: str,
    camera_id: int,
    send_width: int,
    callback_url: str | None,
) -> None:
    print(f"Ouverture de la caméra {camera_id}...", flush=True)
    cap = cv2.VideoCapture(camera_id, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir la caméra {camera_id}")

    lock = threading.Lock()
    stop_event = threading.Event()
    shared: dict[str, Any] = {
        "latest_jpeg": None,
        "scale_x": 1.0,
        "scale_y": 1.0,
        "subjects": [],
        "latency_ms": None,
        "heatmap_on": False,
        "heatmap_bgr": None,
        "btn_rect": (0, 0, 0, 0),
    }

    win_name = "FER + Depth Pro 2 Temps Reel (RTX 5070) - h=Heatmap, q=Quitter"
    cv2.namedWindow(win_name)

    def on_mouse(event, mx, my, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            bx1, by1, bx2, by2 = shared["btn_rect"]
            if bx1 <= mx <= bx2 and by1 <= my <= by2:
                with lock:
                    shared["heatmap_on"] = not shared["heatmap_on"]
                    if not shared["heatmap_on"]:
                        shared["heatmap_bgr"] = None

    cv2.setMouseCallback(win_name, on_mouse)

    def worker() -> None:
        session = requests.Session()
        while not stop_event.is_set():
            with lock:
                jpeg_bytes = shared["latest_jpeg"]
                shared["latest_jpeg"] = None
                want_hm = shared["heatmap_on"]
            if jpeg_bytes is None:
                time.sleep(0.005)
                continue
            t0 = time.perf_counter()
            try:
                payload = send_frame_bytes(
                    server_url=server_url,
                    jpeg_bytes=jpeg_bytes,
                    callback_url=callback_url,
                    session=session,
                    annotate=False,
                    heatmap=want_hm,
                )
                dt_ms = (time.perf_counter() - t0) * 1000.0
                hm_bgr = None
                if want_hm and payload.get("heatmap_jpeg_b64"):
                    hm_arr = np.frombuffer(base64.b64decode(payload["heatmap_jpeg_b64"]), dtype=np.uint8)
                    hm_bgr = cv2.imdecode(hm_arr, cv2.IMREAD_COLOR)
                with lock:
                    shared["subjects"] = payload.get("subjects", [])
                    shared["latency_ms"] = dt_ms
                    shared["heatmap_bgr"] = hm_bgr if shared["heatmap_on"] else None
            except Exception as exc:
                print(f"[warn] Erreur serveur PC: {exc}")
                time.sleep(0.2)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    print(f"Vidéo temps réel Mac -> RTX 5070 ({server_url}). 'h' ou clic = Heatmap, 'q' = quitter.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print(
                    f"Impossible de lire une frame depuis la caméra {camera_id}. "
                    "Essaie --camera-id 1 ou vérifie l'autorisation Caméra dans Réglages Système."
                )
                break

            h, w = frame.shape[:2]
            if send_width > 0 and w > send_width:
                target_h = int(h * (send_width / w))
                resized = cv2.resize(frame, (send_width, target_h))
                sx, sy = w / send_width, h / target_h
            else:
                resized = frame
                sx, sy = 1.0, 1.0

            ok_enc, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok_enc:
                with lock:
                    if shared["latest_jpeg"] is None:
                        shared["latest_jpeg"] = buf.tobytes()
                        shared["scale_x"] = sx
                        shared["scale_y"] = sy

            with lock:
                subjects = list(shared["subjects"])
                latency_ms = shared["latency_ms"]
                draw_sx = shared["scale_x"]
                draw_sy = shared["scale_y"]
                heatmap_on = shared["heatmap_on"]
                hm_bgr = shared["heatmap_bgr"]

            if heatmap_on and hm_bgr is not None:
                if hm_bgr.shape[:2] != (h, w):
                    hm_bgr = cv2.resize(hm_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
                frame = cv2.addWeighted(frame, 0.55, hm_bgr, 0.45, 0)

            shared["btn_rect"] = draw_subjects_overlay(
                frame, subjects, draw_sx, draw_sy, latency_ms, heatmap_on
            )
            cv2.imshow(win_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("h"):
                with lock:
                    shared["heatmap_on"] = not shared["heatmap_on"]
                    if not shared["heatmap_on"]:
                        shared["heatmap_bgr"] = None
    finally:
        stop_event.set()
        thread.join(timeout=2.0)
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    if args.webcam:
        run_webcam_realtime(args.server, args.camera_id, args.send_width, args.callback_url)
    elif args.image:
        jpeg_bytes = Path(args.image).read_bytes()
        payload = send_frame_bytes(
            args.server,
            jpeg_bytes,
            output_path=args.output,
            callback_url=args.callback_url,
            annotate=True,
        )
        subjects = payload.get("subjects", [])
        if not subjects:
            print("Aucun visage détecté.")
        for s in subjects:
            role = "Premier plan" if s["is_foreground"] else "Arrière-plan"
            print(
                f"Sujet #{s['subject_id']} [{role}] : {s['emotion']} "
                f"({s['confidence']:.1%}) | distance = {s['distance_m']:.2f} m"
            )
        if payload.get("annotated_jpeg_b64"):
            print(f"Image annotée reçue du PC et sauvegardée : {args.output}")
    else:
        raise SystemExit("Spécifie --image <chemin> ou --webcam")


if __name__ == "__main__":
    main()
