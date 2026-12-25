"""Cross-platform Ollama client for LLM summaries and Ollama Vision emotion analysis."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests

FER2013_CLASSES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
]

DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_CHAT_MODEL = "qwen2.5:3b"
DEFAULT_OLLAMA_VISION_MODEL = "gemma3:4b"


def normalize_ollama_host(url: str | None = None) -> str:
    """Return Ollama root URL without trailing slash or '/v1' suffix."""
    raw = (url or os.getenv("OLLAMA_HOST") or os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_HOST).strip()
    raw = raw.rstrip("/")
    if raw.endswith("/v1"):
        raw = raw[:-3]
    return raw.rstrip("/")


def ollama_openai_base_url(url: str | None = None) -> str:
    """Return Ollama's OpenAI-compatible '/v1' endpoint URL."""
    return f"{normalize_ollama_host(url)}/v1"


def _model_matches(requested: str, installed_names: list[str]) -> bool:
    req = requested.strip().lower()
    for name in installed_names:
        cand = name.strip().lower()
        if cand == req or cand == f"{req}:latest":
            return True
        if ":" not in req and cand.split(":", 1)[0] == req:
            return True
    return False


def check_ollama_status(
    model: str | None = None,
    base_url: str | None = None,
    timeout: float = 3.0,
) -> tuple[bool, str]:
    """Verify Ollama server reachability and whether the requested model is pulled."""
    host = normalize_ollama_host(base_url)
    try:
        resp = requests.get(f"{host}/api/tags", timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
    except requests.RequestException as exc:
        return (
            False,
            f"Ollama inaccessible sur {host} ({exc}). "
            "Installe Ollama (https://ollama.com) puis lance `ollama serve`.",
        )

    models = [m.get("name", "") for m in payload.get("models", []) if m.get("name")]
    if model and not _model_matches(model, models):
        avail = ", ".join(models[:6]) if models else "aucun"
        return (
            False,
            f"Modèle Ollama '{model}' introuvable sur {host} (disponibles : {avail}). "
            f"Lance : ollama pull {model}",
        )
    return (True, f"Ollama prêt sur {host}" + (f" (modèle: {model})" if model else ""))


def summarize_detections_with_ollama(
    subjects: list[dict[str, Any]],
    model: str = DEFAULT_OLLAMA_CHAT_MODEL,
    base_url: str | None = None,
    timeout: float = 45.0,
) -> str:
    """Ask a local Ollama LLM to summarize detected emotions and 3D distances in French."""
    host = normalize_ollama_host(base_url)
    if not subjects:
        return "Aucun visage détecté dans la scène."

    lines = []
    for s in subjects:
        role = "Premier plan" if s.get("is_foreground") else "Arrière-plan"
        dist = s.get("distance_m")
        dist_str = f"{dist:.2f} m" if isinstance(dist, (int, float)) else "n/a"
        conf = s.get("confidence")
        conf_str = f"{conf:.0%}" if isinstance(conf, (int, float)) else "n/a"
        lines.append(
            f"- Sujet #{s.get('subject_id', '?')} [{role}] : {s.get('emotion', '?')} "
            f"(confiance {conf_str}), distance {dist_str}"
        )

    prompt = (
        "Voici les résultats d'analyse faciale (expression + profondeur 3D) d'une scène :\n"
        + "\n".join(lines)
        + "\n\nRésume la scène en 2 à 3 phrases claires en français "
        "(qui est au premier plan, l'émotion dominante et la cohérence des distances)."
    )

    resp = requests.post(
        f"{host}/api/chat",
        json={
            "model": model,
            "stream": False,
            "messages": [
                {
                    "role": "system",
                    "content": "Tu es un assistant concis en vision par ordinateur. Réponds en français.",
                },
                {"role": "user", "content": prompt},
            ],
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "").strip()


def _encode_image_b64(image: str | Path | np.ndarray, max_width: int = 768) -> str:
    if isinstance(image, (str, Path)):
        bgr = cv2.imread(str(image))
        if bgr is None:
            raise FileNotFoundError(f"Impossible de lire l'image : {image}")
    else:
        # Assume RGB ndarray when passed directly from inference pipeline
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    h, w = bgr.shape[:2]
    if max_width > 0 and w > max_width:
        target_h = max(32, int(round(h * max_width / w)))
        bgr = cv2.resize(bgr, (max_width, target_h), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError("Échec d'encodage JPEG de l'image pour Ollama Vision.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def analyze_image_with_ollama_vision(
    image: str | Path | np.ndarray,
    model: str = DEFAULT_OLLAMA_VISION_MODEL,
    base_url: str | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Analyze facial expressions directly with an Ollama multimodal (vision) model."""
    host = normalize_ollama_host(base_url)
    img_b64 = _encode_image_b64(image)
    allowed = ", ".join(FER2013_CLASSES)

    prompt = (
        "Analyze all human faces visible in this image. "
        f"Classify each face emotion strictly into one of: [{allowed}]. "
        "Return ONLY valid JSON with this exact schema:\n"
        '{"subjects": [{"subject_id": 1, "emotion": "happy", "confidence": 0.85, '
        '"is_foreground": true, "position": "center"}], '
        '"summary_fr": "Une courte phrase en français décrivant la scène."}'
    )

    resp = requests.post(
        f"{host}/api/chat",
        json={
            "model": model,
            "stream": False,
            "format": "json",
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [img_b64],
                }
            ],
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    raw_text = resp.json().get("message", {}).get("content", "").strip()

    try:
        parsed = json.loads(raw_text)
        subjects = parsed.get("subjects", [])
        if isinstance(subjects, list):
            for idx, subj in enumerate(subjects):
                subj.setdefault("subject_id", idx + 1)
                emo = str(subj.get("emotion", "neutral")).lower().strip()
                subj["emotion"] = emo if emo in FER2013_CLASSES else "neutral"
                try:
                    subj["confidence"] = float(subj.get("confidence", 0.7))
                except (TypeError, ValueError):
                    subj["confidence"] = 0.7
                subj["is_foreground"] = bool(subj.get("is_foreground", idx == 0))
            return {
                "model": model,
                "subjects": subjects,
                "summary_fr": str(parsed.get("summary_fr", "")).strip(),
                "raw": raw_text,
            }
    except json.JSONDecodeError:
        pass

    return {
        "model": model,
        "subjects": [],
        "summary_fr": raw_text,
        "raw": raw_text,
    }
