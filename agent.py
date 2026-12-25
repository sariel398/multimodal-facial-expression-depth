"""Cross-platform Google Antigravity SDK agent (supports Ollama everywhere and Apple MLX on macOS)."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import platform
from pathlib import Path

from fer_depth.dataset import get_fer2013_dataloaders, get_fer2013_path
from fer_depth.features import FusedFeatureExtractor, extract_dataset_features
from fer_depth.multi_subject import analyze_multi_subject_scene


def prepare_fer2013_dataset() -> str:
    """Download/verify Kaggle FER2013 dataset and return split counts."""
    path = get_fer2013_path()
    train_loader, test_loader, classes = get_fer2013_dataloaders(batch_size=64)
    return json.dumps({
        "dataset_path": str(path),
        "classes": classes,
        "train_samples": len(train_loader.dataset),
        "test_samples": len(test_loader.dataset),
    })


def run_training_pipeline(
    max_train: int = 500,
    max_test: int = 200,
    epochs: int = 80,
    use_depth: bool = True,
) -> str:
    """Train MLX Logistic Regression on PyTorch-preprocessed FER2013 fused with Depth Pro 2."""
    from fer_depth.mlx_model import train_mlx_logistic_regression

    train_loader, test_loader, classes = get_fer2013_dataloaders(
        batch_size=32,
        image_size=128,
        max_train_samples=max_train,
        max_test_samples=max_test,
    )
    extractor = FusedFeatureExtractor(depth_preset="depthpro2-s", use_depth=use_depth)
    cache_dir = Path("artifacts/cache")
    tag = "depthpro2-s" if use_depth else "nodepth"

    X_train, y_train = extract_dataset_features(
        train_loader,
        extractor,
        cache_path=cache_dir / f"train_{tag}_128_n{max_train}.npz",
    )
    X_test, y_test = extract_dataset_features(
        test_loader,
        extractor,
        cache_path=cache_dir / f"test_{tag}_128_n{max_test}.npz",
    )
    res = train_mlx_logistic_regression(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        class_names=classes,
        epochs=epochs,
    )
    return json.dumps({
        "backend": "mlx",
        "train_accuracy": round(res.train_accuracy, 4),
        "test_accuracy": round(res.test_accuracy, 4),
        "weights_safetensors": str(res.weights_path),
        "meta_json": str(res.meta_path),
        "report": res.report,
    })


def analyze_scene(image_path: str, output_path: str = "artifacts/multi_subject_output.jpg") -> str:
    """Analyze a multi-subject image using Depth Pro 2 + Logistic Regression."""
    preds = analyze_multi_subject_scene(
        image_path=image_path,
        checkpoint_path="auto",
        output_image_path=output_path,
    )
    return json.dumps([
        {
            "subject_id": p.subject_id,
            "bbox": p.bbox,
            "emotion": p.emotion,
            "confidence": round(p.confidence, 4),
            "distance_m": round(p.distance_m, 3),
            "is_foreground": p.is_foreground,
        }
        for p in preds
    ])


def _pick_backend(requested: str) -> str:
    if requested != "auto":
        return requested
    is_mac_arm = platform.system() == "Darwin" and platform.machine() == "arm64"
    has_mlx = is_mac_arm and importlib.util.find_spec("mlx") is not None
    if not has_mlx:
        return "ollama"
    from fer_depth.ollama_client import check_ollama_status

    ollama_up, _ = check_ollama_status(timeout=1.0)
    return "ollama" if ollama_up else "mlx"


async def _run_mlx_agent(prompt: str | None) -> None:
    from google.antigravity import Agent, LocalOpenAIAgentConfig

    mlx_model = os.getenv("MLX_MODEL", "mlx-community/Qwen2.5-3B-Instruct-4bit")
    mlx_base_url = os.getenv("MLX_BASE_URL", "http://localhost:8080/v1")

    config = LocalOpenAIAgentConfig(
        model=mlx_model,
        base_url=mlx_base_url,
        tools=[prepare_fer2013_dataset, run_training_pipeline, analyze_scene],
        system_instructions=(
            "Tu es un assistant ML expert en vision par ordinateur. Tu pilotes "
            "l'entraînement d'une régression logistique MLX sur FER2013 (préprocessing PyTorch) "
            "fusionnée avec Apple Depth Pro 2, ainsi que l'inférence multi-sujets."
        ),
    ).lightweight()

    async with Agent(config=config) as agent:
        default_prompt = (
            "Vérifie le dataset FER2013 puis lance un entraînement rapide (500 train / 200 test) "
            "en MLX avec Depth Pro 2 et résume les performances."
        )
        response = await agent.chat(prompt or default_prompt)
        async for chunk in response:
            print(chunk, end="", flush=True)
        print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local AI Agent for FER + Depth Pro 2 (auto-selects Ollama or Apple MLX)."
    )
    parser.add_argument("--backend", choices=["auto", "ollama", "mlx"], default="auto")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--interactive", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    backend = _pick_backend(args.backend)
    if backend == "ollama":
        from agent_ollama import run_agent
        from fer_depth.ollama_client import DEFAULT_OLLAMA_CHAT_MODEL, DEFAULT_OLLAMA_HOST

        model = args.model or os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_CHAT_MODEL)
        base_url = args.base_url or os.getenv("OLLAMA_BASE_URL", os.getenv("OLLAMA_HOST", DEFAULT_OLLAMA_HOST))
        asyncio.run(
            run_agent(
                model=model,
                base_url=base_url,
                prompt=args.prompt,
                interactive=args.interactive,
            )
        )
    else:
        asyncio.run(_run_mlx_agent(args.prompt))


if __name__ == "__main__":
    main()
