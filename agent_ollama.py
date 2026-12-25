"""100% cross-platform Google Antigravity SDK agent backed by Ollama (Windows / Linux / macOS)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from fer_depth.dataset import get_fer2013_dataloaders, get_fer2013_path
from fer_depth.features import FusedFeatureExtractor, extract_dataset_features, get_best_device
from fer_depth.model import export_pytorch_to_mlx, train_logistic_regression
from fer_depth.multi_subject import analyze_multi_subject_scene, resolve_default_checkpoint
from fer_depth.ollama_client import (
    DEFAULT_OLLAMA_CHAT_MODEL,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OLLAMA_VISION_MODEL,
    analyze_image_with_ollama_vision,
    check_ollama_status,
    ollama_openai_base_url,
)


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
    backbone: str = "siglip2_b16",
) -> str:
    """Train PyTorch Logistic Regression (CUDA/MPS/CPU) on FER2013 fused with Depth Pro 2."""
    device = get_best_device()
    train_loader, test_loader, classes = get_fer2013_dataloaders(
        batch_size=64,
        image_size=224,
        backbone_name=backbone,
        max_train_samples=max_train,
        max_test_samples=max_test,
    )
    extractor = FusedFeatureExtractor(
        depth_preset="depthpro2-s",
        backbone_name=backbone,
        device=device,
        use_depth=use_depth,
    )
    cache_dir = Path("artifacts/cache")
    tag = f"{backbone}_{'depthpro2-s' if use_depth else 'nodepth'}_224"

    X_train, y_train = extract_dataset_features(
        train_loader,
        extractor,
        cache_path=cache_dir / f"train_{tag}_n{max_train}.npz",
    )
    X_test, y_test = extract_dataset_features(
        test_loader,
        extractor,
        cache_path=cache_dir / f"test_{tag}_n{max_test}.npz",
    )
    ckpt_out = Path("artifacts/fer_depth_logreg.pt")
    res = train_logistic_regression(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        class_names=classes,
        checkpoint_path=ckpt_out,
        epochs=epochs,
        backbone_name=backbone,
        image_size=224,
        device=device,
    )
    st_path, json_path = export_pytorch_to_mlx(res.checkpoint_path)
    return json.dumps({
        "backend": f"pytorch ({device})",
        "backbone": backbone,
        "train_accuracy": round(res.train_accuracy, 4),
        "test_accuracy": round(res.test_accuracy, 4),
        "best_weight_decay": res.best_weight_decay,
        "checkpoint_pt": str(res.checkpoint_path),
        "mlx_safetensors": str(st_path),
        "mlx_meta": str(json_path),
        "report": res.report,
    })


def analyze_scene(
    image_path: str,
    output_path: str = "artifacts/ollama_scene_output.jpg",
) -> str:
    """Analyze a multi-subject image using Depth Pro 2 + Logistic Regression."""
    ckpt = resolve_default_checkpoint()
    preds = analyze_multi_subject_scene(
        image_path=image_path,
        checkpoint_path=ckpt,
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


def analyze_scene_with_ollama_vision(
    image_path: str,
    vision_model: str = DEFAULT_OLLAMA_VISION_MODEL,
) -> str:
    """Fallback pure-Ollama VLM emotion analysis without PyTorch or Depth Pro 2."""
    result = analyze_image_with_ollama_vision(
        image=image_path,
        model=vision_model,
        base_url=os.getenv("OLLAMA_HOST", DEFAULT_OLLAMA_HOST),
    )
    return json.dumps(result, ensure_ascii=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cross-platform Antigravity Agent backed by local Ollama."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_CHAT_MODEL),
        help="Ollama chat model name (default: qwen2.5:3b).",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=os.getenv("OLLAMA_BASE_URL", os.getenv("OLLAMA_HOST", DEFAULT_OLLAMA_HOST)),
        help="Ollama server URL (e.g. http://localhost:11434 or http://localhost:11434/v1).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Single prompt to execute (ignored if --interactive is set).",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start an interactive terminal chat loop with the Ollama agent.",
    )
    return parser.parse_args()


async def run_agent(
    model: str,
    base_url: str,
    prompt: str | None = None,
    interactive: bool = False,
) -> None:
    ok, status_msg = check_ollama_status(model=model, base_url=base_url)
    if not ok:
        raise SystemExit(f"[Ollama] {status_msg}")
    print(f"[Ollama] {status_msg}")

    try:
        from google.antigravity import Agent, LocalOpenAIAgentConfig
    except ImportError as exc:
        raise SystemExit(
            "Le package 'google-antigravity' est requis pour agent_ollama.py. "
            "Installe-le avec : pip install google-antigravity"
        ) from exc

    openai_url = ollama_openai_base_url(base_url)
    config = LocalOpenAIAgentConfig(
        model=model,
        base_url=openai_url,
        tools=[
            prepare_fer2013_dataset,
            run_training_pipeline,
            analyze_scene,
            analyze_scene_with_ollama_vision,
        ],
        system_instructions=(
            "Tu es un assistant ML expert en vision par ordinateur fonctionnant 100% en local "
            "avec Ollama (Windows, Linux et macOS). Tu pilotes l'analyse multi-sujets "
            "(expressions faciales FER2013 + distance 3D Depth Pro 2), l'entraînement PyTorch "
            "(CUDA/MPS/CPU) et l'analyse Ollama Vision."
        ),
    ).lightweight()

    async with Agent(config=config) as agent:
        if interactive:
            print("Mode interactif Ollama prêt. Tape 'quit' ou 'exit' pour quitter.")
            while True:
                try:
                    user_msg = input("\nVous > ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not user_msg:
                    continue
                if user_msg.lower() in {"quit", "exit", "q"}:
                    break
                response = await agent.chat(user_msg)
                print("Agent > ", end="", flush=True)
                async for chunk in response:
                    print(chunk, end="", flush=True)
                print()
            return

        default_prompt = (
            "Analyse l'image artifacts/test_multi_subject.jpg avec analyze_scene "
            "puis résume les émotions détectées et les distances au premier plan / arrière-plan."
        )
        response = await agent.chat(prompt or default_prompt)
        async for chunk in response:
            print(chunk, end="", flush=True)
        print()


def main() -> None:
    args = parse_args()
    asyncio.run(
        run_agent(
            model=args.model,
            base_url=args.base_url,
            prompt=args.prompt,
            interactive=args.interactive,
        )
    )


if __name__ == "__main__":
    main()
