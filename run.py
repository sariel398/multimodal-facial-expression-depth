"""Cross-platform launcher for FER + Depth Pro 2 + Ollama (Windows, Linux, macOS)."""

from __future__ import annotations

import argparse
import importlib.util
import platform
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cross-platform FER + Depth Pro 2 + Ollama launcher."
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "local", "ollama-agent", "ollama-vision", "pc-server", "pc-client"],
        default="auto",
        help="Execution mode (default: auto-detected from OS).",
    )
    parser.add_argument("--image", type=str, default=None, help="Optional image path.")
    parser.add_argument("--camera-id", type=int, default=0)
    parser.add_argument("--fast", action="store_true", help="Use fast lightweight checkpoint.")
    parser.add_argument("--depth-width", type=int, default=384, help="Depth Pro 2 max width in webcam mode.")
    parser.add_argument("--tta", action="store_true", help="Enable flip TTA in webcam mode.")
    parser.add_argument("--ollama-model", type=str, default=None, help="Optional Ollama model name.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    system = platform.system()
    py = sys.executable

    if args.mode == "pc-server":
        subprocess.run([py, "pc_server.py"], check=True)
        return

    if args.mode == "pc-client":
        cmd = [py, "mac_client.py"]
        cmd.extend(["--image", args.image] if args.image else ["--webcam", "--camera-id", str(args.camera_id)])
        subprocess.run(cmd, check=True)
        return

    if args.mode == "ollama-agent":
        cmd = [py, "agent_ollama.py", "--interactive"]
        if args.ollama_model:
            cmd.extend(["--model", args.ollama_model])
        subprocess.run(cmd, check=True)
        return

    if args.mode == "ollama-vision":
        cmd = [py, "version_ollama/ollama_fer.py", "--pure-ollama"]
        if args.ollama_model:
            cmd.extend(["--vision-model", args.ollama_model])
        cmd.extend(["--image", args.image] if args.image else ["--webcam", "--camera-id", str(args.camera_id)])
        subprocess.run(cmd, check=True)
        return

    # Local mode (auto or explicit): MLX on Apple Silicon macOS (when installed), PyTorch (.pt) everywhere else
    is_mac_arm = system == "Darwin" and platform.machine() == "arm64"
    has_mlx = is_mac_arm and importlib.util.find_spec("mlx") is not None
    if has_mlx:
        ckpt = (
            "artifacts/fer_depth_logreg_fast_mlx.safetensors"
            if args.fast and Path("artifacts/fer_depth_logreg_fast_mlx.safetensors").exists()
            else "artifacts/fer_depth_logreg_mlx.safetensors"
        )
    else:
        ckpt = (
            "artifacts/fer_depth_logreg_fast.pt"
            if args.fast and Path("artifacts/fer_depth_logreg_fast.pt").exists()
            else "artifacts/fer_depth_logreg.pt"
        )
        if not Path(ckpt).exists():
            raise FileNotFoundError(
                f"Checkpoint PyTorch introuvable ({ckpt}). Lance d'abord : python train.py --backend pytorch"
            )

    cmd = [py, "predict_mac.py", "--checkpoint", ckpt, "--depth-width", str(args.depth_width)]
    if args.fast:
        cmd.append("--fast")
    if args.tta:
        cmd.append("--tta")
    if args.ollama_model:
        cmd.extend(["--ollama-model", args.ollama_model])
    if args.image:
        cmd.extend(["--image", args.image])
    else:
        cmd.extend(["--webcam", "--camera-id", str(args.camera_id)])
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
