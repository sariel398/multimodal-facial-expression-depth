# Multimodal Facial Expression & Monocular Depth Estimation

<p align="center">
  <img src="assets/pipeline_overview.png" alt="Multimodal FER + Depth Pipeline Overview" width="100%" />
</p>

<p align="center">
  <a href="README.fr.md">Version française</a> ·
  <a href="MODEL_CARD.md">Model Card</a> ·
  <a href="THIRD_PARTY_NOTICES.md">Third-Party Notices</a>
</p>

Multimodal computer vision pipeline combining **CLIP ViT-L/14** & **SigLIP2 B/16** visual embeddings (`768`-D) with **20-D monocular facial relief depth features** (`788`-D total), supporting multi-subject detection (OpenCV YuNet), PyTorch (CPU/CUDA/MPS) and **Apple Silicon MLX** inference, plus client-server streaming (`pc_server.py` / `mac_client.py`).

## Key Engineering Highlights
- **Leakage-Free Preprocessing:** `StandardScaler` is fit exclusively on `X_train` in both `fer_depth/model.py` and `fer_depth/mlx_model.py`.
- **Safe Checkpoint Loading:** `torch.load(..., weights_only=True)` and `.safetensors` metadata loading.
- **CPU-Testable Architecture:** Unit tests validate `788`-D fusion math, scaler isolation, and graceful handling of missing checkpoints without requiring GPU/webcam hardware.

## Quick Start (CPU / Tests)
```bash
pip install -e ".[dev]"
pytest -q
```

## Recorded Experimental Metadata (FER2013)
- **Feature Dimension:** `788` (`768`-D vision + `20`-D depth relief) across `7` expression classes.
- **Recorded MLX Fast Head:** `71.14 %` train accuracy / `66.16 %` test accuracy (archived experiment metadata; see [MODEL_CARD.md](MODEL_CARD.md) for limitations and ethical boundaries).

## Author
- **Ronan Tayou** — AI & Data Science Student at ECE Paris (Seeking an internship from April 5, 2027) · [@sariel398](https://github.com/sariel398)
