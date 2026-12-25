# Reconnaissance multimodale d'expressions faciales & profondeur monoculaire

<p align="center">
  <img src="assets/pipeline_overview.png" alt="Pipeline Multimodal FER + Profondeur" width="100%" />
</p>

<p align="center">
  <a href="README.md">English version</a> ·
  <a href="MODEL_CARD.md">Model Card</a> ·
  <a href="THIRD_PARTY_NOTICES.md">Notices tierces</a>
</p>

Pipeline de Computer Vision multimodal fusionnant des embeddings visuels **CLIP ViT-L/14** & **SigLIP2 B/16** (`768`-D) avec **20 caractéristiques de relief facial monoculaire** (`788`-D au total), avec détection multisujets (OpenCV YuNet), inférence PyTorch (CPU/CUDA/MPS) et **Apple Silicon MLX**, ainsi qu'une architecture client-serveur (`pc_server.py` / `mac_client.py`).

## Auteur
- **Ronan Tayou** — Étudiant IA & Data Science à l'ECE Paris (Stage recherché à partir du 5 avril 2027) · [@sariel398](https://github.com/sariel398)
