# Model Card — Multimodal Facial Expression + Monocular Depth Classifier

## Model Details
- **Architecture:** Multinomial Logistic Regression head trained on `788`-dimensional fused embeddings (`768`-D normalized vision features from CLIP ViT-L/14 + SigLIP2 B/16 concatenated with `20`-D facial relief depth statistics derived from Apple Depth Pro 2).
- **Backends:** PyTorch (`fer_depth/model.py`, CPU/CUDA/MPS) and Apple Silicon MLX (`fer_depth/mlx_model.py`, `.safetensors`).
- **Classes (`7`):** `angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, `neutral`.

## Training Data & Preprocessing
- **Dataset:** FER2013 (`train` / `test` split).
- **Leakage Prevention:** `StandardScaler` is strictly fit on `X_train` only (`scaler.fit_transform(X_train)`) and applied via `.transform(X_test)` during evaluation.

## Recorded Experimental Metrics (Historical Archive Metadata)
- **Recorded MLX Fast Head (788-D):** `71.14 %` train accuracy, `66.16 %` test accuracy (recorded in project artifacts prior to this public consolidation; not independently re-trained on full FER2013 during CI packaging).

## Limitations, Bias & Ethical Use
- **No Emotion Mind-Reading:** Visible facial expressions do not reliably determine a person's internal emotional state, intentions, or thoughts.
- **Demographic & Lighting Sensitivity:** Performance degrades under occlusion, extreme head pose, low illumination, and across underrepresented demographics in FER2013.
- **Prohibited Uses:** Not intended for employee monitoring, automated candidate screening, policing, or high-stakes individual profiling.
- **Checkpoints:** Uses `torch.load(..., weights_only=True)` or `.safetensors` for safe deserialization.
