"""Native Apple MLX Multinomial Logistic Regression for FER2013 + Depth Pro 2."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler


class MLXLogisticRegression(nn.Module):
    """Exact multinomial logistic regression in Apple MLX (single Linear layer)."""

    def __init__(self, in_features: int, num_classes: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, num_classes)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear(x)


@dataclass
class MLXTrainResult:
    train_loss: float
    train_accuracy: float
    test_accuracy: float
    report: str
    weights_path: Path
    meta_path: Path


def train_mlx_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str],
    weights_path: str | Path = "artifacts/fer_depth_logreg_mlx.safetensors",
    epochs: int = 150,
    batch_size: int = 1024,
    lr: float = 5e-3,
    weight_decay: float = 5e-2,
    backbone_name: str = "clip_vit_l14",
    image_size: int = 224,
) -> MLXTrainResult:
    """Standardize fused features and train Logistic Regression natively in MLX with cosine decay."""
    X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    model = MLXLogisticRegression(
        in_features=X_train_scaled.shape[1],
        num_classes=len(class_names),
    )
    mx.eval(model.parameters())

    n_samples = X_train_scaled.shape[0]
    steps_per_epoch = max(1, (n_samples + batch_size - 1) // batch_size)
    schedule = optim.cosine_decay(lr, max(1, epochs * steps_per_epoch))
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=weight_decay)

    def loss_fn(model: MLXLogisticRegression, x: mx.array, y: mx.array) -> mx.array:
        logits = model(x)
        return mx.mean(nn.losses.cross_entropy(logits, y))

    loss_and_grad_fn = nn.value_and_grad(model, loss_fn)

    rng = np.random.default_rng(42)
    last_loss = 0.0

    for _ in range(epochs):
        perm = rng.permutation(n_samples)
        epoch_loss = 0.0
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            xb = mx.array(X_train_scaled[idx])
            yb = mx.array(y_train[idx].astype(np.int32))
            loss, grads = loss_and_grad_fn(model, xb, yb)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state, loss)
            epoch_loss += float(loss.item()) * len(idx)
        last_loss = epoch_loss / n_samples

    train_logits = model(mx.array(X_train_scaled))
    test_logits = model(mx.array(X_test_scaled))
    mx.eval(train_logits, test_logits)

    train_preds = np.array(mx.argmax(train_logits, axis=1))
    test_preds = np.array(mx.argmax(test_logits, axis=1))

    train_acc = float(accuracy_score(y_train, train_preds))
    test_acc = float(accuracy_score(y_test, test_preds))
    report = classification_report(
        y_test,
        test_preds,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0,
    )

    w_path = Path(weights_path)
    w_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_weights(str(w_path))

    meta_path = w_path.with_suffix(".json")
    meta_path.write_text(
        json.dumps(
            {
                "format": "mlx_safetensors",
                "in_features": int(X_train_scaled.shape[1]),
                "num_classes": len(class_names),
                "class_names": class_names,
                "backbone_name": backbone_name,
                "image_size": image_size,
                "weight_decay": weight_decay,
                "scaler_mean": scaler.mean_.tolist(),
                "scaler_scale": scaler.scale_.tolist(),
            },
            indent=2,
        )
    )

    return MLXTrainResult(
        train_loss=last_loss,
        train_accuracy=train_acc,
        test_accuracy=test_acc,
        report=report,
        weights_path=w_path,
        meta_path=meta_path,
    )


def load_mlx_logreg(
    weights_path: str | Path = "artifacts/fer_depth_logreg_mlx.safetensors",
) -> tuple[MLXLogisticRegression, StandardScaler, list[str], dict]:
    """Load MLX Logistic Regression weights (.safetensors), StandardScaler, classes, and metadata."""
    w_path = Path(weights_path)
    meta = json.loads(w_path.with_suffix(".json").read_text())

    model = MLXLogisticRegression(
        in_features=meta["in_features"],
        num_classes=meta["num_classes"],
    )
    model.load_weights(str(w_path))
    mx.eval(model.parameters())

    scaler = StandardScaler()
    scaler.mean_ = np.array(meta["scaler_mean"], dtype=np.float64)
    scaler.scale_ = np.array(meta["scaler_scale"], dtype=np.float64)
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = len(scaler.mean_)

    info = {
        "backbone_name": meta.get("backbone_name", "resnet50" if meta["in_features"] > 1000 else "resnet18"),
        "image_size": meta.get("image_size", 128),
        "weight_decay": meta.get("weight_decay", 5e-2),
    }
    return model, scaler, meta["class_names"], info
