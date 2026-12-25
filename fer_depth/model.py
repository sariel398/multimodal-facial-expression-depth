"""Multinomial Logistic Regression classifier with GPU-resident training and L2 tuning."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from safetensors.numpy import save_file as save_safetensors_numpy
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler


class PyTorchLogisticRegression(nn.Module):
    """Exact multinomial logistic regression (single linear layer + CrossEntropyLoss)."""

    def __init__(self, in_features: int, num_classes: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


@dataclass
class TrainResult:
    train_loss: float
    train_accuracy: float
    test_accuracy: float
    best_weight_decay: float
    report: str
    checkpoint_path: Path


def _fit_single_logreg(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    num_classes: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    label_smoothing: float,
    torch_device: torch.device,
) -> tuple[PyTorchLogisticRegression, float]:
    X_tr_gpu = torch.from_numpy(X_tr).to(torch_device)
    y_tr_gpu = torch.from_numpy(y_tr.astype(np.int64)).to(torch_device)
    n_samples = X_tr_gpu.shape[0]

    torch.manual_seed(42)
    model = PyTorchLogisticRegression(
        in_features=X_tr_gpu.shape[1],
        num_classes=num_classes,
    ).to(torch_device)

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    last_loss = 0.0
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_samples, device=torch_device)
        epoch_loss = 0.0
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_tr_gpu[idx]
            yb = y_tr_gpu[idx]
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)
        scheduler.step()
        last_loss = epoch_loss / n_samples

    return model, last_loss


def train_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str],
    checkpoint_path: str | Path = "artifacts/fer_depth_logreg.pt",
    epochs: int = 150,
    batch_size: int = 1024,
    lr: float = 5e-3,
    weight_decay: float = 1e-2,
    tune_reg: bool = True,
    label_smoothing: float = 0.05,
    backbone_name: str = "clip_vit_l14",
    image_size: int = 224,
    device: str | torch.device = "cpu",
) -> TrainResult:
    """Standardize fused features, tune L2 regularization, and train Multinomial Logistic Regression."""
    X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    torch_device = torch.device(device)
    best_wd = weight_decay

    if tune_reg and len(X_train_scaled) >= 500:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
        tr_idx, val_idx = next(splitter.split(X_train_scaled, y_train))
        X_tr_sub, y_tr_sub = X_train_scaled[tr_idx], y_train[tr_idx]
        X_val_sub, y_val_sub = X_train_scaled[val_idx], y_train[val_idx]

        best_val_acc = -1.0
        for wd in (1e-3, 5e-3, 1e-2, 5e-2, 1e-1, 2e-1, 5e-1, 1.0):
            cand, _ = _fit_single_logreg(
                X_tr_sub,
                y_tr_sub,
                num_classes=len(class_names),
                epochs=max(40, epochs // 2),
                batch_size=batch_size,
                lr=lr,
                weight_decay=wd,
                label_smoothing=label_smoothing,
                torch_device=torch_device,
            )
            cand.eval()
            with torch.no_grad():
                val_preds = cand(torch.from_numpy(X_val_sub).to(torch_device)).argmax(dim=1).cpu().numpy()
            val_acc = float(accuracy_score(y_val_sub, val_preds))
            print(f"[tune] weight_decay={wd:.4g} -> val_acc={val_acc:.4f}")
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_wd = wd
        print(f"[tune] Selected best weight_decay={best_wd:.4g} (val_acc={best_val_acc:.4f})")

    model, last_loss = _fit_single_logreg(
        X_train_scaled,
        y_train,
        num_classes=len(class_names),
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=best_wd,
        label_smoothing=label_smoothing,
        torch_device=torch_device,
    )

    metrics = evaluate_model(
        model=model,
        scaler=scaler,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        class_names=class_names,
        device=torch_device,
    )

    ckpt_path = Path(checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_features": X_train_scaled.shape[1],
            "num_classes": len(class_names),
            "class_names": class_names,
            "scaler_mean": scaler.mean_,
            "scaler_scale": scaler.scale_,
            "backbone_name": backbone_name,
            "image_size": image_size,
            "weight_decay": best_wd,
            "train_accuracy": metrics["train_accuracy"],
            "test_accuracy": metrics["test_accuracy"],
        },
        ckpt_path,
    )

    return TrainResult(
        train_loss=last_loss,
        train_accuracy=metrics["train_accuracy"],
        test_accuracy=metrics["test_accuracy"],
        best_weight_decay=best_wd,
        report=metrics["report"],
        checkpoint_path=ckpt_path,
    )


def evaluate_model(
    model: PyTorchLogisticRegression,
    scaler: StandardScaler,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str],
    device: str | torch.device = "cpu",
) -> Dict[str, object]:
    """Evaluate trained logistic regression model on train and test splits."""
    X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)
    torch_device = torch.device(device)
    model.eval()
    with torch.no_grad():
        train_x = torch.from_numpy(scaler.transform(X_train).astype(np.float32)).to(torch_device)
        test_x = torch.from_numpy(scaler.transform(X_test).astype(np.float32)).to(torch_device)
        train_preds = model(train_x).argmax(dim=1).cpu().numpy()
        test_preds = model(test_x).argmax(dim=1).cpu().numpy()

    train_acc = float(accuracy_score(y_train, train_preds))
    test_acc = float(accuracy_score(y_test, test_preds))
    report = classification_report(
        y_test,
        test_preds,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0,
    )
    return {
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "report": report,
    }


def load_trained_logreg(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[PyTorchLogisticRegression, StandardScaler, list[str], dict]:
    """Load a saved PyTorchLogisticRegression checkpoint, StandardScaler, classes, and metadata."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = PyTorchLogisticRegression(
        in_features=ckpt["in_features"],
        num_classes=ckpt["num_classes"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    scaler = StandardScaler()
    scaler.mean_ = ckpt["scaler_mean"]
    scaler.scale_ = ckpt["scaler_scale"]
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = len(scaler.mean_)

    meta = {
        "backbone_name": ckpt.get("backbone_name", "resnet50" if ckpt["in_features"] > 1000 else "resnet18"),
        "image_size": ckpt.get("image_size", 128),
        "weight_decay": ckpt.get("weight_decay", 1e-2),
        "train_accuracy": ckpt.get("train_accuracy"),
        "test_accuracy": ckpt.get("test_accuracy"),
    }
    return model, scaler, ckpt["class_names"], meta


def export_pytorch_to_mlx(
    pt_checkpoint_path: str | Path,
    safetensors_path: str | Path = "artifacts/fer_depth_logreg_mlx.safetensors",
) -> tuple[Path, Path]:
    """Export a PyTorch Logistic Regression checkpoint (.pt) to MLX safetensors + JSON without requiring mlx."""
    ckpt = torch.load(pt_checkpoint_path, map_location="cpu", weights_only=True)
    state = ckpt["state_dict"]
    weight = np.ascontiguousarray(state["linear.weight"].detach().cpu().numpy().astype(np.float32))
    bias = np.ascontiguousarray(state["linear.bias"].detach().cpu().numpy().astype(np.float32))

    out_st = Path(safetensors_path)
    out_st.parent.mkdir(parents=True, exist_ok=True)
    save_safetensors_numpy({"linear.weight": weight, "linear.bias": bias}, str(out_st))

    out_json = out_st.with_suffix(".json")
    out_json.write_text(
        json.dumps(
            {
                "format": "mlx_safetensors",
                "in_features": int(ckpt["in_features"]),
                "num_classes": int(ckpt["num_classes"]),
                "class_names": list(ckpt["class_names"]),
                "backbone_name": ckpt.get("backbone_name", "clip_vit_l14"),
                "image_size": int(ckpt.get("image_size", 224)),
                "weight_decay": float(ckpt.get("weight_decay", 1e-2)),
                "train_accuracy": ckpt.get("train_accuracy"),
                "test_accuracy": ckpt.get("test_accuracy"),
                "scaler_mean": np.asarray(ckpt["scaler_mean"], dtype=np.float64).tolist(),
                "scaler_scale": np.asarray(ckpt["scaler_scale"], dtype=np.float64).tolist(),
            },
            indent=2,
        )
    )
    return out_st, out_json
