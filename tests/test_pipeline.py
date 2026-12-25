"""CPU-safe unit tests for multimodal FER + Depth pipeline invariants."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from fer_depth.model import PyTorchLogisticRegression, load_trained_logreg


def test_788_feature_fusion_and_scaler_isolation() -> None:
    rng = np.random.default_rng(42)
    X_train = rng.normal(loc=0.0, scale=1.0, size=(40, 788)).astype(np.float32)
    # Shifted test distribution to verify scaler uses train stats only
    X_test = rng.normal(loc=5.0, scale=2.0, size=(10, 788)).astype(np.float32)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    assert X_train_s.shape == (40, 788)
    assert X_test_s.shape == (10, 788)
    assert abs(float(X_train_s.mean())) < 0.05
    # Test set transformed with train stats must retain its +5 shift
    assert float(X_test_s.mean()) > 4.0


def test_pytorch_logreg_forward_shape_and_missing_checkpoint(tmp_path) -> None:
    model = PyTorchLogisticRegression(in_features=788, num_classes=7)
    x = torch.randn(4, 788)
    logits = model(x)
    assert logits.shape == (4, 7)

    with pytest.raises((FileNotFoundError, OSError, RuntimeError)):
        load_trained_logreg(tmp_path / "missing_checkpoint.pt")
