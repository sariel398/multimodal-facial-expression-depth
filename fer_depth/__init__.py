"""FER2013 + Apple Depth Pro 2 + Logistic Regression (MLX & PyTorch) + Ollama package."""

try:
    from fer_depth.dataset import FER2013_CLASSES, get_fer2013_dataloaders, get_fer2013_path
    from fer_depth.model import PyTorchLogisticRegression, evaluate_model, train_logistic_regression
except ImportError:
    FER2013_CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
    get_fer2013_dataloaders = None
    get_fer2013_path = None
    PyTorchLogisticRegression = None
    evaluate_model = None
    train_logistic_regression = None

try:
    from fer_depth.mlx_model import MLXLogisticRegression, train_mlx_logistic_regression
except ImportError:
    MLXLogisticRegression = None
    train_mlx_logistic_regression = None

__all__ = [
    "FER2013_CLASSES",
    "get_fer2013_path",
    "get_fer2013_dataloaders",
    "MLXLogisticRegression",
    "train_mlx_logistic_regression",
    "PyTorchLogisticRegression",
    "train_logistic_regression",
    "evaluate_model",
]
