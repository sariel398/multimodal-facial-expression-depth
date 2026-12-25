"""CLI entrypoint to train Logistic Regression (MLX or PyTorch) on FER2013 + Depth Pro 2."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from fer_depth.dataset import get_fer2013_dataloaders
from fer_depth.features import FusedFeatureExtractor, extract_dataset_features, get_best_device
from fer_depth.model import export_pytorch_to_mlx, train_logistic_regression


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Logistic Regression on PyTorch-preprocessed FER2013 fused with Depth Pro 2."
    )
    parser.add_argument("--backend", choices=["mlx", "pytorch"], default="mlx")
    parser.add_argument(
        "--backbone",
        choices=[
            "clip_vit_l14",
            "clip_vit_b16",
            "eva02_clip_l14",
            "siglip2_b16",
            "siglip2_so400m",
            "resnet50",
            "resnet18",
        ],
        default="clip_vit_l14",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=6 if torch.cuda.is_available() else 0)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--depth-preset", type=str, default="depthpro2-s")
    parser.add_argument("--max-train", type=int, default=None, help="Cap train samples (for fast runs)")
    parser.add_argument("--max-test", type=int, default=None, help="Cap test samples (for fast runs)")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--no-tune", action="store_true", help="Skip L2 weight_decay validation sweep")
    parser.add_argument("--no-depth", action="store_true", help="Disable Depth Pro 2 fusion (baseline)")
    parser.add_argument("--cache-dir", type=str, default="artifacts/cache")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument(
        "--export-mlx",
        type=str,
        default=None,
        help="Optional .safetensors path to also export PyTorch weights for Apple MLX.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_best_device()
    train_loader, test_loader, class_names = get_fer2013_dataloaders(
        batch_size=args.batch_size,
        image_size=args.image_size,
        backbone_name=args.backbone,
        num_workers=args.num_workers,
        max_train_samples=args.max_train,
        max_test_samples=args.max_test,
    )

    extractor = FusedFeatureExtractor(
        depth_preset=args.depth_preset,
        backbone_name=args.backbone,
        device=device,
        use_depth=not args.no_depth,
    )

    suffix = f"{args.backbone}_{'nodepth' if args.no_depth else args.depth_preset}_{args.image_size}"
    train_tag = f"n{args.max_train}" if args.max_train else "full"
    test_tag = f"n{args.max_test}" if args.max_test else "full"
    cache_dir = Path(args.cache_dir)

    X_train, y_train = extract_dataset_features(
        train_loader,
        extractor,
        desc="Train features (2x flip)",
        cache_path=cache_dir / f"train_{suffix}_aug2x_{train_tag}.npz",
        augment_flip=True,
    )
    X_test, y_test = extract_dataset_features(
        test_loader,
        extractor,
        desc="Test features (TTA flip)",
        cache_path=cache_dir / f"test_{suffix}_tta_{test_tag}.npz",
        tta_flip=True,
    )

    if args.backend == "mlx":
        from fer_depth.mlx_model import train_mlx_logistic_regression

        ckpt = args.checkpoint or "artifacts/fer_depth_logreg_mlx.safetensors"
        res = train_mlx_logistic_regression(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            class_names=class_names,
            weights_path=ckpt,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            backbone_name=args.backbone,
            image_size=args.image_size,
        )
        saved_msg = f"{res.weights_path} (+ {res.meta_path})"
        best_wd_msg = f"{args.weight_decay}"
    else:
        ckpt = args.checkpoint or "artifacts/fer_depth_logreg.pt"
        res = train_logistic_regression(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            class_names=class_names,
            checkpoint_path=ckpt,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            tune_reg=not args.no_tune,
            backbone_name=args.backbone,
            image_size=args.image_size,
            device=device,
        )
        saved_msg = str(res.checkpoint_path)
        if args.export_mlx:
            st_path, json_path = export_pytorch_to_mlx(res.checkpoint_path, args.export_mlx)
            saved_msg = f"{saved_msg} + {st_path} (+ {json_path})"
        best_wd_msg = f"{res.best_weight_decay:.4g}"

    print(f"\nBackend:        {args.backend.upper()} ({args.backbone} + {args.depth_preset})")
    print(f"Weight decay:   {best_wd_msg}")
    print(f"Train loss:     {res.train_loss:.4f}")
    print(f"Train accuracy: {res.train_accuracy:.4f}")
    print(f"Test accuracy:  {res.test_accuracy:.4f}")
    print(f"Saved to:       {saved_msg}\n")
    print(res.report)


if __name__ == "__main__":
    main()
