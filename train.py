#!/usr/bin/env python3
"""
CLI entry-point for training ML-IDS models.

Usage examples
--------------
  # Train all models in binary mode
  python train.py --data-path data/ --models all --binary

  # Quick test with subsampling
  python train.py --models rf xgboost --sample-size 10000

  # Multi-class classification
  python train.py --models rf lightgbm --multiclass
"""

import argparse
import logging
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path so `src` package is importable
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _setup_logging(log_dir: Path) -> None:
    """Configure root logger with console + file handlers."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "training.log"

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(fmt)

    # File handler
    fh = logging.FileHandler(log_file, mode="a")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.addHandler(console)
    root.addHandler(fh)


def _build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(
        description="Train ML-IDS intrusion detection models.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Path to directory containing CSV data files.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["rf", "xgboost", "lightgbm", "autoencoder", "all"],
        default=["all"],
        help="Models to train (default: all).",
    )

    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--binary",
        action="store_true",
        default=True,
        help="Binary classification: Normal vs Attack (default).",
    )
    mode_group.add_argument(
        "--multiclass",
        action="store_true",
        help="Multi-class classification by attack category.",
    )

    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Subsample dataset for quick experiments.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for trained models (default: models/).",
    )

    return parser


def main() -> None:
    """Main entry point."""
    parser = _build_parser()
    args = parser.parse_args()

    # Resolve paths
    from src.config import LOGS_DIR, MODELS_DIR

    _setup_logging(LOGS_DIR)
    logger = logging.getLogger("ml_ids.train")

    logger.info("=" * 60)
    logger.info("  ML-IDS Training — %s", time.strftime("%Y-%m-%d %H:%M:%S"))
    logger.info("=" * 60)

    # Expand 'all' to full model list
    model_list = args.models
    if "all" in model_list:
        model_list = ["rf", "xgboost", "lightgbm", "autoencoder"]

    binary = not args.multiclass

    # Override models output dir if requested
    if args.output_dir is not None:
        import src.config as cfg

        cfg.MODELS_DIR = Path(args.output_dir)
        cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Models   : %s", model_list)
    logger.info("Mode     : %s", "binary" if binary else "multiclass")
    logger.info("Sample   : %s", args.sample_size or "full")
    logger.info("Data path: %s", args.data_path or "default")

    try:
        from src.pipeline import train_pipeline

        results = train_pipeline(
            data_dir=args.data_path,
            models=model_list,
            binary=binary,
            sample_size=args.sample_size,
        )

        # ── Summary ──────────────────────────────────────────────────
        comparison = results.get("comparison")
        if comparison is not None and not comparison.empty:
            print("\n")
            print("╔" + "═" * 58 + "╗")
            print("║" + "  TRAINING SUMMARY".center(58) + "║")
            print("╠" + "═" * 58 + "╣")
            print("║" + f"  Best model : {results['best_model']}".ljust(58) + "║")
            best_f1 = results["results"][results["best_model"]].get("f1", 0)
            print("║" + f"  Best F1    : {best_f1:.4f}".ljust(58) + "║")
            print("╠" + "═" * 58 + "╣")

            for idx, row in comparison.iterrows():
                line = (
                    f"  {idx:<16s}  "
                    f"Acc={row['Accuracy']:.4f}  "
                    f"P={row['Precision']:.4f}  "
                    f"R={row['Recall']:.4f}  "
                    f"F1={row['F1 (macro)']:.4f}"
                )
                print("║" + line.ljust(58) + "║")

            print("╚" + "═" * 58 + "╝")
            print()

        logger.info("Training completed successfully.")

    except KeyboardInterrupt:
        logger.warning("Training interrupted by user.")
        sys.exit(130)
    except FileNotFoundError as e:
        logger.error("Data not found: %s", e)
        print(f"\nError: {e}", file=sys.stderr)
        print("  → Make sure CSV files are in the data directory.", file=sys.stderr)
        sys.exit(1)
    except Exception:
        logger.exception("Training pipeline failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
