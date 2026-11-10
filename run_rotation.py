"""CLI entrypoint for the IoT cascade zero-day rotation pipeline.

Usage:
    python -m iot_cascade.run_rotation --data path/to/fused.csv --epochs 10
    python -m iot_cascade.run_rotation --data path/to/fused.parquet --seeds 42 123 7 --epochs 10
    python -m iot_cascade.run_rotation --data path/to/fused.csv --categories web malware --epochs 5

Single-seed runs use run_zero_day_rotation() and save both a summary CSV
and a pickled confusion-matrix dict. Multi-seed runs (--seeds with more
than one value) use run_multi_seed_rotation() and save the combined CSV
only (per-seed confusion matrices are not retained, to keep output size
manageable across many seeds -- rerun a single seed with --seeds <that
seed> if you need its confusion matrices specifically).
"""

import argparse
import pickle
from datetime import datetime
from pathlib import Path

import polars as pl

from .config import CascadeConfig
from .logging_setup import log_memory, logger, set_all_seeds
from .orchestration import (
    run_multi_seed_rotation,
    run_multi_seed_rotation_for_dashboard,
    run_zero_day_rotation,
    save_dashboard_artifact,
)


def _load_data(path: str) -> pl.DataFrame:
    """Loads the fused dataset from CSV or Parquet, based on file extension.

    Args:
        path: Path to the fused dataset file.

    Returns:
        The loaded Polars DataFrame.

    Raises:
        ValueError: If the file extension isn't .csv or .parquet.
    """
    p = Path(path)
    if p.suffix == ".parquet":
        df = pl.read_parquet(p)
    elif p.suffix == ".csv":
        df = pl.read_csv(p, infer_schema_length=100_000)
    else:
        raise ValueError(f"Unsupported file extension '{p.suffix}' -- expected .csv or .parquet")
    logger.info(f"Loaded fused dataset: {df.height:,} rows, {df.width} columns")
    return df


def main() -> None:
    """Parses CLI args, loads data, runs the requested rotation, saves results."""
    parser = argparse.ArgumentParser(
        description="Run the IoT cascade zero-day rotation (single-seed or multi-seed)."
    )
    parser.add_argument(
        "--data", type=str, required=True,
        help="Path to the fused dataset (.csv or .parquet).",
    )
    parser.add_argument(
        "--categories", type=str, nargs="+", default=None,
        help="label2 categories to rotate through (default: all non-benign, non-unknown categories).",
    )
    parser.add_argument(
        "--epochs", type=int, default=10,
        help="Training epochs per fold for the Stage 1 PyTorch models (default: 10).",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[42],
        help="Random seed(s) to run. A single value runs once; multiple values "
             "run the full rotation once per seed via run_multi_seed_rotation (default: 42).",
    )
    parser.add_argument(
        "--results-dir", type=str, default="results",
        help="Directory to write output CSVs/pickles to (default: ./results).",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(exist_ok=True)

    df = _load_data(args.data)
    log_memory("after data load")

    if len(args.seeds) == 1:
        seed = args.seeds[0]
        logger.info(f"Running single-seed rotation (seed={seed}, epochs={args.epochs})")
        set_all_seeds(seed)
        config = CascadeConfig(random_state=seed)

        results, confusion_matrices = run_zero_day_rotation(
            df, categories=args.categories, config=config, epochs=args.epochs
        )

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_path = results_dir / f"rotation_summary_{timestamp}.csv"
        cm_path = results_dir / f"confusion_matrices_{timestamp}.pkl"

        results.to_csv(results_path, index=False)
        with open(cm_path, "wb") as f:
            pickle.dump(confusion_matrices, f)

        artifact_path = results_dir / f"dashboard_artifact_{timestamp}.json"
        save_dashboard_artifact(
            results, confusion_matrices, str(artifact_path), seed=seed, epochs=args.epochs, config=config,
        )

        logger.info(f"Saved summary to {results_path}")
        logger.info(f"Saved confusion matrices to {cm_path}")
        logger.info(f"Saved dashboard artifact to {artifact_path} -- upload this to analyst_chat_app.py")
        print(results)

    else:
        logger.info(f"Running multi-seed rotation (seeds={args.seeds}, epochs={args.epochs})")
        results, confusion_matrices, seeds_used, per_seed_results = run_multi_seed_rotation_for_dashboard(
            df, seeds=args.seeds, categories=args.categories, epochs=args.epochs,
        )

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_path = results_dir / f"multi_seed_summary_{timestamp}.csv"
        per_seed_path = results_dir / f"multi_seed_per_seed_{timestamp}.csv"
        cm_path = results_dir / f"multi_seed_confusion_matrices_{timestamp}.pkl"
        artifact_path = results_dir / f"dashboard_artifact_{timestamp}.json"

        results.to_csv(results_path, index=False)
        per_seed_results.to_csv(per_seed_path, index=False)
        with open(cm_path, "wb") as f:
            pickle.dump(confusion_matrices, f)
        save_dashboard_artifact(
            results, confusion_matrices, str(artifact_path),
            seed=seeds_used, epochs=args.epochs, per_seed_results=per_seed_results,
            # Same config for every seed except random_state -- the primary
            # seed's config is representative of the whole run's settings.
            config=CascadeConfig(random_state=seeds_used[0]),
        )

        logger.info(f"Saved aggregated (mean/std across {len(seeds_used)} seeds) summary to {results_path}")
        logger.info(f"Saved raw per-seed results to {per_seed_path}")
        logger.info(f"Saved confusion matrices (seed={seeds_used[0]}, the primary seed) to {cm_path}")
        logger.info(f"Saved dashboard artifact to {artifact_path} -- upload this to analyst_chat_app.py")
        print(results)


if __name__ == "__main__":
    main()
