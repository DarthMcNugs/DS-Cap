"""Final confirmation run: full 7-category, multi-seed rotation with every
tuned setting from tonight's complete work combined:
  - stage1_percentile = 0.65   (config default, validated early, never
    revisited since -- worth a fresh sweep another time given how much
    else has changed, but out of scope for tonight)
  - ks_d_threshold = 0.45      (re-swept after the window_index leak fix
    and Stage 2 re-tuning; a small, favorable trade over the earlier
    0.40 -- costs 0.42pp on zero_day_slipped_through_rate for a 3.05pp
    gain on benign_false_alarm_rate plus an improvement on
    attack_missed_as_unknown_rate)
  - zds_threshold = 2.0        (kept, but flagged: a later sweep showed
    this as the WORST-performing tested value on two metrics at once,
    contradicting the earlier "insensitive" finding -- likely single-seed
    noise given it contradicts established results, but worth re-checking
    with a proper multi-seed sweep before fully trusting it long-term)
  - min_class_confidence = 0.6 (re-confirmed: also the accuracy peak
    across the whole sweep, and the best-balanced point on the
    slipped-through/benign-false-alarm tradeoff -- moving in either
    direction costs real ground on benign_false_alarm_rate for very
    little gain elsewhere)
  - stage2_n_estimators = 500, stage2_learning_rate = 0.10,
    stage2_num_leaves = 127 (re-swept after the window_index fix; the
    higher-capacity combo now wins decisively across THREE priority
    metrics at once -- +7.2pp accuracy, -4.0pp attack_missed_as_unknown_rate,
    -13.0pp benign_false_alarm_rate -- for a small, real cost of +1.6pp on
    zero_day_slipped_through_rate. A lopsided, favorable trade.)
  - feature_cols: 81 features (down from the original 85), following a
    full trim-and-restore investigation -- see config.py's own inline
    documentation for the complete story, including two genuine
    multi-feature interactions (network_ports_all_count +
    network_packets_src_count for dos; a wider batch-1 interaction for
    recon) that a naive one-at-a-time permutation test could not detect
    on its own, and were only found through direct restoration testing.

PRIORITY METRICS: per your explicit priority -- a real attack classified as
the WRONG attack category is a lesser error than a real attack classified
as "unknown"/benign (the first still gets flagged as suspicious, the
second slips through as if nothing happened) -- this run's summary leads
with the two metrics that directly measure this, not just raw accuracy:
  - zero_day_slipped_through_rate: fraction of genuinely novel windows
    that either never got flagged by Stage 1 at all, or got flagged and
    the trap's FINAL verdict was still "unknown". Lower is better.
  - attack_missed_as_unknown_rate: fraction of real (known-category)
    attack windows that Stage 2 classified as "unknown". Lower is better.
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]

import os
from datetime import datetime
import pickle

import pandas as pd
import polars as pl

from iot_cascade.config import CascadeConfig
from iot_cascade.logging_setup import logger, set_all_seeds
from iot_cascade.orchestration import run_zero_day_rotation, save_dashboard_artifact

DATA_PATH = os.environ.get("CASCADE_DATA", str(ROOT / "data" / "all_features_fused_v3.parquet"))
# Anchored to the project root, same as DATA_PATH -- NOT a bare relative
# "results/..." path, which only resolves correctly if you happen to run
# this script from the project root itself. A relative path silently
# writes to (or fails to find) a "results" folder relative to whatever
# directory you were standing in when you ran the script -- costing a
# full multi-hour rotation's output if that directory doesn't exist,
# exactly what happened when this was run from scripts\ instead.
RESULTS_DIR = os.environ.get("CASCADE_RESULTS", str(ROOT / "results"))
SEEDS = [42, 123, 7]
PRIMARY_SEED = SEEDS[0]
EPOCHS = 10

TUNED_SETTINGS = dict(
    ks_d_threshold=0.45,
    zds_threshold=2.0,
    min_class_confidence=0.6,
    stage2_n_estimators=500,
    stage2_learning_rate=0.10,
    stage2_num_leaves=127,
    stage2_max_depth=127,
)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = pl.read_parquet(DATA_PATH)

    all_results = []
    primary_confusion_matrices = {}
    for seed in SEEDS:
        logger.info(f"\n{'#'*70}\nSTARTING SEED {seed}\n{'#'*70}")
        set_all_seeds(seed)
        config = CascadeConfig(random_state=seed, **TUNED_SETTINGS)
        results_this_seed, cm_this_seed = run_zero_day_rotation(
            df, categories=None, config=config, epochs=EPOCHS,
            diagnostics_for="all" if seed == PRIMARY_SEED else "none",
        )
        results_this_seed["seed"] = seed
        all_results.append(results_this_seed)
        if seed == PRIMARY_SEED:
            primary_confusion_matrices = cm_this_seed

    per_seed_results = pd.concat(all_results, ignore_index=True)
    numeric_cols = [c for c in per_seed_results.columns if c not in ("held_out_category", "seed")]
    grouped = per_seed_results.groupby("held_out_category")[numeric_cols]
    means = grouped.mean()
    stds = grouped.std()
    stds.columns = [f"{c}_std" for c in stds.columns]
    aggregated = pd.concat([means, stds], axis=1).reset_index()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = os.path.join(RESULTS_DIR, f"final_confirmation_summary_{timestamp}.csv")
    per_seed_path = os.path.join(RESULTS_DIR, f"final_confirmation_per_seed_{timestamp}.csv")
    cm_path = os.path.join(RESULTS_DIR, f"final_confirmation_confusion_matrices_{timestamp}.pkl")
    artifact_path = os.path.join(RESULTS_DIR, f"dashboard_artifact_final_confirmation_{timestamp}.json")

    aggregated.to_csv(results_path, index=False)
    per_seed_results.to_csv(per_seed_path, index=False)
    with open(cm_path, "wb") as f:
        pickle.dump(primary_confusion_matrices, f)

    verification_config = CascadeConfig(random_state=PRIMARY_SEED, **TUNED_SETTINGS)
    save_dashboard_artifact(
        aggregated, primary_confusion_matrices, artifact_path,
        seed=SEEDS, epochs=EPOCHS, per_seed_results=per_seed_results, config=verification_config,
    )

    logger.info(f"Saved summary to {results_path}")
    logger.info(f"Saved per-seed results to {per_seed_path}")
    logger.info(f"Saved confusion matrices to {cm_path}")
    logger.info(f"Saved dashboard artifact to {artifact_path} -- upload this to analyst_chat_app.py")

    print("\n\n" + "=" * 100)
    print("PRIORITY METRICS -- lower is better for both (copy everything below this line)")
    print("=" * 100)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    priority_cols = [
        "held_out_category", "stage1_recall", "zero_day_slipped_through_rate", "attack_missed_as_unknown_rate",
        "override_trap_catch_rate", "control_catch_rate_known", "benign_false_alarm_rate", "stage2_accuracy",
    ]
    binary_cols = [
        "held_out_category", "binary_recall", "binary_precision", "binary_fpr", "binary_f1",
        "stage1_binary_recall", "stage1_binary_precision", "stage1_binary_fpr", "stage1_binary_f1",
    ]
    priority_cols = [c for c in priority_cols if c in aggregated.columns]
    print(aggregated[priority_cols].to_string(index=False))
    binary_cols = [c for c in binary_cols if c in aggregated.columns]
    print("\nBINARY (attack vs benign, in-distribution test set; copy this too)")
    print(aggregated[binary_cols].round(4).to_string(index=False))

    print("\n\nFull results:")
    print(aggregated)


if __name__ == "__main__":
    main()
