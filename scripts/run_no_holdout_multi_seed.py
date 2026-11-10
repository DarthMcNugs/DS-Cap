"""No-holdout, multi-seed run with the FINAL config (81 features, tuned
settings from run_final_confirmation.py).

Trains on ALL 7 attack categories (nothing withheld) and evaluates on the
normal in-distribution, session-level test split. This is the paper's
"all families seen" baseline / performance ceiling: compare it to the
zero-day hold-out table to see how much of the accuracy gap comes from the
hold-out itself.

Mechanism (unchanged from run_no_holdout.py): passing a holdout category
name that doesn't exist makes the zero-day carve-out empty, so every real
category flows into train/val/test. Zero-day columns (stage1_recall,
override_trap_catch_rate, zero_day_slipped_through_rate) will be null by
design.

Reported: stage2_accuracy, attack_missed_as_unknown_rate,
control_catch_rate_known (trap firing on a fully in-distribution test set),
benign_false_alarm_rate, plus macro-F1 and per-class F1 from the Stage 2
report, each as mean +/- SD over seeds 42, 123, 7.
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]

import os
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
import polars as pl

from iot_cascade.config import CascadeConfig
from iot_cascade.logging_setup import logger, set_all_seeds
from iot_cascade.orchestration import run_zero_day_rotation, save_dashboard_artifact

DATA_PATH = os.environ.get("CASCADE_DATA", str(ROOT / "data" / "all_features_fused_v3.parquet"))
RESULTS_DIR = os.environ.get("CASCADE_RESULTS", str(ROOT / "results"))
SEEDS = [42, 123, 7]
EPOCHS = 10
FAKE_HOLDOUT = "__no_holdout__"

# Must match run_final_confirmation.py exactly.
TUNED_SETTINGS = dict(
    ks_d_threshold=0.45,
    zds_threshold=2.0,
    min_class_confidence=0.6,
    stage2_n_estimators=500,
    stage2_learning_rate=0.10,
    stage2_num_leaves=127,
    stage2_max_depth=127,
)

METRIC_COLS = [
    "stage2_accuracy", "attack_missed_as_unknown_rate",
    "control_catch_rate_known", "benign_false_alarm_rate", "known_attack_override_rate",
    "binary_recall", "binary_precision", "binary_fpr", "binary_f1",
    "stage1_binary_recall", "stage1_binary_precision", "stage1_binary_fpr", "stage1_binary_f1",
]


def metrics_from_confusion_matrix(cm: pd.DataFrame) -> dict:
    """Recomputes baseline metrics from a Stage 2 confusion matrix (rows =
    true_*, columns = pred_*), measured on Stage-1-flagged test windows.

    - missed_as_unknown: share of true-attack windows Stage 2 labeled
      'unknown' (same definition as attack_missed_as_unknown_rate).
    - benign_called_attack: share of flagged BENIGN windows Stage 2 assigned
      to a specific attack family. Denominator is flagged benign windows
      only, so it is NOT comparable to benign_false_alarm_rate.
    - accuracy: overall Stage 2 accuracy on the same windows.
    """
    attack_rows = [i for i in cm.index if i != "true_unknown"]
    attack_total = cm.loc[attack_rows].values.sum()
    missed = cm.loc[attack_rows, "pred_unknown"].sum() / attack_total if attack_total else np.nan
    benign = cm.loc["true_unknown"]
    benign_called_attack = 1 - benign["pred_unknown"] / benign.sum() if benign.sum() else np.nan
    accuracy = np.trace(cm.values) / cm.values.sum()
    return {
        "missed_as_unknown": float(missed),
        "benign_called_attack": float(benign_called_attack),
        "stage2_accuracy_from_cm": float(accuracy),
    }


def baseline_table_from_cms(cms: dict) -> pd.DataFrame:
    """One row per seed plus mean / SD rows, from {seed: {'cm': ..., ...}}."""
    rows = [{"seed": seed, **metrics_from_confusion_matrix(entry["cm"])} for seed, entry in cms.items()]
    df = pd.DataFrame(rows)
    numeric = df.drop(columns=["seed"])
    mean_row = {"seed": "mean", **numeric.mean().to_dict()}
    std_row = {"seed": "std", **numeric.std().to_dict()}
    return pd.concat([df, pd.DataFrame([mean_row, std_row])], ignore_index=True)


def print_baseline_row(table: pd.DataFrame, per_seed: pd.DataFrame | None = None) -> None:
    """Prints the paper-ready baseline row."""
    mean = table[table["seed"] == "mean"].iloc[0]
    std = table[table["seed"] == "std"].iloc[0]
    fa = "not computed"
    if per_seed is not None and "benign_false_alarm_rate" in per_seed.columns:
        vals = pd.to_numeric(per_seed["benign_false_alarm_rate"], errors="coerce").dropna()
        if len(vals):
            fa = f"{vals.mean():.2%} +/- {vals.std():.2%}"
    print("\n" + "=" * 90)
    print("BASELINE ROW (paper table):  Held out = None")
    print("=" * 90)
    print(f"ZD slipped            : n/a")
    print(f"Missed as UNK         : {mean['missed_as_unknown']:.2%} +/- {std['missed_as_unknown']:.2%}")
    print(f"Trap catch rate       : n/a")
    print(f"Benign false alarm    : {fa}")
    if per_seed is not None and "known_attack_override_rate" in per_seed.columns:
        ko = pd.to_numeric(per_seed["known_attack_override_rate"], errors="coerce").dropna()
        if len(ko):
            print(f"Known-attack override : {ko.mean():.2%} +/- {ko.std():.2%}"
                  "  (trap firing on KNOWN attack windows; baseline stand-in for trap catch)")
    print(f"Stage 2 accuracy      : {mean['stage2_accuracy_from_cm']:.2%} +/- {std['stage2_accuracy_from_cm']:.2%}")
    print(f"Benign called attack  : {mean['benign_called_attack']:.2%} +/- {std['benign_called_attack']:.2%}"
          "  (share of FLAGGED benign windows labeled as an attack family)")


def from_pickle(path: str) -> None:
    """No retraining: rebuild the baseline row from a saved confusion-matrix pickle.

    Usage:  py run_no_holdout_multi_seed.py --from-pickle <path-to-.pkl>
    """
    with open(path, "rb") as f:
        cms = pickle.load(f)
    table = baseline_table_from_cms(cms)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    print(table.round(4).to_string(index=False))
    print_baseline_row(table)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = pl.read_parquet(DATA_PATH)

    per_seed_rows = []
    per_class_rows = []
    cms = {}
    last_config = None

    for seed in SEEDS:
        logger.info(f"\n{'#'*70}\nNO-HOLDOUT, SEED {seed}\n{'#'*70}")
        set_all_seeds(seed)
        config = CascadeConfig(random_state=seed, **TUNED_SETTINGS)
        last_config = config
        results, confusion_matrices = run_zero_day_rotation(
            df, categories=[FAKE_HOLDOUT], config=config, epochs=EPOCHS,
            diagnostics_for="all" if seed == SEEDS[0] else "none",
        )
        results = results.copy()
        results["seed"] = seed
        per_seed_rows.append(results)

        cm_entry = confusion_matrices[FAKE_HOLDOUT]
        cms[seed] = cm_entry

        # Pull per-class precision/recall/F1 out of the Stage 2 report.
        report = cm_entry["report"]
        if isinstance(report, dict):
            report = pd.DataFrame(report).T
        rep = report.copy()
        rep["seed"] = seed
        rep["class"] = rep.index
        per_class_rows.append(rep.reset_index(drop=True))

    per_seed = pd.concat(per_seed_rows, ignore_index=True)
    per_class = pd.concat(per_class_rows, ignore_index=True)

    # Aggregate headline metrics (mean +/- SD over seeds).
    cols = [c for c in METRIC_COLS if c in per_seed.columns]
    summary = pd.DataFrame({
        "mean": per_seed[cols].mean(),
        "std": per_seed[cols].std(),
    })

    # Macro / weighted F1 from the report rows.
    f1_rows = {}
    for label in ("macro avg", "weighted avg"):
        sub = per_class[per_class["class"] == label]
        if not sub.empty and "f1-score" in sub.columns:
            f1_rows[f"{label.split()[0]}_f1"] = {
                "mean": sub["f1-score"].mean(), "std": sub["f1-score"].std(),
            }
    if f1_rows:
        summary = pd.concat([summary, pd.DataFrame(f1_rows).T])

    # Per-class F1 / recall, mean +/- SD across seeds (skip aggregate rows).
    skip = {"accuracy", "macro avg", "weighted avg"}
    class_summary = (
        per_class[~per_class["class"].isin(skip)]
        .groupby("class")[["precision", "recall", "f1-score", "support"]]
        .agg(["mean", "std"])
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    per_seed.to_csv(os.path.join(RESULTS_DIR, f"no_holdout_final_per_seed_{timestamp}.csv"), index=False)
    summary.to_csv(os.path.join(RESULTS_DIR, f"no_holdout_final_summary_{timestamp}.csv"))
    class_summary.to_csv(os.path.join(RESULTS_DIR, f"no_holdout_final_per_class_{timestamp}.csv"))
    with open(os.path.join(RESULTS_DIR, f"no_holdout_final_confusion_matrices_{timestamp}.pkl"), "wb") as f:
        pickle.dump(cms, f)

    # Dashboard artifact for the primary seed only (matches other scripts).
    primary_cm = {FAKE_HOLDOUT: cms[SEEDS[0]]}
    artifact_path = os.path.join(RESULTS_DIR, f"dashboard_artifact_no_holdout_final_{timestamp}.json")
    save_dashboard_artifact(
        per_seed[per_seed["seed"] == SEEDS[0]].drop(columns=["seed"]), primary_cm, artifact_path,
        seed=SEEDS[0], epochs=EPOCHS, config=last_config,
    )

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    print("\n" + "=" * 90)
    print("NO-HOLDOUT (all 7 families seen) -- FINAL CONFIG, mean +/- SD over seeds", SEEDS)
    print("(zero-day columns are null by design)")
    print("=" * 90)
    print(summary.round(4))
    print("\nPer-class (mean/std across seeds):")
    print(class_summary.round(3))
    print("\nPer-seed rows:")
    print(per_seed[["seed"] + cols].round(4).to_string(index=False))
    baseline_table = baseline_table_from_cms(cms)
    baseline_table.to_csv(os.path.join(RESULTS_DIR, f"no_holdout_final_baseline_row_{timestamp}.csv"), index=False)
    print("\nBaseline metrics recomputed from confusion matrices:")
    print(baseline_table.round(4).to_string(index=False))
    print_baseline_row(baseline_table, per_seed)

    print(f"\nSaved to {RESULTS_DIR} (timestamp {timestamp})")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--from-pickle":
        from_pickle(sys.argv[2])
    else:
        main()
