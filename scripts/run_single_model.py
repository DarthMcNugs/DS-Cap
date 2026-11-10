"""Single-model comparison (tests H2: does the cascade beat a single model?).

One LightGBM multiclass classifier -- the SAME Stage 2 class, hyperparameters
and 81 features as the cascade -- trained directly on ALL active training
windows (attacks + ALL benign, no Stage 1 filter, no Stage 1 meta-features,
no zero-day trap). Same data, same splits, same seeds, same hold-out rotation.

Evaluated row-wise on every active test window (the cascade scores every 5th
window as a sequence anchor; state this difference in the paper).

Outputs, per fold (no-holdout + each held-out family), mean +/- SD over seeds:
  - multiclass: accuracy, macro-F1, weighted-F1
  - binary (alert = predicted != "unknown"): recall, precision, FPR, F1
  - attack_missed_as_unknown_rate
  - zero-day (held-out folds): zd_slipped (held-out windows predicted
    "unknown") -- plain single model
  - zd_slipped_conf / benign_fa_conf: same, but also alerting when confidence
    < min_class_confidence (the trap's confidence rule ONLY -- a cheap partial
    trap ablation)

Usage:  py .\run_single_model.py     (run with the nfstream-env active)
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]

import os
from datetime import datetime

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import accuracy_score, f1_score

from iot_cascade.config import CascadeConfig
from iot_cascade.logging_setup import logger, set_all_seeds
from iot_cascade.preprocessing import DataPreprocessor
from iot_cascade.stage2 import Stage2Classifier

DATA_PATH = os.environ.get("CASCADE_DATA", str(ROOT / "data" / "all_features_fused_v3.parquet"))
RESULTS_DIR = os.environ.get("CASCADE_RESULTS", str(ROOT / "results"))
SEEDS = [42, 123, 7]
NO_HOLDOUT = "__no_holdout__"
ACTIVE = pl.col("network_packets_all_count") > 0

TUNED_SETTINGS = dict(
    ks_d_threshold=0.45, zds_threshold=2.0, min_class_confidence=0.6,
    stage2_n_estimators=500, stage2_learning_rate=0.10,
    stage2_num_leaves=127, stage2_max_depth=127,
)


def _sorted(frame: pl.DataFrame, config: CascadeConfig) -> pl.DataFrame:
    return frame.sort([config.session_col, config.device_col, "window_index"], maintain_order=True)


def _binary(y_true: np.ndarray, alert: np.ndarray) -> dict:
    pos = y_true != "unknown"
    tp, fp = int((alert & pos).sum()), int((alert & ~pos).sum())
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    rec = tp / n_pos if n_pos else np.nan
    prec = tp / (tp + fp) if (tp + fp) else np.nan
    fpr = fp / n_neg if n_neg else np.nan
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else np.nan
    return dict(recall=rec, precision=prec, fpr=fpr, f1=f1)


def run_fold(df: pl.DataFrame, category: str, config: CascadeConfig) -> dict:
    prep = DataPreprocessor(config)
    splits = prep.zero_day_split(df, holdout_category=category)
    prep.fit_scaler(splits["train"])
    lab = config.label_col

    train = _sorted(splits["train"].filter(ACTIVE), config)
    attack = train.filter(pl.col(config.label1_col) == "attack")
    benign = train.filter(pl.col(config.label1_col) == "benign")
    if attack.height > config.stage2_train_cap:
        attack = attack.sample(n=config.stage2_train_cap, seed=config.random_state)
    if benign.height > config.benign_train_cap:
        benign = benign.sample(n=config.benign_train_cap, seed=config.random_state)
    train = _sorted(pl.concat([attack, benign], how="diagonal"), config)

    clf = Stage2Classifier(config)
    clf.fit(prep.transform(train).astype(np.float32), train.get_column(lab).to_numpy())

    out = dict(held_out_category=category)

    # ---- in-distribution test (known attacks + benign), active windows ----
    test = _sorted(splits["test"].filter(ACTIVE), config)
    y = test.get_column(lab).to_numpy()
    pred = clf.predict_proba(prep.transform(test).astype(np.float32))
    p = pred["predicted_label"].to_numpy()
    conf = pred["confidence"].to_numpy()
    out["accuracy"] = accuracy_score(y, p)
    out["macro_f1"] = f1_score(y, p, average="macro", zero_division=0)
    out["weighted_f1"] = f1_score(y, p, average="weighted", zero_division=0)
    for k, v in _binary(y, p != "unknown").items():
        out[f"binary_{k}"] = v
    att = y != "unknown"
    out["attack_missed_as_unknown_rate"] = float((p[att] == "unknown").mean()) if att.any() else np.nan
    ben = ~att
    out["benign_fa"] = float((p[ben] != "unknown").mean()) if ben.any() else np.nan
    low = conf < config.min_class_confidence
    out["benign_fa_conf"] = float(((p[ben] != "unknown") | low[ben]).mean()) if ben.any() else np.nan
    out["known_attack_conf_alert"] = float((low[att]).mean()) if att.any() else np.nan

    # ---- held-out (zero-day) windows ----
    if category != NO_HOLDOUT and splits["zero_day"].height > 0:
        zd = _sorted(splits["zero_day"].filter(ACTIVE), config)
        zp = clf.predict_proba(prep.transform(zd).astype(np.float32))
        zl = zp["predicted_label"].to_numpy()
        zc = zp["confidence"].to_numpy()
        out["zd_windows"] = len(zl)
        out["zd_slipped"] = float((zl == "unknown").mean())
        out["zd_slipped_conf"] = float(((zl == "unknown") & (zc >= config.min_class_confidence)).mean())
    return out


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df_raw = pl.read_parquet(DATA_PATH)

    rows = []
    for seed in SEEDS:
        set_all_seeds(seed)
        config = CascadeConfig(random_state=seed, **TUNED_SETTINGS)
        prep = DataPreprocessor(config)
        df = prep.clean(df_raw)
        df = prep.assign_sessions(df)
        df = prep.add_session_cardinality(df)
        df = prep.add_rolling_features(df)
        prep.validate_features(df)

        categories = [NO_HOLDOUT] + sorted(
            c for c in df.get_column(config.label_col).unique().to_list()
            if c not in ("benign", "unknown")
        )
        for cat in categories:
            logger.info(f"SINGLE MODEL | seed {seed} | hold out: {cat}")
            r = run_fold(df, cat, config)
            r["seed"] = seed
            rows.append(r)
            pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, "single_model_partial.csv"), index=False)

    per_seed = pd.DataFrame(rows)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    per_seed.to_csv(os.path.join(RESULTS_DIR, f"single_model_per_seed_{stamp}.csv"), index=False)
    num = [c for c in per_seed.columns if c not in ("held_out_category", "seed")]
    g = per_seed.groupby("held_out_category")[num]
    summary = pd.concat([g.mean(), g.std().add_suffix("_std")], axis=1).reset_index()
    summary.to_csv(os.path.join(RESULTS_DIR, f"single_model_summary_{stamp}.csv"), index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)
    print("\n" + "=" * 100 + "\nSINGLE MODEL (copy everything below)\n" + "=" * 100)
    show = ["held_out_category", "accuracy", "macro_f1", "weighted_f1", "binary_recall", "binary_precision",
            "binary_fpr", "binary_f1", "attack_missed_as_unknown_rate", "benign_fa", "benign_fa_conf",
            "zd_slipped", "zd_slipped_conf"]
    print(summary[[c for c in show if c in summary.columns]].round(4).to_string(index=False))
    print(f"\nSaved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
