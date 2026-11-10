"""Supervised time-series binary classifiers (attack vs benign) -- the
"just make it correct" comparison for the cascade (H2).

Two models, trained WITH labels (unlike the cascade's unsupervised Stage 1):
  - cnn  : DeepAnT-style 1D-CNN over the 30-step per-device sequence -> logit
  - lstm : LSTM encoder (hidden 64, same as the LSTM-AE encoder) -> logit

Same per-device 30-second sequences (stride 5), same active-anchor rule, same
session-level splits, scaler and seeds as the cascade. Binary only: label1
attack=1 / benign=0. Early stopping + decision threshold are chosen on the
VALIDATION split (never on test).

Reported per fold (mean +/- SD over seeds): AUC, recall, precision, FPR, F1 on
active in-distribution test sequences; for held-out folds also zd_detect
(share of held-out-family sequences alerted) and zd_slipped (= 1 - detect).

Usage (nfstream-env active, no -m):
  py .\\run_supervised_sequence_models.py                # no-holdout baseline, 3 seeds, both models
  py .\\run_supervised_sequence_models.py --rotation     # + all 7 held-out families (hours on CPU)
  py .\\run_supervised_sequence_models.py --models cnn --epochs 6
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]

import argparse
import os
from datetime import datetime

import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from iot_cascade.config import CascadeConfig
from iot_cascade.logging_setup import DEVICE, logger, set_all_seeds
from iot_cascade.preprocessing import DataPreprocessor

DATA_PATH = os.environ.get("CASCADE_DATA", str(ROOT / "data" / "all_features_fused_v3.parquet"))
RESULTS_DIR = os.environ.get("CASCADE_RESULTS", str(ROOT / "results"))
SEEDS = [42, 123, 7]
NO_HOLDOUT = "__no_holdout__"
PACKETS = "network_packets_all_count"

TRAIN_PER_CLASS = 50_000   # sequences per class used for training (balanced)
VAL_CAP = 40_000           # validation sequences (natural class mix)
BATCH = 512
PRED_BATCH = 4096


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
class CNNClassifier(nn.Module):
    """DeepAnT-style conv stack, but ending in a binary logit."""

    def __init__(self, n_features: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, 64, 3, padding=1), nn.ReLU(),
            nn.Conv1d(64, 64, 3, padding=1), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):                      # x: (B, T, F)
        h = self.conv(x.transpose(1, 2))       # (B, 64, T)
        h = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        return self.head(h).squeeze(1)


class LSTMClassifier(nn.Module):
    """LSTM encoder (hidden 64) -> binary logit."""

    def __init__(self, n_features: int):
        super().__init__()
        self.lstm = nn.LSTM(n_features, 64, batch_first=True)
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.head(h[-1]).squeeze(1)


MODELS = {"cnn": CNNClassifier, "lstm": LSTMClassifier}


# --------------------------------------------------------------------------- #
# Data helpers
# --------------------------------------------------------------------------- #
def anchor_positions(sorted_df: pl.DataFrame, config: CascadeConfig) -> np.ndarray:
    """Row positions of every sequence anchor (last step) when each
    (session, device) series is cut into seq_len windows with `stride`."""
    g = sorted_df.select(
        pl.concat_str([pl.col(config.session_col).cast(pl.Utf8),
                       pl.col(config.device_col).cast(pl.Utf8)], separator="|")
    ).to_series().to_numpy()
    change = np.flatnonzero(g[1:] != g[:-1]) + 1
    starts, ends = np.r_[0, change], np.r_[change, len(g)]
    L, S = config.seq_len, config.stride
    parts = [np.arange(s + L - 1, e, S) for s, e in zip(starts, ends) if e - s >= L]
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)


def prepare(split_df: pl.DataFrame, prep: DataPreprocessor, config: CascadeConfig):
    """Returns scaled features, ACTIVE anchor positions, binary labels at those anchors."""
    d = split_df.sort([config.session_col, config.device_col, "window_index"], maintain_order=True)
    X = prep.transform(d).astype(np.float32)
    anchors = anchor_positions(d, config)
    active = d.get_column(PACKETS).to_numpy()[anchors] > 0
    anchors = anchors[active]
    y = (d.get_column(config.label1_col).to_numpy()[anchors] == "attack").astype(np.float32)
    return X, anchors, y


def batch_x(X: np.ndarray, anchors: np.ndarray, seq_len: int) -> torch.Tensor:
    idx = anchors[:, None] + np.arange(-(seq_len - 1), 1)[None, :]
    return torch.from_numpy(X[idx]).to(DEVICE)


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, anchors: np.ndarray, seq_len: int) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(anchors), PRED_BATCH):
        out.append(torch.sigmoid(model(batch_x(X, anchors[i:i + PRED_BATCH], seq_len))).cpu().numpy())
    return np.concatenate(out) if out else np.empty(0)


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    best_t, best_f = 0.5, -1.0
    for t in np.unique(np.quantile(p, np.linspace(0.02, 0.98, 97))):
        pred = p >= t
        tp = (pred & (y == 1)).sum()
        fp = (pred & (y == 0)).sum()
        fn = ((~pred) & (y == 1)).sum()
        f = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t


def binary_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    rec = tp / n_pos if n_pos else np.nan
    prec = tp / (tp + fp) if (tp + fp) else np.nan
    fpr = fp / n_neg if n_neg else np.nan
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else np.nan
    return dict(recall=rec, precision=prec, fpr=fpr, f1=f1)


# --------------------------------------------------------------------------- #
# One fold
# --------------------------------------------------------------------------- #
def run_fold(df, category, config, model_names, epochs, seed):
    prep = DataPreprocessor(config)
    splits = prep.zero_day_split(df, holdout_category=category)
    prep.fit_scaler(splits["train"])
    L = config.seq_len

    X_tr, a_tr, y_tr = prepare(splits["train"], prep, config)
    X_va, a_va, y_va = prepare(splits["val"], prep, config)
    X_te, a_te, y_te = prepare(splits["test"], prep, config)
    zd = splits["zero_day"]
    X_zd = a_zd = None
    if category != NO_HOLDOUT and zd.height > 0:
        X_zd, a_zd, _ = prepare(zd, prep, config)

    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y_tr == 1), np.flatnonzero(y_tr == 0)
    take = np.concatenate([
        rng.choice(pos, min(TRAIN_PER_CLASS, len(pos)), replace=False),
        rng.choice(neg, min(TRAIN_PER_CLASS, len(neg)), replace=False),
    ])
    a_fit, y_fit = a_tr[take], y_tr[take]
    if len(a_va) > VAL_CAP:
        keep = np.sort(rng.choice(len(a_va), VAL_CAP, replace=False))
        a_va, y_va = a_va[keep], y_va[keep]
    logger.info(f"[{category}] train seqs {len(a_fit):,} | val {len(a_va):,} | test {len(a_te):,}"
                f" | zero-day {0 if a_zd is None else len(a_zd):,}")

    rows = []
    for name in model_names:
        set_all_seeds(seed)
        torch.manual_seed(seed)
        model = MODELS[name](X_tr.shape[1]).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        lossf = nn.BCEWithLogitsLoss()
        best_auc, best_state, bad = -1.0, None, 0
        for ep in range(epochs):
            model.train()
            order = rng.permutation(len(a_fit))
            for i in range(0, len(order), BATCH):
                b = order[i:i + BATCH]
                xb = batch_x(X_tr, a_fit[b], L)
                yb = torch.from_numpy(y_fit[b]).to(DEVICE)
                opt.zero_grad()
                lossf(model(xb), yb).backward()
                opt.step()
            pv = predict(model, X_va, a_va, L)
            auc_v = roc_auc_score(y_va, pv) if len(np.unique(y_va)) > 1 else 0.5
            logger.info(f"[{category}|{name}|seed {seed}] epoch {ep + 1}/{epochs} val AUC {auc_v:.4f}")
            if auc_v > best_auc + 1e-4:
                best_auc, bad = auc_v, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= 2:
                    break
        model.load_state_dict(best_state)

        thr = best_f1_threshold(y_va, predict(model, X_va, a_va, L))
        pt = predict(model, X_te, a_te, L)
        row = dict(model=name, seed=seed, held_out_category=category, val_auc=best_auc, threshold=thr,
                   test_auc=roc_auc_score(y_te, pt), n_test=len(a_te))
        row.update(binary_metrics(y_te, pt >= thr))
        if a_zd is not None:
            pz = predict(model, X_zd, a_zd, L)
            row["zd_detect"] = float((pz >= thr).mean())
            row["zd_slipped"] = 1.0 - row["zd_detect"]
            row["zd_windows"] = len(a_zd)
        rows.append(row)
        logger.info(f"[{category}|{name}|seed {seed}] " + ", ".join(
            f"{k}={v:.4f}" for k, v in row.items() if isinstance(v, float)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", action="store_true", help="also run the 7 held-out families")
    ap.add_argument("--models", default="cnn,lstm")
    ap.add_argument("--epochs", type=int, default=8)
    args = ap.parse_args()
    model_names = [m.strip() for m in args.models.split(",")]

    os.makedirs(RESULTS_DIR, exist_ok=True)
    raw = pl.read_parquet(DATA_PATH)
    all_rows = []
    for seed in SEEDS:
        set_all_seeds(seed)
        config = CascadeConfig(random_state=seed)
        prep = DataPreprocessor(config)
        df = prep.clean(raw)
        df = prep.assign_sessions(df)
        df = prep.add_session_cardinality(df)
        df = prep.add_rolling_features(df)
        prep.validate_features(df)
        cats = [NO_HOLDOUT]
        if args.rotation:
            cats += sorted(c for c in df.get_column(config.label_col).unique().to_list()
                           if c not in ("benign", "unknown"))
        for cat in cats:
            all_rows += run_fold(df, cat, config, model_names, args.epochs, seed)
            pd.DataFrame(all_rows).to_csv(os.path.join(RESULTS_DIR, "supervised_seq_partial.csv"), index=False)

    per_seed = pd.DataFrame(all_rows)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    per_seed.to_csv(os.path.join(RESULTS_DIR, f"supervised_seq_per_seed_{stamp}.csv"), index=False)
    num = [c for c in per_seed.columns if c not in ("model", "seed", "held_out_category")]
    g = per_seed.groupby(["model", "held_out_category"])[num]
    summary = pd.concat([g.mean(), g.std().add_suffix("_std")], axis=1).reset_index()
    summary.to_csv(os.path.join(RESULTS_DIR, f"supervised_seq_summary_{stamp}.csv"), index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)
    print("\n" + "=" * 100 + "\nSUPERVISED SEQUENCE MODELS (copy everything below)\n" + "=" * 100)
    show = ["model", "held_out_category", "test_auc", "recall", "precision", "fpr", "f1",
            "zd_detect", "zd_slipped"]
    print(summary[[c for c in show if c in summary.columns]].round(4).to_string(index=False))
    print(f"\nSaved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
