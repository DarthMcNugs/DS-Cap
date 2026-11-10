"""Yu et al. (2025)-style joint meta-features.

Rather than only using Stage 1 to decide *whether* a window is escalated to
Stage 2, this module computes Stage 1's own per-row anomaly scores and
appends them as extra input features for Stage 2's classifier -- giving
Stage 2 access to "how anomalous did each detector think this looked"
alongside the raw traffic features. This measurably improved both Stage 2
accuracy and the override trap's discrimination reliability during
development.
"""

import numpy as np
import polars as pl

from .config import CascadeConfig
from .logging_setup import logger
from .preprocessing import DataPreprocessor
from .stage1 import ParallelScreener

STAGE1_META_COLS = ["s1_if_score", "s1_lstm_score", "s1_deepant_score"]


def compute_stage1_row_scores(
    df_slice: pl.DataFrame, screener: ParallelScreener, prep: DataPreprocessor, config: CascadeConfig
) -> pl.DataFrame:
    """Computes Stage 1 anomaly scores for every row in df_slice, correctly
    row-aligned regardless of internal sort order.

    Stage 1's LSTM-AE/DeepAnT scores are inherently per-SEQUENCE (each
    sequence summarizes a trailing seq_len-window ending at one row), not
    per-row. This computes one score per sequence anchor (the last row of
    each strided window), then forward-fills within each session so every
    row inherits its most recent completed window's score. Rows before a
    session's first full window (fewer than seq_len prior rows) get each
    score's batch median as a neutral placeholder.

    Row alignment is guaranteed by attaching a temporary row index BEFORE
    any internal sorting, then restoring the caller's original row order
    at the end -- this avoids a class of alignment bug this pipeline hit
    repeatedly during development, where two arrays built via different
    sort orders were incorrectly assumed to correspond row-for-row.

    Sequences are built into a pre-allocated array rather than collected
    into a Python list and stacked at the end, for the same memory reason
    documented in DataPreprocessor.make_sequences -- this function is
    called up to 4 times per fold (train, in-distribution test, zero-day,
    control), so it's more exposed to that failure mode than most callers.

    Args:
        df_slice: Any DataFrame slice containing session_col, window_index,
            and all of config.feature_cols.
        screener: A fitted ParallelScreener.
        prep: The DataPreprocessor (for its fitted scaler).
        config: CascadeConfig.

    Returns:
        A DataFrame with the same rows, in the same order, as df_slice,
        with three new columns: s1_if_score, s1_lstm_score, s1_deepant_score.
    """
    df_slice = df_slice.with_row_index("_tmp_row_id")
    sorted_df = df_slice.sort([config.session_col, config.device_col, "window_index"], maintain_order=True)
    X_flat = prep.transform(sorted_df).astype(np.float32)

    seq_len, stride = config.seq_len, config.stride
    pdf = sorted_df.to_pandas()

    session_groups = list(pdf.groupby([config.session_col, config.device_col]).indices.items())
    n_features = X_flat.shape[1]

    n_sequences = 0
    for _, idx in session_groups:
        if len(idx) >= seq_len:
            n_sequences += (len(idx) - seq_len) // stride + 1

    if n_sequences == 0:
        out = df_slice.with_columns([pl.lit(0.0).alias(c) for c in STAGE1_META_COLS])
        return out.sort("_tmp_row_id").drop("_tmp_row_id")

    X_seq = np.empty((n_sequences, seq_len, n_features), dtype=np.float32)
    anchor_rows = np.empty(n_sequences, dtype=np.int64)

    pos = 0
    for _, idx in session_groups:
        if len(idx) < seq_len:
            continue
        block = X_flat[idx]
        for start in range(0, len(block) - seq_len + 1, stride):
            X_seq[pos] = block[start:start + seq_len]
            anchor_rows[pos] = idx[start + seq_len - 1]
            pos += 1

    X_flat_anchors = X_flat[anchor_rows]
    scored = screener.score(X_flat_anchors, X_seq)

    n_rows = len(sorted_df)
    if_scores = np.full(n_rows, np.nan, dtype=np.float32)
    lstm_scores = np.full(n_rows, np.nan, dtype=np.float32)
    deepant_scores = np.full(n_rows, np.nan, dtype=np.float32)
    if_scores[anchor_rows] = scored["isolation_forest_score"].to_numpy()
    lstm_scores[anchor_rows] = scored["lstm_ae_score"].to_numpy()
    deepant_scores[anchor_rows] = scored["deepant_score"].to_numpy()

    sorted_df = sorted_df.with_columns([
        pl.Series(STAGE1_META_COLS[0], if_scores),
        pl.Series(STAGE1_META_COLS[1], lstm_scores),
        pl.Series(STAGE1_META_COLS[2], deepant_scores),
    ])
    # np.nan (used above as the "no score yet" placeholder) is NOT the same
    # thing as a Polars null -- forward_fill() and fill_null() only operate
    # on nulls, so NaN values would silently pass through untouched without
    # this conversion.
    sorted_df = sorted_df.with_columns([pl.col(c).fill_nan(None) for c in STAGE1_META_COLS])
    sorted_df = sorted_df.with_columns([
        pl.col(c).forward_fill().over([config.session_col, config.device_col]) for c in STAGE1_META_COLS
    ])
    medians = sorted_df.select([pl.col(c).median() for c in STAGE1_META_COLS]).row(0)
    sorted_df = sorted_df.with_columns([
        pl.col(c).fill_null(m) for c, m in zip(STAGE1_META_COLS, medians)
    ])

    # Restore the caller's original row order -- this is the alignment guarantee.
    result = sorted_df.sort("_tmp_row_id").drop("_tmp_row_id")
    logger.info(f"Computed Stage 1 meta-features for {result.height:,} rows "
                f"({n_sequences:,} sequence anchors).")
    return result
