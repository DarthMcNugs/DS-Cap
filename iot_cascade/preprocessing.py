"""Data preprocessing and synchronization layer for the DataSense pipeline.

Handles structural null-filling, leakage-safe session assignment, group-aware
stratified zero-day splitting, scaling, sequence windowing for the deep
models, and two feature-engineering passes (session-level attacker
cardinality, multi-scale rolling aggregates) added after initial confusion-
matrix diagnosis showed the base feature set couldn't separate dos/ddos/recon.
"""

from typing import Optional

import numpy as np
import polars as pl
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from .config import CascadeConfig
from .logging_setup import logger


class DataPreprocessor:
    """Cleans, sessionizes, and windows the already-fused DataSense DataFrame.

    Responsibilities:
        1. Structural null handling (log_* columns are null when a window
           had no MQTT traffic -- not missing-at-random, so they're filled
           with 0 plus an explicit `has_log_data` indicator rather than
           dropped or mean-imputed).
        2. Session assignment: attack rows already have one session per
           `source_pcap`; the single benign pcap is chunked into
           pseudo-sessions of randomly sampled length (drawn from the real
           attack session-length distribution) so both classes have
           comparable, independent temporal units to split on.
        3. Group-aware, stratified train/val/test/zero-day splitting at the
           session level, never at the row level, to avoid leaking adjacent
           1-second windows (which are highly autocorrelated) across splits.
           At least one session per remaining category is forced into both
           val and test, since small categories (bruteforce: 8 sessions,
           web: 5) could otherwise get zero sessions in a fold's test split
           purely by chance, silently making them unevaluated for that fold.
        4. Session-level attacker cardinality and multi-scale rolling
           aggregate feature engineering.
        5. Scaling and fixed-length sequence construction for the two deep
           models, both batched/pre-allocated to avoid large transient
           memory allocations.

    Attributes:
        config: The CascadeConfig driving column names and hyperparameters.
        scaler: Fitted StandardScaler (fit on training data only).
    """

    def __init__(self, config: CascadeConfig):
        self.config = config
        self.scaler: Optional[StandardScaler] = None
        logger.info("DataPreprocessor initialized.")

    # ------------------------------------------------------------------ #
    # Structural cleaning
    # ------------------------------------------------------------------ #
    def clean(self, df: pl.DataFrame) -> pl.DataFrame:
        """Applies structural null handling and basic type fixes.

        Only validates the log_* columns it directly operates on here --
        derived columns (session cardinality, rolling features) don't exist
        yet at this point in the pipeline and are validated later, once all
        preprocessing steps have run, via validate_features().

        Args:
            df: Raw fused DataFrame (network + MQTT lanes already joined).

        Returns:
            A cleaned Polars DataFrame with no remaining nulls in the
            log_* feature columns.

        Raises:
            ValueError: If a configured log_* feature column is missing
                from `df`.
        """
        required_for_clean = [c for c in self.config.feature_cols if c.startswith("log_")]
        missing = [c for c in required_for_clean if c not in df.columns]
        if missing:
            raise ValueError(f"Configured log feature columns not found in df: {missing}")

        try:
            log_cols = [c for c in self.config.feature_cols if c.startswith("log_")]
            df = df.with_columns(
                pl.col("log_messages_count").is_not_null().cast(pl.Int8).alias("has_log_data")
            )
            df = df.with_columns([pl.col(c).fill_null(0) for c in log_cols])
            df = df.with_columns([
                pl.col(c).fill_null(0) for c in self.config.feature_cols
                if c not in log_cols and c in df.columns  # skip not-yet-created derived columns
            ])
            logger.info(f"Cleaned {df.height:,} rows; {len(log_cols)} log columns structurally filled.")
        except Exception:
            logger.exception("Failed during structural null handling.")
            raise

        return df

    # ------------------------------------------------------------------ #
    # Session assignment (attack pcaps are already 1 session each; benign
    # needs to be chunked into pseudo-sessions of comparable length)
    # ------------------------------------------------------------------ #
    def assign_sessions(self, df: pl.DataFrame) -> pl.DataFrame:
        """Assigns a leakage-safe `session_id` group key to every row.

        Attack rows use their existing `source_pcap` (each pcap is already
        one contiguous, single-label event). The single benign pcap is
        split into pseudo-sessions whose lengths are drawn (with
        replacement) from the real attack session-length distribution, so
        that benign gets a comparable number of independent temporal units
        to split on rather than being treated as one giant block.

        Args:
            df: Cleaned DataFrame containing `label1`, `source_pcap`, and
                `window_index`.

        Returns:
            The DataFrame with a new `session_id` column.
        """
        try:
            rng = np.random.default_rng(self.config.random_state)

            attack_lengths = (
                df.filter(pl.col(self.config.label1_col) == "attack")
                .group_by("source_pcap")
                .agg(pl.len().alias("n"))
                .sort("source_pcap")  # group_by order is arbitrary in Polars; sort so rng.choice is reproducible
                .get_column("n")
                .to_numpy()
            )

            benign = df.filter(pl.col(self.config.label1_col) == "benign").sort("window_index", maintain_order=True)
            n_benign = benign.height

            chunk_lengths, total = [], 0
            while total < n_benign:
                draw = int(min(rng.choice(attack_lengths), n_benign - total))
                if draw <= 0:
                    break
                chunk_lengths.append(draw)
                total += draw
            chunk_ids = np.repeat(np.arange(len(chunk_lengths)), chunk_lengths)[:n_benign]

            benign = benign.with_columns(
                (pl.lit("benign_chunk_") + pl.Series("cid", chunk_ids).cast(pl.Utf8))
                .alias(self.config.session_col)
            )
            attack = df.filter(pl.col(self.config.label1_col) == "attack").with_columns(
                pl.col("source_pcap").alias(self.config.session_col)
            )

            out = pl.concat([attack, benign], how="diagonal")
            n_sessions = out.get_column(self.config.session_col).n_unique()
            logger.info(f"Assigned {n_sessions:,} independent sessions "
                        f"({len(chunk_lengths)} benign pseudo-chunks + attack pcaps).")
            return out
        except Exception:
            logger.exception("Failed during session assignment.")
            raise

    # ------------------------------------------------------------------ #
    # Group-aware, stratified splitting, with one category held out
    # entirely to simulate a zero-day (never seen in training or Stage 2
    # fitting).
    # ------------------------------------------------------------------ #
    def zero_day_split(
        self, df: pl.DataFrame, holdout_category: str, val_frac: float = 0.15, test_frac: float = 0.15
    ) -> dict[str, pl.DataFrame]:
        """Splits data at the session level, holding one attack category out.

        All sessions belonging to `holdout_category` are removed from the
        pool entirely before splitting and returned separately as
        `zero_day` -- Stage 1 is fit on benign-only data as usual, and
        Stage 2 never sees this category's label during training.

        Among the remaining categories, at least one session per category is
        forced into `test` (and a second into `val`, where available)
        before the normal random group split runs on everything else -- a
        pure random GroupShuffleSplit can easily assign zero sessions from
        small categories (e.g. bruteforce: 8 total sessions, web: 5) to
        test, silently making that category unevaluated for the whole fold.

        Args:
            df: Sessionized DataFrame (output of `assign_sessions`).
            holdout_category: The `label2` value to treat as the unseen
                zero-day category for this fold.
            val_frac: Fraction of remaining sessions for validation.
            test_frac: Fraction of remaining sessions for the in-distribution
                test set.

        Returns:
            Dict with keys 'train', 'val', 'test', 'zero_day', each a
            Polars DataFrame.
        """
        try:
            zero_day = df.filter(pl.col(self.config.label_col) == holdout_category)
            remaining = df.filter(pl.col(self.config.label_col) != holdout_category)

            session_categories = (
                remaining.select([self.config.session_col, self.config.label_col])
                .unique()
                .sort([self.config.label_col, self.config.session_col])  # unique() order is arbitrary; sort for reproducibility
                .to_pandas()
            )

            forced_test, forced_val = [], []
            rng_local = np.random.default_rng(self.config.random_state)
            for _, group in session_categories.groupby(self.config.label_col):
                sessions = group[self.config.session_col].tolist()
                if len(sessions) >= 2:
                    picks = rng_local.choice(sessions, size=min(2, len(sessions)), replace=False)
                    forced_test.append(picks[0])
                    if len(picks) > 1:
                        forced_val.append(picks[1])

            remaining_for_split = remaining.filter(
                ~pl.col(self.config.session_col).is_in(forced_test + forced_val)
            )

            sessions = remaining_for_split.select(self.config.session_col).unique().sort(self.config.session_col).to_pandas()
            gss1 = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=self.config.random_state)
            trainval_idx, test_idx = next(gss1.split(sessions, groups=sessions[self.config.session_col]))
            trainval_sessions = sessions.iloc[trainval_idx][self.config.session_col].tolist()
            test_sessions = sessions.iloc[test_idx][self.config.session_col].tolist() + forced_test

            trainval_df = remaining_for_split.filter(pl.col(self.config.session_col).is_in(trainval_sessions))
            tv_sessions = trainval_df.select(self.config.session_col).unique().sort(self.config.session_col).to_pandas()
            gss2 = GroupShuffleSplit(
                n_splits=1, test_size=val_frac / (1 - test_frac), random_state=self.config.random_state
            )
            train_idx, val_idx = next(gss2.split(tv_sessions, groups=tv_sessions[self.config.session_col]))
            train_sessions = tv_sessions.iloc[train_idx][self.config.session_col].tolist()
            val_sessions = tv_sessions.iloc[val_idx][self.config.session_col].tolist() + forced_val

            splits = {
                "train": trainval_df.filter(pl.col(self.config.session_col).is_in(train_sessions)),
                "val": remaining.filter(pl.col(self.config.session_col).is_in(val_sessions)),
                "test": remaining.filter(pl.col(self.config.session_col).is_in(test_sessions)),
                "zero_day": zero_day,
            }
            for name, part in splits.items():
                logger.info(f"  [{holdout_category} held out] {name}: {part.height:,} rows, "
                            f"{part.get_column(self.config.session_col).n_unique()} sessions")
            return splits
        except Exception:
            logger.exception(f"Failed during zero-day split (holdout={holdout_category}).")
            raise

    def validate_features(self, df: pl.DataFrame) -> None:
        """Confirms all configured feature columns exist, after all
        preprocessing steps (session cardinality, rolling features, etc.)
        have run. Call this once, right before fit_scaler/transform.

        Args:
            df: The fully-preprocessed DataFrame to validate.

        Raises:
            ValueError: If any configured feature column is still missing.
        """
        missing = [c for c in self.config.feature_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Configured feature columns still missing after preprocessing: {missing}")

    # ------------------------------------------------------------------ #
    # Scaling -- fit on train only, applied everywhere else
    # ------------------------------------------------------------------ #
    def fit_scaler(self, train_df: pl.DataFrame) -> None:
        """Fits a StandardScaler on the training split's feature matrix only.

        Casts to float32 before fitting -- halves peak memory versus
        sklearn's float64 default, which matters given how large the
        training splits are on this dataset.
        """
        X = train_df.select(self.config.feature_cols).to_numpy().astype(np.float32)
        self.scaler = StandardScaler().fit(X)
        logger.info("Scaler fit on training data.")

    def transform(self, df: pl.DataFrame) -> np.ndarray:
        """Applies the fitted scaler to a DataFrame's feature columns.

        Raises:
            RuntimeError: If called before `fit_scaler`.
        """
        if self.scaler is None:
            raise RuntimeError("Scaler not fit yet -- call fit_scaler() on the training split first.")
        return self.scaler.transform(df.select(self.config.feature_cols).to_numpy().astype(np.float32))

    # ------------------------------------------------------------------ #
    # Sequence windowing for LSTM-AE / DeepAnT
    # ------------------------------------------------------------------ #
    def make_sequences(self, df: pl.DataFrame) -> np.ndarray:
        """Builds fixed-length, non-leaking sequences for the deep models.

        Windows are built *within* each session only (sliding window never
        crosses a session boundary), sorted by `window_index`. The output
        array is pre-allocated at its final size and filled in place,
        rather than collected into a Python list and stacked at the end --
        collecting into a list and calling np.stack() at the end transiently
        needs roughly double the final array's memory (the list of
        individual arrays, plus the newly allocated contiguous output),
        which was the root cause of a hard crash (access violation, no
        catchable Python exception) during development on the largest folds.

        Args:
            df: A DataFrame slice (feature cols plus session_col +
                window_index present) for one split.

        Returns:
            Array of shape (n_sequences, seq_len, n_features).
        """
        X_seq, _ = self.make_sequences_with_anchors(df)
        return X_seq

    def make_sequences_with_anchors(self, df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Like make_sequences, but also returns each sequence's ANCHOR ROW
        POSITION -- the index (into df, sorted by [session_col,
        window_index]) of that sequence's last row.

        This matters because a naive "take the first N rows of a flat
        array to match N sequences" approach is WRONG once stride > 1 and
        sessions have varying lengths: sequences do not correspond to the
        first N rows of the sorted data, they correspond to specific,
        scattered anchor rows (one per stride-step within each session).
        Silently taking the first N rows instead systematically
        over-represents whichever sessions happen to sort first and can
        drop categories whose sessions sort later entirely -- this was a
        real bug that corrupted a Stage 2 confusion matrix's per-category
        support during development, since the truncated selection ended up
        composed almost entirely of a few categories.

        Callers that need to pair a sequence's Stage 1 score with the
        exact same row's other data (a true label, a flat feature vector
        built separately, etc.) MUST index using anchor_positions, not a
        `[:n]` truncation, and MUST build that other array from the same
        `df.sort([session_col, window_index])` ordering used here.

        Args:
            df: A DataFrame slice (feature cols plus session_col +
                window_index present) for one split.

        Returns:
            Tuple of (X_seq, anchor_positions):
                X_seq: (n_sequences, seq_len, n_features) float32 array.
                anchor_positions: (n_sequences,) int64 array of row
                    positions into df sorted by [session_col, window_index].
        """
        seq_len, stride = self.config.seq_len, self.config.stride
        pdf = df.sort([self.config.session_col, self.config.device_col, "window_index"], maintain_order=True).to_pandas()
        feats = pdf[self.config.feature_cols].to_numpy().astype(np.float32)
        n_features = feats.shape[1]

        session_groups = list(pdf.groupby([self.config.session_col, self.config.device_col]).indices.items())

        n_sequences = 0
        for _, idx in session_groups:
            if len(idx) >= seq_len:
                n_sequences += (len(idx) - seq_len) // stride + 1

        result = np.empty((n_sequences, seq_len, n_features), dtype=np.float32)
        anchor_positions = np.empty(n_sequences, dtype=np.int64)

        pos = 0
        for _, idx in session_groups:
            if len(idx) < seq_len:
                continue
            block = feats[idx]
            for start in range(0, len(block) - seq_len + 1, stride):
                result[pos] = block[start:start + seq_len]
                anchor_positions[pos] = idx[start + seq_len - 1]
                pos += 1

        logger.info(f"Built {result.shape[0]:,} sequences of length {seq_len}.")
        return result, anchor_positions

    # ------------------------------------------------------------------ #
    # Feature engineering: session-level attacker cardinality
    # ------------------------------------------------------------------ #
    def add_session_cardinality(self, df: pl.DataFrame) -> pl.DataFrame:
        """Computes session-level distinct attacker cardinality features.

        Unlike the per-window `_count` columns, this looks at the TRUE
        number of distinct source IPs and destination MACs seen across an
        ENTIRE session -- the signal that should distinguish a
        single-source DoS from a multi-source DDoS, which per-window counts
        can understate if the same handful of attacker IPs simply
        re-appear across many consecutive windows.

        Uses list-aware aggregation (split + explode inside group_by)
        rather than explode + separate group_by + join. The explode-first
        approach materializes a massive intermediate frame -- each row
        multiplied by however many semicolon-separated IPs/MACs it
        contains, which can balloon into tens of millions of rows on this
        dataset -- spiking memory well beyond what the final result needs.
        Running this lazily with streaming collection keeps memory bounded.

        Args:
            df: Sessionized DataFrame containing `network_ips_src` and
                `network_macs_dst` (semicolon-joined list columns).

        Returns:
            df with two new session-constant columns added:
            `session_distinct_src_ips`, `session_distinct_dst_macs`.
        """
        try:
            session_stats = (
                df.lazy()
                .group_by(self.config.session_col)
                .agg([
                    pl.col("network_ips_src").str.split(";").list.explode()
                    .filter(pl.col("network_ips_src").str.split(";").list.explode() != "")
                    .n_unique()
                    .alias("session_distinct_src_ips"),
                    pl.col("network_macs_dst").str.split(";").list.explode()
                    .filter(pl.col("network_macs_dst").str.split(";").list.explode() != "")
                    .n_unique()
                    .alias("session_distinct_dst_macs"),
                ])
                .collect(engine="streaming")
            )

            df = df.join(session_stats, on=self.config.session_col, how="left")
            df = df.with_columns([
                pl.col("session_distinct_src_ips").fill_null(0),
                pl.col("session_distinct_dst_macs").fill_null(0),
            ])
            logger.info("Added session-level attacker cardinality features "
                        "(session_distinct_src_ips, session_distinct_dst_macs).")
            return df
        except Exception:
            logger.exception("Failed while computing session-level cardinality.")
            raise

    # ------------------------------------------------------------------ #
    # Feature engineering: multi-scale rolling aggregates
    # ------------------------------------------------------------------ #
    def add_rolling_features(self, df: pl.DataFrame, windows: list[int] = [2, 5, 10]) -> pl.DataFrame:
        """Adds rolling trailing-window aggregates within each session.

        Captures short-term temporal patterns a single 1-second window
        can't see -- e.g. a port scan touching many DISTINCT ports across
        several consecutive windows looks different from a flood hammering
        the same target continuously, even if their single-window packet
        counts look similar.

        Args:
            df: Sessionized DataFrame, must contain `window_index` and
                `session_col`.
            windows: Trailing window sizes (in number of 1-second rows) to
                aggregate over.

        Returns:
            df with new columns `rolling_{w}s_packets_sum`,
            `rolling_{w}s_ports_max` for each w in `windows`.
        """
        try:
            df = df.sort([self.config.session_col, self.config.device_col, "window_index"], maintain_order=True)
            new_cols = []
            for w in windows:
                new_cols.append(
                    pl.col("network_packets_all_count")
                    .rolling_sum(window_size=w, min_samples=1)
                    .over([self.config.session_col, self.config.device_col])
                    .alias(f"rolling_{w}s_packets_sum")
                )
                new_cols.append(
                    pl.col("network_ports_dst_count")
                    .rolling_max(window_size=w, min_samples=1)
                    .over([self.config.session_col, self.config.device_col])
                    .alias(f"rolling_{w}s_ports_max")
                )
            df = df.with_columns(new_cols)
            logger.info(f"Added rolling features for windows: {windows}")
            return df
        except Exception:
            logger.exception("Failed while computing rolling features.")
            raise
