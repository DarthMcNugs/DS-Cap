"""Zero-day rotation orchestrator.

_run_one_fold runs the entire cascade once, holding one label2 category out
entirely (never seen in Stage 1 fitting -- which is benign-only anyway --
Stage 2 training, or the trap's reference distributions). It returns Stage 1
recall and the trap's catch rate on the genuine zero-day set, a control
catch rate on known/in-distribution attacks (to check whether the trap is
actually discriminating novel from known, rather than just firing on
everything Stage 1 flags), and Stage 2's own per-class classification
report.

run_zero_day_rotation loops this across every label2 category.
run_multi_seed_rotation loops the whole rotation across multiple seeds, so
results can be reported as a distribution across independent runs rather
than a single snapshot -- single-run results were shown during development
to be unstable (e.g. the trap's discrimination direction flipping between
otherwise-identical runs).
"""

import gc
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import classification_report, confusion_matrix

from .config import CascadeConfig
from .logging_setup import log_memory, logger, set_all_seeds
from .meta_features import STAGE1_META_COLS, compute_stage1_row_scores
from .shap_explainer import build_explainer, class_level_importance, overall_importance, stage1_feature_importance
from .preprocessing import DataPreprocessor
from .stage1 import ParallelScreener
from .stage2 import Stage2Classifier, ZeroDayOverrideTrap


def _binary_metrics(y_true, stage1_flag, flagged_idx, final_labels) -> dict:
    """Binary attack-vs-benign metrics for the whole cascade, over ALL windows.

    Positive = real attack (label != "unknown"). The cascade ALERTS on a
    window when Stage 1 flagged it AND the final verdict is not "unknown"
    (a zero_day_candidate override counts as an alert). Windows Stage 1
    never flagged are treated as "no alert". Also reports Stage 1 alone
    (alert = flagged) so Stage 2's added value is visible.
    """
    y_true = np.asarray(y_true)
    is_attack = y_true != "unknown"
    n_pos, n_neg = int(is_attack.sum()), int((~is_attack).sum())

    def _rates(alert, prefix):
        tp = int((alert & is_attack).sum())
        fp = int((alert & ~is_attack).sum())
        recall = tp / n_pos if n_pos else None
        fpr = fp / n_neg if n_neg else None
        prec = tp / (tp + fp) if (tp + fp) else None
        f1 = (2 * prec * recall / (prec + recall)) if (prec and recall) else None
        r = lambda v: None if v is None else round(float(v), 4)
        return {f"{prefix}recall": r(recall), f"{prefix}precision": r(prec),
                f"{prefix}fpr": r(fpr), f"{prefix}f1": r(f1)}

    s1_alert = np.asarray(stage1_flag, dtype=bool)
    cascade_alert = np.zeros(len(y_true), dtype=bool)
    if len(flagged_idx) > 0:
        cascade_alert[np.asarray(flagged_idx)] = (np.asarray(final_labels) != "unknown")
    out = _rates(cascade_alert, "binary_")
    out.update(_rates(s1_alert, "stage1_binary_"))
    return out


def _run_one_fold(
    df: pl.DataFrame, category: str, config: CascadeConfig, epochs: int, capture_diagnostics: bool = False,
) -> dict:
    """Runs a single zero-day fold. All large objects (models, arrays) are
    local to this function, so they're released automatically when it
    returns -- important even in a script, since run_zero_day_rotation
    calls this once per category in a loop within one process.

    Stage 2 is trained on BOTH known attack categories AND benign windows
    that fool Stage 1 into flagging them (label2 == "unknown" in this
    dataset's convention) -- so Stage 2 has a genuine "this looks
    attack-like but is actually benign" class to predict, matching Zhang
    et al. (2023)'s original cascade design: the classifier can call
    something Normal, and only THEN does the zero-day trap get a chance to
    override that call if it doesn't statistically fit the benign
    reference. This also means the trap continues checking known-attack
    predictions too (not just benign-labeled ones), since that was already
    shown to add real value beyond Zhang's original benign-only check.

    Args:
        df: Full cleaned, sessionized, feature-engineered DataFrame (output
            of clean -> assign_sessions -> add_session_cardinality ->
            add_rolling_features).
        category: The label2 value to hold out as this fold's zero-day category.
        config: CascadeConfig.
        epochs: Training epochs for the Stage 1 PyTorch models.

    Returns:
        Dict of fold results: held_out_category, n_zero_day_windows,
        stage1_recall, override_trap_catch_rate, control_catch_rate_known,
        stage2_accuracy, stage2_mean_confidence, stage2_confusion_matrix,
        stage2_classification_report.
    """
    prep = DataPreprocessor(config)
    splits = prep.zero_day_split(df, holdout_category=category)

    prep.fit_scaler(splits["train"])

    # Split the benign training pool into two DISJOINT slices: one to fit
    # Stage 1, one to probe which benign windows fool Stage 1 into
    # flagging them. Using the same rows for both would let Stage 1
    # evaluate itself on data it was directly fit on, which understates
    # how often it false-positives on genuinely unseen benign traffic.
    benign_all = splits["train"].filter(pl.col(config.label1_col) == "benign")
    benign_shuffled = benign_all.sample(fraction=1.0, shuffle=True, seed=config.random_state)
    half = benign_shuffled.height // 2
    benign_for_stage1 = benign_shuffled.slice(0, half)
    benign_for_probe = benign_shuffled.slice(half, benign_shuffled.height - half)

    if benign_for_stage1.height > config.benign_train_cap:
        benign_for_stage1 = benign_for_stage1.sample(n=config.benign_train_cap, seed=config.random_state)
    if benign_for_probe.height > config.benign_stage2_probe_cap:
        benign_for_probe = benign_for_probe.sample(n=config.benign_stage2_probe_cap, seed=config.random_state)

    # Sort here so make_sequences_with_anchors()'s internal sort is a
    # no-op and anchor_positions correctly indexes into this exact order.
    benign_for_stage1 = benign_for_stage1.sort([config.session_col, config.device_col, "window_index"], maintain_order=True)
    X_flat_benign_full = prep.transform(benign_for_stage1).astype(np.float32)
    benign_seq_df = benign_for_stage1.with_columns([
        pl.Series(c, X_flat_benign_full[:, i]) for i, c in enumerate(config.feature_cols)
    ])
    # Use anchor_positions to select the flat rows that ACTUALLY correspond
    # to each sequence, rather than naively taking the first N rows -- with
    # stride > 1 and variable session lengths, "first N rows" is a
    # different (and category-biased) set of rows than "the N real
    # sequence anchors." This was a real bug: it systematically
    # over-represented whichever sessions happened to sort first and could
    # silently drop entire categories from evaluation.
    X_seq_benign, anchor_pos_benign = prep.make_sequences_with_anchors(benign_seq_df)
    X_seq_benign = X_seq_benign.astype(np.float32)
    X_flat_benign = X_flat_benign_full[anchor_pos_benign]
    # Active-anchor filter: fit Stage 1 and calibrate its thresholds only on
    # windows whose final second has traffic, so the training/calibration
    # population matches the population Stage 1 is later evaluated on.
    # (Idle seconds are easy to reconstruct and would drag the percentile
    # thresholds down, causing over-flagging of real traffic.)
    _act_benign = benign_for_stage1.get_column("network_packets_all_count").to_numpy()[anchor_pos_benign] > 0
    X_seq_benign = X_seq_benign[_act_benign]
    X_flat_benign = X_flat_benign[_act_benign]

    screener = ParallelScreener(config)
    screener.fit(X_flat_benign, X_seq_benign, epochs=epochs)

    # Recalibrate thresholds on session-disjoint VALIDATION benign windows
    # (active anchors only). Thresholds from the training data are
    # optimistic; unseen benign traffic scores higher.
    val_benign = splits["val"].filter(pl.col(config.label1_col) == "benign").sort(
        [config.session_col, config.device_col, "window_index"], maintain_order=True)
    if val_benign.height > 0:
        X_val_full = prep.transform(val_benign).astype(np.float32)
        val_seq_df = val_benign.with_columns([
            pl.Series(c, X_val_full[:, i]) for i, c in enumerate(config.feature_cols)
        ])
        X_seq_val, anchor_pos_val = prep.make_sequences_with_anchors(val_seq_df)
        _act_val = val_benign.get_column("network_packets_all_count").to_numpy()[anchor_pos_val] > 0
        X_seq_val = X_seq_val[_act_val].astype(np.float32)
        X_flat_val = X_val_full[anchor_pos_val][_act_val]
        if X_flat_val.shape[0] >= 1000:
            screener.calibrate_thresholds(X_flat_val, X_seq_val)
        else:
            logger.warning(f"Only {X_flat_val.shape[0]} validation benign windows -- "
                           "keeping training-data thresholds.")
    else:
        logger.warning("No validation benign rows -- keeping training-data thresholds.")
    del val_benign

    # Probe: which benign windows does Stage 1 flag as anomalous? These
    # become Stage 2's "unknown" (benign) training examples -- the hard
    # cases Stage 2 actually needs to learn to call benign, since easy,
    # obviously-normal traffic never reaches Stage 2 in the first place.
    probe_s1 = compute_stage1_row_scores(benign_for_probe, screener, prep, config)
    probe_flagged_mask = (
        (probe_s1["s1_if_score"] > screener.thresholds["isolation_forest"])
        | (probe_s1["s1_lstm_score"] > screener.thresholds["lstm_ae"])
        | (probe_s1["s1_deepant_score"] > screener.thresholds["deepant"])
    )
    # Active-anchor filter: keep only rows with traffic in that second.
    # Attack labels are session-level, so idle device-seconds inside an
    # attack session carry no attack signal; they are excluded from Stage 2
    # training and from evaluation (Stage 1 still trains on all benign).
    probe_active = benign_for_probe.get_column("network_packets_all_count") > 0
    flagged_benign_rows = benign_for_probe.filter(probe_flagged_mask & probe_active)
    logger.info(f"Benign probe: {flagged_benign_rows.height:,} / {benign_for_probe.height:,} "
                f"benign training windows flagged by Stage 1 -- added to Stage 2's 'unknown' class.")

    stage2_train_attack = splits["train"].filter(
        (pl.col(config.label1_col) == "attack") & (pl.col("network_packets_all_count") > 0))
    if stage2_train_attack.height > config.stage2_train_cap:
        stage2_train_attack = stage2_train_attack.sample(n=config.stage2_train_cap, seed=config.random_state)
    stage2_train = pl.concat([stage2_train_attack, flagged_benign_rows], how="diagonal")
    # Sort once, here, so every downstream use of stage2_train stays
    # consistent with make_sequences_with_anchors()'s internal sort.
    stage2_train = stage2_train.sort([config.session_col, config.device_col, "window_index"], maintain_order=True)

    # X_stage2_raw holds ONLY the original config.feature_cols columns --
    # this is what must be used anywhere Stage 1's models are involved
    # (they were fit on exactly len(config.feature_cols) features and will
    # raise a shape mismatch if given the augmented array below).
    X_stage2_raw = prep.transform(stage2_train).astype(np.float32)
    y_stage2 = stage2_train.get_column(config.label_col).to_numpy()

    # Yu et al. (2025) joint meta-features: append Stage 1's own anomaly
    # scores as extra columns for the Stage 2 classifier's input ONLY.
    stage2_train_s1 = compute_stage1_row_scores(stage2_train, screener, prep, config)
    s1_train_feats = stage2_train_s1.select(STAGE1_META_COLS).to_numpy().astype(np.float32)
    X_stage2 = np.hstack([X_stage2_raw, s1_train_feats])

    clf = Stage2Classifier(config)
    clf.fit(X_stage2, y_stage2)

    # Stage 2 accuracy on the in-distribution test set is now measured on
    # STAGE-1-FLAGGED test windows only (mix of known attacks and benign
    # windows that fooled Stage 1) -- this matches what Stage 2 actually
    # sees in production, and lets "unknown" show up as a real predicted/
    # true class in the confusion matrix rather than being excluded.
    test_sorted = splits["test"].sort([config.session_col, config.device_col, "window_index"], maintain_order=True)
    X_test_full = prep.transform(test_sorted).astype(np.float32)
    test_seq_df_full = test_sorted.with_columns([
        pl.Series(c, X_test_full[:, i]) for i, c in enumerate(config.feature_cols)
    ])
    # anchor_pos_test are the ACTUAL sequence-anchor row positions into
    # test_sorted -- using these (not a "first N rows" truncation) is what
    # guarantees each sequence's Stage 1 score, flat features, and true
    # label all describe the exact same physical row.
    X_seq_test_full, anchor_pos_test = prep.make_sequences_with_anchors(test_seq_df_full)
    X_seq_test_full = X_seq_test_full.astype(np.float32)
    # Active-anchor filter (see above): score/evaluate only windows whose
    # final second has traffic.
    _act_test = test_sorted.get_column("network_packets_all_count").to_numpy()[anchor_pos_test] > 0
    X_seq_test_full = X_seq_test_full[_act_test]
    anchor_pos_test = anchor_pos_test[_act_test]
    X_flat_test_full = X_test_full[anchor_pos_test]
    y_test_full = test_sorted.get_column(config.label_col).to_numpy()[anchor_pos_test]
    stage1_test_result = screener.score(X_flat_test_full, X_seq_test_full)

    test_s1 = compute_stage1_row_scores(test_sorted, screener, prep, config)
    # compute_stage1_row_scores returns one row per INPUT row (forward-
    # filled), in test_sorted's order -- so anchor_pos_test also correctly
    # selects the matching meta-feature rows here.
    s1_test_feats_full = test_s1.select(STAGE1_META_COLS).to_numpy().astype(np.float32)[anchor_pos_test]

    flagged_test_idx_for_acc = stage1_test_result.index[stage1_test_result["stage1_flag"]]

    X_test_stage2 = np.hstack([
        X_flat_test_full[flagged_test_idx_for_acc], s1_test_feats_full[flagged_test_idx_for_acc]
    ])
    y_test_stage2 = y_test_full[flagged_test_idx_for_acc]

    stage2_preds = clf.predict_proba(X_test_stage2)
    stage2_accuracy = (stage2_preds["predicted_label"].to_numpy() == y_test_stage2).mean()
    stage2_mean_confidence = stage2_preds["confidence"].mean()
    logger.info(f"Stage 2 accuracy on Stage-1-flagged test windows (attack + benign false positives): "
                f"{stage2_accuracy:.1%} (mean confidence: {stage2_mean_confidence:.3f})")

    stage2_pred_labels = stage2_preds["predicted_label"].to_numpy()
    class_labels = sorted(np.unique(np.concatenate([y_test_stage2, stage2_pred_labels])))
    cm = confusion_matrix(y_test_stage2, stage2_pred_labels, labels=class_labels)
    cm_df = pd.DataFrame(cm, index=[f"true_{c}" for c in class_labels],
                          columns=[f"pred_{c}" for c in class_labels])
    report = classification_report(y_test_stage2, stage2_pred_labels, labels=class_labels,
                                    output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report).T.round(3)
    logger.info(f"\nStage 2 confusion matrix (held-out category: {category}):\n{cm_df}")

    # Security-priority metric: a real attack window classified as the
    # WRONG attack category is a lesser error than a real attack window
    # classified as "unknown"/benign -- the first is still correctly
    # flagged as suspicious, the second is a genuine miss (it slips
    # through as if nothing happened). Standard accuracy treats both
    # errors identically; this metric specifically isolates the worse one.
    attack_missed_as_unknown_rate = None
    if "pred_unknown" in cm_df.columns:
        true_attack_rows = [idx for idx in cm_df.index if idx != "true_unknown"]
        if true_attack_rows:
            attack_totals = cm_df.loc[true_attack_rows].sum(axis=1).sum()
            missed_as_unknown = cm_df.loc[true_attack_rows, "pred_unknown"].sum()
            if attack_totals > 0:
                attack_missed_as_unknown_rate = round(float(missed_as_unknown / attack_totals), 4)
    logger.info(f"\nStage 2 per-class report:\n{report_df}")

    # KS/ZDS reference distributions (Stage 1-flagged training windows only).
    # Since stage2_train now includes flagged benign rows (label2="unknown"),
    # this automatically builds an "unknown" reference distribution too,
    # with no extra code needed -- fit_reference loops over whatever labels
    # are present.
    stage2_seq_df = stage2_train.with_columns([
        pl.Series(c, X_stage2_raw[:, i]) for i, c in enumerate(config.feature_cols)
    ])
    X_seq_stage2_train, anchor_pos_stage2 = prep.make_sequences_with_anchors(stage2_seq_df)
    X_seq_stage2_train = X_seq_stage2_train.astype(np.float32)
    # Use X_stage2_raw here, NOT X_stage2 -- screener.score() runs the
    # actual Stage 1 models, which were fit on exactly config.feature_cols
    # and will raise a shape mismatch if handed the augmented array.
    X_flat_stage2_train = X_stage2_raw[anchor_pos_stage2]
    # Labels for each sequence come from the SAME anchor positions, applied
    # to stage2_train's labels in its sorted order -- replaces a separate,
    # manually-reimplemented sequence-building loop that risked drifting
    # out of sync with make_sequences_with_anchors()'s own logic.
    labels_sorted = stage2_train.get_column(config.label_col).to_numpy()
    label_per_sequence = labels_sorted[anchor_pos_stage2]

    train_stage1_result = screener.score(X_flat_stage2_train, X_seq_stage2_train)
    ae_res = train_stage1_result["lstm_ae_score"].to_numpy()
    flagged_train_mask = train_stage1_result["stage1_flag"].to_numpy()

    trap = ZeroDayOverrideTrap(config)
    trap.fit_reference(label_per_sequence[flagged_train_mask], ae_res[flagged_train_mask])

    zd = splits["zero_day"]
    if zd.height == 0:
        logger.warning(f"No zero-day rows for '{category}' -- evaluating trap on the in-distribution test set only.")
        control_catch_rate = None
        benign_false_alarm_rate = None
        known_attack_override_rate = None
        if len(flagged_test_idx_for_acc) > 0:
            X_flagged_test = np.hstack([
                X_flat_test_full[flagged_test_idx_for_acc], s1_test_feats_full[flagged_test_idx_for_acc]
            ])
            preds_test = clf.predict_proba(X_flagged_test)
            residuals_test = stage1_test_result.loc[flagged_test_idx_for_acc, "lstm_ae_score"].to_numpy()
            final_test = trap.evaluate(preds_test, residuals_test)
            overridden = (final_test["final_label"] == "zero_day_candidate").to_numpy()
            flagged_labels = y_test_full[flagged_test_idx_for_acc]
            control_catch_rate = round(float(overridden.mean()), 4)
            is_benign = flagged_labels == "unknown"
            if (~is_benign).sum() > 0:
                known_attack_override_rate = round(float(overridden[~is_benign].mean()), 4)
            n_total_benign = int((y_test_full == "unknown").sum())
            if n_total_benign > 0:
                benign_false_alarm_rate = round(float(overridden[is_benign].sum() / n_total_benign), 4)
        _bin = _binary_metrics(
            y_test_full, stage1_test_result["stage1_flag"].to_numpy(), flagged_test_idx_for_acc,
            final_test["final_label"].to_numpy() if len(flagged_test_idx_for_acc) > 0 else [])
        return {**_bin, "held_out_category": category, "n_zero_day_windows": 0,
                "stage1_recall": None, "override_trap_catch_rate": None,
                "control_catch_rate_known": control_catch_rate,
                "known_attack_override_rate": known_attack_override_rate,
                "benign_false_alarm_rate": benign_false_alarm_rate,
                "attack_missed_as_unknown_rate": attack_missed_as_unknown_rate,
                "stage2_accuracy": round(float(stage2_accuracy), 4),
                "stage2_mean_confidence": round(float(stage2_mean_confidence), 4),
                "stage2_confusion_matrix": cm_df, "stage2_classification_report": report_df}

    zd = zd.sort([config.session_col, config.device_col, "window_index"], maintain_order=True)
    X_zd = prep.transform(zd).astype(np.float32)
    zd_seq_df = zd.with_columns([
        pl.Series(c, X_zd[:, i]) for i, c in enumerate(config.feature_cols)
    ])
    X_seq_zd, anchor_pos_zd = prep.make_sequences_with_anchors(zd_seq_df)
    X_seq_zd = X_seq_zd.astype(np.float32)
    _act_zd = zd.get_column("network_packets_all_count").to_numpy()[anchor_pos_zd] > 0
    X_seq_zd = X_seq_zd[_act_zd]
    anchor_pos_zd = anchor_pos_zd[_act_zd]
    if X_seq_zd.shape[0] == 0:
        logger.warning(f"Zero-day sessions for '{category}' too short for seq_len={config.seq_len} -- skipping.")
        return {"held_out_category": category, "n_zero_day_windows": 0,
                "stage1_recall": None, "override_trap_catch_rate": None, "control_catch_rate_known": None,
                "stage2_accuracy": round(float(stage2_accuracy), 4),
                "stage2_mean_confidence": round(float(stage2_mean_confidence), 4),
                "stage2_confusion_matrix": cm_df, "stage2_classification_report": report_df}
    X_flat_zd = X_zd[anchor_pos_zd]
    zd_session_ids = zd.get_column(config.session_col).to_numpy()[anchor_pos_zd]
    all_zd_sessions = pd.unique(zd_session_ids)
    n_zero_day_sessions = len(all_zd_sessions)

    stage1_result = screener.score(X_flat_zd, X_seq_zd)
    stage1_recall = stage1_result["stage1_flag"].mean()

    zd_s1 = compute_stage1_row_scores(zd, screener, prep, config)
    s1_zd_feats = zd_s1.select(STAGE1_META_COLS).to_numpy().astype(np.float32)[anchor_pos_zd]

    flagged_idx = stage1_result.index[stage1_result["stage1_flag"]]
    zero_day_override_reasons = None
    n_total_zero_day = X_flat_zd.shape[0]
    n_never_flagged = n_total_zero_day - len(flagged_idx)
    if len(flagged_idx) == 0:
        trap_catch_rate = np.nan
        # Nothing was ever flagged, so every genuinely novel window
        # "slipped through" without even reaching Stage 2 -- the worst
        # possible outcome under the "never let it look benign" priority.
        zero_day_slipped_through_rate = 1.0 if n_total_zero_day > 0 else None
    else:
        X_flagged = np.hstack([X_flat_zd[flagged_idx], s1_zd_feats[flagged_idx]])
        preds = clf.predict_proba(X_flagged)
        residuals_flagged = stage1_result.loc[flagged_idx, "lstm_ae_score"].to_numpy()
        final = trap.evaluate(preds, residuals_flagged)
        trap_catch_rate = (final["final_label"] == "zero_day_candidate").mean()
        zero_day_override_reasons = final["override_reason"].value_counts().to_dict()

        # Security-priority metric, applied to the trap's own decisions:
        # a genuinely novel window ending up labeled "unknown" (system
        # says "looks benign") is the worst outcome -- worse than being
        # mislabeled as some OTHER known attack category, which is still
        # flagged as suspicious and would draw an analyst's attention.
        # Windows Stage 1 never even flagged are folded in here too --
        # never reaching Stage 2 at all is the same "slipped through"
        # outcome from a security standpoint, just one step earlier.
        n_final_unknown = (final["final_label"] == "unknown").sum()
        zero_day_slipped_through_rate = round(
            float((n_never_flagged + n_final_unknown) / n_total_zero_day), 4
        ) if n_total_zero_day > 0 else None

    # Control check: same trap logic, applied to the in-distribution test
    # set (known categories + benign) -- lets you see whether the trap is
    # actually discriminating novel-vs-known, or just firing on anything
    # Stage 1 flags. Reuses the Stage 1 scoring already computed above for
    # the accuracy check, rather than re-running it.
    control_catch_rate = np.nan
    preds_test = None
    residuals_test = None
    control_override_reasons = None
    if len(flagged_test_idx_for_acc) > 0:
        X_flagged_test = np.hstack([
            X_flat_test_full[flagged_test_idx_for_acc], s1_test_feats_full[flagged_test_idx_for_acc]
        ])
        preds_test = clf.predict_proba(X_flagged_test)
        residuals_test = stage1_test_result.loc[flagged_test_idx_for_acc, "lstm_ae_score"].to_numpy()
        final_test = trap.evaluate(preds_test, residuals_test)
        control_catch_rate = (final_test["final_label"] == "zero_day_candidate").mean()
        control_override_reasons = final_test["override_reason"].value_counts().to_dict()

    # Benign false-alarm rate: of every genuine benign ("unknown") window
    # in the held-out in-distribution test set -- flagged or not -- what
    # fraction ends up with the WHOLE system's final verdict being
    # "zero_day_candidate"? This has never been directly measured
    # anywhere in this project before -- every existing trap metric
    # (control_catch_rate_known, override_trap_catch_rate) is scoped to
    # ATTACK traffic. A benign window that's never flagged correctly
    # contributes zero false alarms; the denominator is every genuine
    # benign window regardless, matching the same convention
    # zero_day_slipped_through_rate/attack_missed_as_unknown_rate already
    # use (denominator = the whole relevant population, not just the
    # flagged subset).
    benign_mask_full = y_test_full == "unknown"
    n_total_benign = int(benign_mask_full.sum())
    benign_false_alarm_rate = None
    if n_total_benign > 0:
        n_benign_false_alarms = 0
        if len(flagged_test_idx_for_acc) > 0:
            flagged_labels = y_test_full[flagged_test_idx_for_acc]
            benign_at_flagged_mask = flagged_labels == "unknown"
            n_benign_false_alarms = int(
                (final_test["final_label"][benign_at_flagged_mask] == "zero_day_candidate").sum()
            )
        benign_false_alarm_rate = round(float(n_benign_false_alarms / n_total_benign), 4)

    _bin = _binary_metrics(
        y_test_full, stage1_test_result["stage1_flag"].to_numpy(), flagged_test_idx_for_acc,
        final_test["final_label"].to_numpy() if len(flagged_test_idx_for_acc) > 0 else [])
    result = {
        **_bin,
        "held_out_category": category,
        "n_zero_day_windows": X_flat_zd.shape[0],
        "n_zero_day_sessions": n_zero_day_sessions,
        "stage1_recall": round(float(stage1_recall), 4),
        "override_trap_catch_rate": round(float(trap_catch_rate), 4) if not np.isnan(trap_catch_rate) else None,
        "zero_day_slipped_through_rate": zero_day_slipped_through_rate,
        "control_catch_rate_known": round(float(control_catch_rate), 4) if not np.isnan(control_catch_rate) else None,
        "benign_false_alarm_rate": benign_false_alarm_rate,
        "stage2_accuracy": round(float(stage2_accuracy), 4),
        "stage2_mean_confidence": round(float(stage2_mean_confidence), 4),
        "attack_missed_as_unknown_rate": attack_missed_as_unknown_rate,
        "stage2_confusion_matrix": cm_df,
        "stage2_classification_report": report_df,
    }

    if zero_day_override_reasons is not None or control_override_reasons is not None:
        # Cheap -- override_reason is already computed as part of
        # trap.evaluate() above, this just tallies it. Stashed separately
        # (like _diagnostics) rather than as columns in the main results
        # table, since a dict-per-cell doesn't serialize cleanly to CSV.
        result["_override_reasons"] = {
            "zero_day": zero_day_override_reasons or {},
            "control": control_override_reasons or {},
        }

    if capture_diagnostics:
        # Feature importance (both stages) and KS reference/current
        # distribution samples, for the dashboard's diagnostics view.
        # Reuses arrays already built above for scoring -- no extra heavy
        # computation beyond the SHAP calls themselves. Only computed for
        # whichever fold the caller designates (run_zero_day_rotation
        # requests this for just the first category by default), since
        # SHAP-on-IsolationForest and SHAP-on-LightGBM both add real time
        # and doing this for every fold would meaningfully slow a rotation
        # down for marginal extra insight.
        rng = np.random.default_rng(config.random_state)

        stage1_importance = stage1_feature_importance(
            screener.iso_forest, X_flat_stage2_train, list(config.feature_cols), sample_size=1000,
        )

        stage2_feature_names = list(config.feature_cols) + STAGE1_META_COLS
        sample_n = min(2000, X_stage2.shape[0])
        sample_idx = rng.choice(X_stage2.shape[0], sample_n, replace=False)
        explainer = build_explainer(clf)
        stage2_class_importance = class_level_importance(
            explainer, clf, X_stage2[sample_idx], stage2_feature_names,
        )
        stage2_overall_importance = overall_importance(stage2_class_importance)

        MAX_KS_SAMPLE = 300
        ks_distributions = {}
        if preds_test is not None and residuals_test is not None:
            for cls, ref in trap.reference_residuals.items():
                ref_sample = ref if len(ref) <= MAX_KS_SAMPLE else rng.choice(ref, MAX_KS_SAMPLE, replace=False)
                current_mask = (preds_test["predicted_label"] == cls).to_numpy()
                current_vals = residuals_test[current_mask]
                current_sample = (
                    current_vals if len(current_vals) <= MAX_KS_SAMPLE
                    else rng.choice(current_vals, MAX_KS_SAMPLE, replace=False)
                )
                ks_distributions[cls] = {
                    "reference": [round(float(v), 5) for v in ref_sample],
                    "current": [round(float(v), 5) for v in current_sample],
                }

        # Stage 1 ROC data: every threshold decision this project makes
        # (stage1_percentile, etc.) picks ONE point on what's actually a
        # whole tradeoff curve. Pools genuine benign scores (the "unknown"
        # rows already present in the in-distribution test set, isolated
        # via y_test_full) against the zero-day set's scores (100% real
        # attack, never trained on) for each Stage 1 model individually.
        # Curves are downsampled to a fixed number of points before
        # storing, to keep the artifact a reasonable size regardless of
        # how many windows a category actually has.
        from sklearn.metrics import roc_auc_score, roc_curve

        roc_data = {}
        benign_mask = y_test_full == "unknown"
        score_col_map = {
            "isolation_forest": "isolation_forest_score",
            "lstm_ae": "lstm_ae_score",
            "deepant": "deepant_score",
        }
        MAX_ROC_POINTS = 200
        for model_name, score_col in score_col_map.items():
            benign_scores = stage1_test_result[score_col].to_numpy()[benign_mask]
            attack_scores = stage1_result[score_col].to_numpy()
            if len(benign_scores) == 0 or len(attack_scores) == 0:
                continue
            scores = np.concatenate([benign_scores, attack_scores])
            labels = np.concatenate([np.zeros(len(benign_scores)), np.ones(len(attack_scores))])
            fpr, tpr, _ = roc_curve(labels, scores)
            auc = roc_auc_score(labels, scores)
            if len(fpr) > MAX_ROC_POINTS:
                idx = np.linspace(0, len(fpr) - 1, MAX_ROC_POINTS).astype(int)
                fpr, tpr = fpr[idx], tpr[idx]
            roc_data[model_name] = {
                "fpr": [round(float(v), 5) for v in fpr],
                "tpr": [round(float(v), 5) for v in tpr],
                "auc": round(float(auc), 5),
            }

        result["_diagnostics"] = {
            "stage1_importance": stage1_importance.to_dict(),
            "stage2_overall_importance": stage2_overall_importance.to_dict(),
            "stage2_class_importance": stage2_class_importance.to_dict(),
            "ks_distributions": ks_distributions,
            "roc_data": roc_data,
        }

    return result


def run_zero_day_rotation(
    df: pl.DataFrame, categories: Optional[list[str]] = None, config: CascadeConfig = None, epochs: int = 15,
    diagnostics_for: str = "all",
) -> tuple[pd.DataFrame, dict]:
    """Runs the full cascade once per attack category, holding each out as a zero-day.

    Args:
        df: Raw fused DataFrame (before preprocessing -- clean/assign_sessions/
            add_session_cardinality/add_rolling_features run once here,
            up front, shared across all folds).
        categories: label2 categories to rotate through. Defaults to all
            non-benign, non-unknown categories present in df.
        config: CascadeConfig. Defaults to CascadeConfig() if not given.
        epochs: Training epochs per fold for the Stage 1 PyTorch models.
        diagnostics_for: Which categories get SHAP feature importance + KS
            distribution samples captured (see _run_one_fold's
            capture_diagnostics). "all" (default) computes it for every
            category -- real extra time (SHAP on both the Isolation Forest
            and the classifier, per fold), fine for a local/offline setup
            with no per-call cost. "first" computes it only for the first
            category in `categories`, the cheaper option if you're running
            many categories and only need one representative example.
            "none" skips it entirely.

    Returns:
        Tuple of (summary_df, confusion_matrices), where confusion_matrices
        is {category: {"cm": DataFrame, "report": DataFrame}}.
    """
    if config is None:
        config = CascadeConfig()

    if categories is None:
        categories = sorted(
            c for c in df.get_column(config.label_col).unique().to_list()
            if c not in ("benign", "unknown")
        )

    prep = DataPreprocessor(config)
    log_memory("before clean")
    df = prep.clean(df)
    log_memory("after clean")
    df = prep.assign_sessions(df)
    log_memory("after assign_sessions")
    df = prep.add_session_cardinality(df)
    gc.collect()
    log_memory("after add_session_cardinality")
    df = prep.add_rolling_features(df)
    gc.collect()
    log_memory("after add_rolling_features")
    prep.validate_features(df)

    summary_rows = []
    confusion_matrices = {}

    for i, category in enumerate(categories):
        logger.info(f"\n{'='*70}\nZERO-DAY FOLD: holding out '{category}'\n{'='*70}")
        try:
            # Diagnostics (SHAP feature importance for both stages + KS
            # reference/current distribution samples) are computed per
            # diagnostics_for -- "all" (default) captures it for every
            # category, "first" only for the first one. SHAP on both the
            # Isolation Forest and the classifier adds real time per fold,
            # so "first" remains available for large/expensive rotations
            # where that cost matters.
            should_capture = diagnostics_for == "all" or (diagnostics_for == "first" and i == 0)
            result = _run_one_fold(df, category, config, epochs, capture_diagnostics=should_capture)
            diagnostics = result.pop("_diagnostics", None)
            override_reasons = result.pop("_override_reasons", None)
            confusion_matrices[category] = {
                "cm": result.pop("stage2_confusion_matrix"),
                "report": result.pop("stage2_classification_report"),
            }
            if diagnostics is not None:
                confusion_matrices[category]["diagnostics"] = diagnostics
            if override_reasons is not None:
                confusion_matrices[category]["override_reasons"] = override_reasons
            summary_rows.append(result)
        except Exception:
            logger.exception(f"Fold for category '{category}' failed -- continuing to next category.")
            summary_rows.append({
                "held_out_category": category, "n_zero_day_windows": None,
                "stage1_recall": None, "override_trap_catch_rate": None,
                "control_catch_rate_known": None, "stage2_accuracy": None, "stage2_mean_confidence": None,
            })
        finally:
            gc.collect()

    return pd.DataFrame(summary_rows), confusion_matrices


def _df_to_json_safe(df: pd.DataFrame) -> dict:
    """Converts a DataFrame into the {"data", "columns", "index"} shape
    analyst_context.py expects, with every value cast to a native Python
    type -- numpy int64/float64 (which pandas DataFrames are full of) are
    NOT JSON-serializable by json.dumps() as-is, and would raise a
    TypeError partway through export otherwise.
    """
    return {
        "data": [[(v.item() if hasattr(v, "item") else v) for v in row] for row in df.values.tolist()],
        "columns": [str(c) for c in df.columns],
        "index": [str(i) for i in df.index],
    }


def save_dashboard_artifact(
    results: pd.DataFrame,
    confusion_matrices: dict,
    output_path: str,
    seed: Optional[int] = None,
    epochs: Optional[int] = None,
    per_seed_results: Optional[pd.DataFrame] = None,
    config: Optional[CascadeConfig] = None,
) -> None:
    """Exports one completed rotation's results as a single JSON artifact
    for the Streamlit analyst dashboard (analyst_chat_app.py /
    analyst_context.py) to load.

    Args:
        results: The summary DataFrame from run_zero_day_rotation() (or
            the aggregated mean/std summary from
            run_multi_seed_rotation_for_dashboard()).
        confusion_matrices: The {category: {"cm": DataFrame, "report":
            DataFrame, "diagnostics": dict (optional, only present for
            whichever category had capture_diagnostics=True)}} dict.
        output_path: Where to write the JSON file.
        seed: The random seed(s) used for this run, for the metadata
            block. Pass a single int for a single-seed run, or a list of
            ints for a multi-seed run.
        epochs: The epoch count used for this run, for the metadata block.
        per_seed_results: For multi-seed runs, the raw (non-aggregated)
            per-seed-per-category results, with a "seed" column -- lets
            the dashboard show a genuine seed-by-seed comparison rather
            than only the mean/std. None for single-seed runs.
        config: The CascadeConfig used for this run. When given, the
            actual threshold/cap values that produced these results
            (stage1_percentile, ks_d_threshold, zds_threshold,
            min_class_confidence, feature count, training caps) are
            recorded in metadata -- without this, there's no way to later
            tell which settings produced a given artifact (e.g. whether
            it used the 95th or 65th percentile threshold), which matters
            once you're comparing multiple runs.
    """
    diagnostics_by_category = {
        category: detail["diagnostics"]
        for category, detail in confusion_matrices.items()
        if "diagnostics" in detail
    }
    override_reasons_by_category = {
        category: detail["override_reasons"]
        for category, detail in confusion_matrices.items()
        if "override_reasons" in detail
    }

    artifact = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "seed": seed,
            "epochs": epochs,
            "config": {
                "stage1_percentile": config.stage1_percentile,
                "ks_d_threshold": config.ks_d_threshold,
                "zds_threshold": config.zds_threshold,
                "min_class_confidence": config.min_class_confidence,
                "n_features": len(config.feature_cols),
                "feature_cols": list(config.feature_cols),
                "seq_len": config.seq_len,
                "stride": config.stride,
                "stage2_train_cap": config.stage2_train_cap,
                "benign_train_cap": config.benign_train_cap,
                "benign_stage2_probe_cap": config.benign_stage2_probe_cap,
                "stage2_n_estimators": config.stage2_n_estimators,
                "stage2_learning_rate": config.stage2_learning_rate,
                "stage2_num_leaves": config.stage2_num_leaves,
                "stage2_max_depth": config.stage2_max_depth,
            } if config is not None else None,
        },
        "rotation_summary": json.loads(results.to_json(orient="records")),
        "per_category": {
            category: {
                "classification_report": _df_to_json_safe(detail["report"]),
                "confusion_matrix": _df_to_json_safe(detail["cm"]),
            }
            for category, detail in confusion_matrices.items()
        },
        "diagnostics": diagnostics_by_category,
        "override_reasons": override_reasons_by_category,
        "per_seed_results": (
            json.loads(per_seed_results.to_json(orient="records")) if per_seed_results is not None else None
        ),
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)
    logger.info(f"Saved dashboard artifact to {output_path}")


def run_multi_seed_rotation(
    df: pl.DataFrame, seeds: list[int], categories: Optional[list[str]] = None, epochs: int = 10,
    results_dir: str = "results",
) -> pd.DataFrame:
    """Runs the full zero-day rotation once per seed, tagging every result
    row with which seed produced it.

    Each seed gets its own CascadeConfig (so GroupShuffleSplit, subsampling,
    IsolationForest, and LightGBM are all seeded consistently) and its own
    call to set_all_seeds (so PyTorch's initialization/training is seeded
    too). This lets you quantify how stable each category's Stage 1 recall,
    override trap catch rate, and Stage 2 accuracy are across independent
    runs, rather than trusting any single run's numbers.

    Args:
        df: Raw fused DataFrame (before preprocessing).
        seeds: List of random seeds to run, e.g. [42, 123, 7].
        categories: label2 categories to rotate through (default: all).
        epochs: Training epochs per fold, per seed.
        results_dir: Directory to write the combined CSV to.

    Returns:
        Combined results DataFrame across all seeds, with a `seed` column.
        Also written to results_dir as a timestamped CSV.
    """
    all_results = []
    for seed in seeds:
        logger.info(f"\n{'#'*70}\nSTARTING SEED {seed}\n{'#'*70}")
        set_all_seeds(seed)
        seed_config = CascadeConfig(random_state=seed)
        results_this_seed, _ = run_zero_day_rotation(
            df, categories=categories, config=seed_config, epochs=epochs
        )
        results_this_seed["seed"] = seed
        all_results.append(results_this_seed)
        gc.collect()

    combined = pd.concat(all_results, ignore_index=True)

    out_dir = Path(results_dir)
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"multi_seed_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    combined.to_csv(out_path, index=False)
    logger.info(f"Saved multi-seed results to {out_path}")

    return combined


def run_multi_seed_rotation_for_dashboard(
    df: pl.DataFrame, seeds: list[int], categories: Optional[list[str]] = None, epochs: int = 10,
    primary_seed: Optional[int] = None,
) -> tuple[pd.DataFrame, dict, list[int], pd.DataFrame]:
    """Multi-seed version of run_zero_day_rotation() that produces output
    ready for save_dashboard_artifact() -- unlike run_multi_seed_rotation()
    (which discards confusion matrices to keep output size manageable
    across many seeds), this keeps ONE seed's confusion matrices AND
    diagnostics (the "primary" seed, first in the list by default) so the
    dashboard has something concrete to show per category, while still
    aggregating every NUMERIC metric across all seeds as mean AND std --
    the std columns are what let the analyst assistant answer real
    stability questions ("how consistent is this across seeds"), which
    single-seed artifacts can't speak to at all.

    Args:
        df: Raw fused DataFrame (before preprocessing).
        seeds: List of random seeds to run, e.g. [42, 123, 7].
        categories: label2 categories to rotate through (default: all).
        epochs: Training epochs per fold, per seed.
        primary_seed: Which seed's confusion matrices/diagnostics to keep.
            Defaults to the first seed in the list.

    Returns:
        Tuple of (aggregated_summary, primary_seed_confusion_matrices,
        seeds, raw_per_seed_results). aggregated_summary has one row per
        category, with each numeric metric reported as both "<metric>"
        (the mean) and "<metric>_std" (the standard deviation across
        seeds). raw_per_seed_results is the un-aggregated combined
        DataFrame (one row per seed per category, with a "seed" column)
        for a genuine seed-by-seed comparison view.
    """
    primary_seed = primary_seed if primary_seed is not None else seeds[0]
    if primary_seed not in seeds:
        raise ValueError(f"primary_seed={primary_seed} must be one of the requested seeds: {seeds}")

    all_results = []
    primary_confusion_matrices = {}
    for seed in seeds:
        logger.info(f"\n{'#'*70}\nSTARTING SEED {seed}\n{'#'*70}")
        set_all_seeds(seed)
        seed_config = CascadeConfig(random_state=seed)
        # Diagnostics are only ever kept for the primary seed (non-primary
        # seeds' confusion_matrices/diagnostics get discarded entirely
        # below), so skip the extra SHAP compute on every other seed --
        # otherwise it'd be pure wasted work.
        results_this_seed, cm_this_seed = run_zero_day_rotation(
            df, categories=categories, config=seed_config, epochs=epochs,
            diagnostics_for="all" if seed == primary_seed else "none",
        )
        results_this_seed["seed"] = seed
        all_results.append(results_this_seed)
        if seed == primary_seed:
            primary_confusion_matrices = cm_this_seed
        gc.collect()

    combined = pd.concat(all_results, ignore_index=True)

    numeric_cols = [c for c in combined.columns if c not in ("held_out_category", "seed")]
    grouped = combined.groupby("held_out_category")[numeric_cols]
    means = grouped.mean()
    stds = grouped.std()
    stds.columns = [f"{c}_std" for c in stds.columns]

    aggregated = pd.concat([means, stds], axis=1).reset_index()
    return aggregated, primary_confusion_matrices, seeds, combined
