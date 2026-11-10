"""Build compact, factual context for the IoT analyst chat."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd


def load_dashboard_artifact(path: str | Path) -> dict:
    """Load one JSON artifact exported after a rotation run."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def rotation_summary_frame(artifact: dict) -> pd.DataFrame:
    """Return the saved rotation summary as a DataFrame."""
    return pd.DataFrame(artifact.get("rotation_summary", []))


def per_seed_frame(artifact: dict) -> pd.DataFrame:
    """Returns the raw (non-aggregated) per-seed-per-category results, for
    a genuine seed-by-seed comparison view. Empty DataFrame if this
    artifact came from a single-seed run (per_seed_results is None in
    that case).
    """
    per_seed = artifact.get("per_seed_results")
    if not per_seed:
        return pd.DataFrame()
    return pd.DataFrame(per_seed)


def has_diagnostics(artifact: dict, category: str) -> bool:
    """Whether feature-importance/KS-distribution diagnostics were
    captured for this category (only computed for one category per run,
    see orchestration._run_one_fold's capture_diagnostics docs)."""
    return category in artifact.get("diagnostics", {})


def stage1_importance_frame(artifact: dict, category: str) -> pd.DataFrame:
    """Stage 1 (Isolation Forest) SHAP feature importance for the category
    that had diagnostics captured. Empty if not available for this category.
    """
    diag = artifact.get("diagnostics", {}).get(category, {})
    importance = diag.get("stage1_importance")
    if not importance:
        return pd.DataFrame()
    return pd.DataFrame(
        {"feature": list(importance.keys()), "mean_abs_shap": list(importance.values())}
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def stage1_roc_data(artifact: dict, category: str) -> dict:
    """Stage 1 ROC curve data (fpr/tpr/auc per model) for the category
    that had diagnostics captured. Empty dict if not available -- older
    artifacts saved before this was added won't have it.
    """
    diag = artifact.get("diagnostics", {}).get(category, {})
    return diag.get("roc_data", {})


def stage2_importance_frame(artifact: dict, category: str, overall: bool = True) -> pd.DataFrame:
    """Stage 2 (classifier) SHAP feature importance for the category that
    had diagnostics captured.

    Args:
        artifact: The loaded dashboard artifact.
        category: Which held-out category's diagnostics to read.
        overall: If True, return one ranking averaged across all Stage 2
            classes. If False, return the full per-class breakdown (one
            column per predicted class).

    Returns:
        Empty DataFrame if not available for this category.
    """
    diag = artifact.get("diagnostics", {}).get(category, {})
    if overall:
        importance = diag.get("stage2_overall_importance")
        if not importance:
            return pd.DataFrame()
        return pd.DataFrame(
            {"feature": list(importance.keys()), "mean_abs_shap": list(importance.values())}
        ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    else:
        class_importance = diag.get("stage2_class_importance")
        if not class_importance:
            return pd.DataFrame()
        return pd.DataFrame(class_importance)


def ks_distribution_data(artifact: dict, category: str) -> dict:
    """KS reference/current residual distribution samples for the category
    that had diagnostics captured -- {predicted_class: {"reference": [...],
    "current": [...]}}. Empty dict if not available for this category.
    """
    diag = artifact.get("diagnostics", {}).get(category, {})
    return diag.get("ks_distributions", {})


def override_reason_data(artifact: dict, category: str) -> dict:
    """Override-reason breakdown (how many overrides were confidence-driven
    vs. KS-mismatch vs. ZDS-mismatch vs. combinations) for the zero-day set
    and the in-distribution control set, for one category.

    Unlike diagnostics (SHAP/KS samples, only captured for some categories
    depending on diagnostics_for), this is cheap and captured for every
    category whenever the trap actually evaluates at least one window.

    Returns:
        {"zero_day": {reason: count, ...}, "control": {reason: count, ...}}
        -- either half can be an empty dict if that check never ran (e.g.
        no windows were flagged at all).
    """
    return artifact.get("override_reasons", {}).get(category, {"zero_day": {}, "control": {}})


def _pct(value) -> str:
    if value is None or pd.isna(value):
        return "not available"
    return f"{float(value):.1%}"


def _num(value, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return "not available"
    return f"{float(value):.{digits}f}"


def build_run_context(
    artifact: dict,
    category: Optional[str] = None,
    shap_record: Optional[dict] = None,
    trap_record: Optional[dict] = None,
    drift_record: Optional[dict] = None,
) -> str:
    """
    Produce a bounded evidence packet for one analyst-chat interaction.

    Category optionally focuses the context on one held-out attack class.
    SHAP/trap/drift records can be attached when the user selected a
    particular prediction or alert in the interface.
    """
    metadata = artifact.get("metadata", {})
    summary = rotation_summary_frame(artifact)

    lines = [
        "PIPELINE CONTEXT",
        "The system uses a two-stage cascade:",
        "- Stage 1: benign-trained anomaly screen using Isolation Forest, "
        "LSTM Autoencoder, and DeepAnT under an OR rule.",
        "- Stage 2: supervised classifier for known attack categories plus "
        "the hard-benign 'unknown' class.",
        "- Override trap: marks zero_day_candidate when confidence is low, "
        "KS residual mismatch is high, or ZDS residual ratio is high.",
        "",
        "RUN METADATA",
        f"- Timestamp: {metadata.get('timestamp', 'not available')}",
        f"- Seed: {metadata.get('seed', 'not available')}",
        f"- Stage 1 epochs: {metadata.get('epochs', 'not available')}",
    ]

    run_config = metadata.get("config")
    if run_config:
        lines.extend([
            f"- Stage 1 anomaly threshold percentile: {run_config.get('stage1_percentile')}",
            f"- KS D-statistic override threshold: {run_config.get('ks_d_threshold')}",
            f"- ZDS ratio override threshold: {run_config.get('zds_threshold')}",
            f"- Stage 2 minimum confidence before override: {run_config.get('min_class_confidence')}",
            f"- Number of features used: {run_config.get('n_features')}",
        ])
    lines.append("")

    if summary.empty:
        lines.append("No rotation summary was available in this artifact.")
        return "\n".join(lines)

    summary = summary.copy()
    if {
        "override_trap_catch_rate",
        "control_catch_rate_known",
    }.issubset(summary.columns):
        summary["zero_day_discrimination_gap"] = (
            summary["override_trap_catch_rate"]
            - summary["control_catch_rate_known"]
        )

    if category:
        selected = summary[
            summary["held_out_category"].astype(str) == str(category)
        ]
        if selected.empty:
            lines.append(
                f"No stored summary row exists for held-out category '{category}'."
            )
        else:
            row = selected.iloc[0]
            lines.extend(
                [
                    f"FOCUSED ZERO-DAY FOLD: {category}",
                    f"- Zero-day sequence-anchor windows: "
                    f"{row.get('n_zero_day_windows', 'not available')}",
                    f"- Stage 1 recall: {_pct(row.get('stage1_recall'))}",
                    f"- Override trap catch rate: "
                    f"{_pct(row.get('override_trap_catch_rate'))}",
                    f"- Known-control override rate: "
                    f"{_pct(row.get('control_catch_rate_known'))}",
                    f"- Zero-day discrimination gap: "
                    f"{_pct(row.get('zero_day_discrimination_gap'))}",
                    f"- Stage 2 accuracy on Stage-1-flagged "
                    f"in-distribution test windows: "
                    f"{_pct(row.get('stage2_accuracy'))}",
                    f"- Mean Stage 2 confidence: "
                    f"{_num(row.get('stage2_mean_confidence'))}",
                ]
            )

            if "attack_missed_as_unknown_rate" in row.index or "zero_day_slipped_through_rate" in row.index or "benign_false_alarm_rate" in row.index:
                lines.extend([
                    "",
                    "SECURITY PRIORITY METRICS -- LOWER IS BETTER FOR ALL (per the analyst's explicit "
                    "priority: a real attack classified as the WRONG attack category is a LESSER error "
                    "than a real attack classified as 'unknown'/benign -- the first is still flagged as "
                    "suspicious and would draw investigation, the second slips through as if nothing "
                    "happened. Standard accuracy treats both errors identically; these metrics do not):",
                    f"- Attacks (known categories) misclassified as 'unknown': "
                    f"{_pct(row.get('attack_missed_as_unknown_rate'))}",
                    f"- Zero-day windows that slipped through (never flagged by Stage 1, OR flagged but "
                    f"the trap's final verdict was still 'unknown'): {_pct(row.get('zero_day_slipped_through_rate'))}",
                    f"- Benign false-alarm rate (genuine benign windows the whole system incorrectly "
                    f"overrode to 'zero_day_candidate'): {_pct(row.get('benign_false_alarm_rate'))}",
                ])

            reasons = override_reason_data(artifact, category)
            zd_reasons = reasons.get("zero_day", {})
            control_reasons = reasons.get("control", {})
            if zd_reasons or control_reasons:
                lines.append("")
                lines.append(
                    "OVERRIDE REASON BREAKDOWN (which of the trap's three checks -- low "
                    "confidence, KS mismatch, ZDS mismatch, or a combination -- actually drove "
                    "each override; 'none' means the trap did not override that prediction):"
                )
                if zd_reasons:
                    lines.append(f"- Zero-day set: {zd_reasons}")
                if control_reasons:
                    lines.append(f"- Control (known-category) set: {control_reasons}")

            lines.extend(
                [
                    "",
                    "Interpretation note: a positive discrimination gap means "
                    "the trap marked the held-out category as novel more often "
                    "than known in-distribution traffic. A high catch rate by "
                    "itself is not enough if the known-control rate is also high.",
                    "",
                ]
            )

            category_detail = artifact.get("per_category", {}).get(category, {})
            report = category_detail.get("classification_report")
            if report:
                lines.append("CLASSIFICATION REPORT AVAILABLE")
                lines.append(
                    "The report contains per-class precision, recall, F1, and support."
                )

            if any(c.endswith("_std") for c in row.index):
                lines.append("")
                lines.append(
                    "SEED-TO-SEED STABILITY (this run aggregates multiple seeds -- "
                    "std columns show how much each metric varies across seeds):"
                )
                for metric in ("stage1_recall", "override_trap_catch_rate",
                               "control_catch_rate_known", "stage2_accuracy"):
                    std_col = f"{metric}_std"
                    if std_col in row.index and pd.notna(row.get(std_col)):
                        lines.append(f"- {metric} std across seeds: {_num(row.get(std_col))}")

            diag = artifact.get("diagnostics", {}).get(category, {})
            if diag:
                lines.append("")
                lines.append("FEATURE IMPORTANCE AVAILABLE for this category (from SHAP analysis):")
                stage1_imp = diag.get("stage1_importance", {})
                if stage1_imp:
                    top_stage1 = sorted(stage1_imp.items(), key=lambda kv: -kv[1])[:5]
                    lines.append(
                        "- Stage 1 (Isolation Forest) top features: "
                        + ", ".join(f"{name} ({val:.3f})" for name, val in top_stage1)
                    )
                stage2_imp = diag.get("stage2_overall_importance", {})
                if stage2_imp:
                    top_stage2 = sorted(stage2_imp.items(), key=lambda kv: -kv[1])[:5]
                    lines.append(
                        "- Stage 2 (classifier) top features overall: "
                        + ", ".join(f"{name} ({val:.3f})" for name, val in top_stage2)
                    )
                if diag.get("ks_distributions"):
                    lines.append(
                        "- KS reference-vs-current residual distribution samples are also "
                        "available for this category, per predicted class."
                    )

            per_seed = per_seed_frame(artifact)
            if not per_seed.empty and "held_out_category" in per_seed.columns:
                this_cat_per_seed = per_seed[per_seed["held_out_category"].astype(str) == str(category)]
                if not this_cat_per_seed.empty:
                    lines.append("")
                    lines.append("PER-SEED RESULTS AVAILABLE for this category:")
                    for _, seed_row in this_cat_per_seed.iterrows():
                        lines.append(
                            f"- seed {seed_row.get('seed')}: stage1_recall="
                            f"{_pct(seed_row.get('stage1_recall'))}, catch_rate="
                            f"{_pct(seed_row.get('override_trap_catch_rate'))}"
                        )
    else:
        lines.append("ALL HELD-OUT CATEGORIES")
        for _, row in summary.iterrows():
            line = (
                f"- {row.get('held_out_category')}: "
                f"Stage1 recall={_pct(row.get('stage1_recall'))}; "
                f"zero-day catch={_pct(row.get('override_trap_catch_rate'))}; "
                f"known-control={_pct(row.get('control_catch_rate_known'))}; "
                f"Stage2 accuracy={_pct(row.get('stage2_accuracy'))}"
            )
            if "attack_missed_as_unknown_rate" in row.index:
                line += f"; attacks missed as unknown={_pct(row.get('attack_missed_as_unknown_rate'))}"
            if "zero_day_slipped_through_rate" in row.index:
                line += f"; zero-day slipped through={_pct(row.get('zero_day_slipped_through_rate'))}"
            if "benign_false_alarm_rate" in row.index:
                line += f"; benign false alarm rate={_pct(row.get('benign_false_alarm_rate'))}"
            lines.append(line + ".")
        lines.append("")
        if ("attack_missed_as_unknown_rate" in summary.columns or "zero_day_slipped_through_rate" in summary.columns
                or "benign_false_alarm_rate" in summary.columns):
            lines.append(
                "SECURITY PRIORITY NOTE: for 'attacks missed as unknown', 'zero-day slipped "
                "through', and 'benign false alarm rate' above, LOWER is better. The first two measure "
                "real attacks that produced no alert at all, a worse outcome than an attack being "
                "flagged under the wrong category. The third measures the opposite failure -- genuine "
                "benign traffic incorrectly triggering a zero-day alert -- which is what an analyst "
                "would experience as noisy, untrustworthy alerting in a real deployment. Standard "
                "accuracy does not distinguish any of these error types from each other."
            )
            lines.append("")

    if shap_record:
        lines.extend(
            [
                "SELECTED PREDICTION: SHAP EVIDENCE",
                f"- Stage 2 predicted class: {shap_record.get('predicted_class')}",
                f"- Prediction confidence: {_pct(shap_record.get('confidence'))}",
                "- Top SHAP contributions:",
            ]
        )
        for feature, value in shap_record.get("top_features", []):
            direction = "toward" if value > 0 else "away from"
            lines.append(
                f"  - {feature}: SHAP={float(value):+.4f}, pushed {direction} "
                "the predicted class"
            )
        lines.append("")

    if trap_record:
        lines.extend(
            [
                "SELECTED PREDICTION: ZERO-DAY TRAP EVIDENCE",
                f"- Predicted label before override: "
                f"{trap_record.get('predicted_label', 'not available')}",
                f"- Final label: {trap_record.get('final_label', 'not available')}",
                f"- Confidence: {_pct(trap_record.get('confidence'))}",
                f"- KS statistic: {_num(trap_record.get('ks_statistic'))}",
                f"- ZDS ratio: {_num(trap_record.get('zds_ratio'))}",
                f"- Override triggered: "
                f"{trap_record.get('override_triggered', 'not available')}",
                f"- Override reason: "
                f"{trap_record.get('override_reason', 'not available')}",
                "",
            ]
        )

    if drift_record:
        lines.extend(
            [
                "DRIFT MONITOR EVIDENCE",
                f"- Drift alert: {drift_record.get('is_drift')}",
                f"- KS statistic: {_num(drift_record.get('ks_statistic'))}",
                f"- Reference mean residual: "
                f"{_num(drift_record.get('reference_mean'))}",
                f"- Current mean residual: "
                f"{_num(drift_record.get('current_mean'))}",
                "",
            ]
        )

    lines.extend(
        [
            "IMPORTANT LIMITATIONS",
            "- A zero_day_candidate is a model flag for analyst review, not "
            "proof of an attack.",
            "- Ground-truth labels are available in evaluation but may not be "
            "available in deployment.",
            "- Results are based on held-out categories within this dataset, "
            "which approximates but does not fully prove real-world zero-day "
            "generalization.",
        ]
    )

    return "\n".join(lines)