"""SHAP-based explainability for Stage 2 predictions.

Answers "why did Stage 2 classify this window the way it did" -- purely
local computation against the already-fitted Stage 2 model, no external
API calls. This is a prerequisite/input to the separate LLM explainer
module (llm_explainer.py), which turns this raw SHAP output into
natural-language text via a locally-hosted or frontier model.

Kept deliberately independent of llm_explainer.py: SHAP computation is
fast and free (runs on your own CPU), while the LLM call is the
expensive, API-dependent step -- you can inspect/debug SHAP output on its
own without needing any LLM endpoint configured at all.
"""

from typing import Optional

import numpy as np
import pandas as pd
import shap

from .logging_setup import logger
from .stage2 import Stage2Classifier


def build_explainer(clf: Stage2Classifier) -> shap.TreeExplainer:
    """Builds a SHAP TreeExplainer against a fitted Stage2Classifier's
    underlying LightGBM/XGBoost model.

    TreeExplainer works natively and exactly (not an approximation) for
    tree-based models, which is what both LightGBM and XGBoost are --
    no special-casing needed between the two backends.

    Args:
        clf: A fitted Stage2Classifier.

    Returns:
        A shap.TreeExplainer ready to call .shap_values() on.

    Raises:
        RuntimeError: If clf hasn't been fit yet.
    """
    if clf.model is None:
        raise RuntimeError("Stage2Classifier not fit yet -- call fit() first.")
    return shap.TreeExplainer(clf.model)


def explain_predictions(
    explainer: shap.TreeExplainer,
    clf: Stage2Classifier,
    X: np.ndarray,
    feature_names: list[str],
    top_n: int = 5,
) -> list[dict]:
    """Computes a per-row SHAP explanation: the predicted class, its
    confidence, and the top_n features that most pushed the model toward
    that specific prediction (by |SHAP value|, signed so you can see
    which features pushed FOR vs. AGAINST the predicted class).

    Args:
        explainer: A shap.TreeExplainer from build_explainer().
        clf: The fitted Stage2Classifier (for class name lookup).
        X: (n, n_features) matrix -- MUST be in the same column order as
            feature_names, and the same shape the classifier actually
            predicts on (raw feature_cols, or feature_cols + the 3
            STAGE1_META_COLS if this row went through the Yu et al.
            augmentation -- caller's responsibility to pass the right one).
        feature_names: Column names corresponding to X's columns, in order.
        top_n: How many top contributing features to report per row.

    Returns:
        List of dicts, one per row, each with:
            predicted_class, confidence,
            top_features: list of (feature_name, shap_value) tuples,
                sorted by |shap_value| descending.
    """
    if X.shape[1] != len(feature_names):
        raise ValueError(f"X has {X.shape[1]} columns but {len(feature_names)} feature_names given.")

    shap_values = explainer.shap_values(X)  # shape: (n_rows, n_features, n_classes) or (n_rows, n_features) for binary
    is_binary_shape = shap_values.ndim == 2  # see class_level_importance's docstring note for why this happens
    proba = clf.model.predict_proba(X)
    top_class_idx = proba.argmax(axis=1)
    confidences = proba.max(axis=1)

    explanations = []
    for i in range(X.shape[0]):
        cls_idx = top_class_idx[i]
        cls_name = clf.classes_[cls_idx]
        row_shap = shap_values[i, :] if is_binary_shape else shap_values[i, :, cls_idx]

        order = np.argsort(-np.abs(row_shap))[:top_n]
        top_features = [(feature_names[j], float(row_shap[j])) for j in order]

        explanations.append({
            "predicted_class": cls_name,
            "confidence": float(confidences[i]),
            "top_features": top_features,
        })

    return explanations


def stage1_feature_importance(
    iso_forest, X: np.ndarray, feature_names: list[str], sample_size: int = 1000,
) -> pd.Series:
    """SHAP-based feature importance for Stage 1's Isolation Forest.

    Unlike Stage 2 (a multiclass classifier -- SHAP values come out as
    one set per class), Isolation Forest has a single output (the
    anomaly score), so this returns one importance ranking, not one per
    class.

    Args:
        iso_forest: The fitted sklearn IsolationForest (screener.iso_forest).
        X: Raw (unaugmented -- no Stage 1 meta-features) feature matrix,
            same column order as feature_names.
        feature_names: Column names for X, in order.
        sample_size: SHAP on IsolationForest is slower per-row than on a
            classifier; subsample for speed on large datasets.

    Returns:
        Series indexed by feature name, mean |SHAP value|, sorted descending.
    """
    if X.shape[0] > sample_size:
        idx = np.random.default_rng(0).choice(X.shape[0], sample_size, replace=False)
        X = X[idx]
    explainer = shap.TreeExplainer(iso_forest)
    shap_values = explainer.shap_values(X)
    mean_abs = np.abs(shap_values).mean(axis=0)
    return pd.Series(mean_abs, index=feature_names, name="mean_abs_shap").sort_values(ascending=False)


def overall_importance(class_importance_df: pd.DataFrame) -> pd.Series:
    """Collapses class_level_importance()'s per-class matrix into one
    overall ranking (mean |SHAP| across all classes) -- for a single
    "what matters most to Stage 2 in general" view, as opposed to the
    per-class breakdown class_level_importance() itself provides.
    """
    return class_importance_df.mean(axis=1).sort_values(ascending=False)


def class_level_importance(
    explainer: shap.TreeExplainer,
    clf: Stage2Classifier,
    X: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    """Aggregates mean |SHAP value| per feature, per class, across a whole
    batch of rows -- answers "which features matter most for THIS class
    overall," as opposed to explain_predictions()'s per-row view.

    Args:
        explainer: A shap.TreeExplainer from build_explainer().
        clf: The fitted Stage2Classifier.
        X: (n, n_features) matrix, same requirements as explain_predictions.
        feature_names: Column names corresponding to X's columns, in order.

    Returns:
        DataFrame indexed by feature name, one column per class, values
        are mean |SHAP value| for that feature/class pair (higher = more
        influential for distinguishing that class).
    """
    if X.shape[1] != len(feature_names):
        raise ValueError(f"X has {X.shape[1]} columns but {len(feature_names)} feature_names given.")

    shap_values = explainer.shap_values(X)
    mean_abs = np.abs(shap_values).mean(axis=0)  # (n_features,) or (n_features, n_classes)

    if mean_abs.ndim == 1:
        # Binary classification (exactly 2 classes) -- some SHAP/XGBoost
        # backends return a single (n_features,)-shaped output rather than
        # one column per class in this case, since only one logit exists
        # internally. The same magnitude applies to both classes (SHAP
        # values for a binary problem are symmetric -- pushing toward one
        # class is equivalent to pushing away from the other), so build a
        # 2-column frame by duplicating rather than crashing on the shape
        # mismatch. This is common in small smoke-test runs (e.g.
        # `--categories web malware`, which leaves Stage 2 with exactly 2
        # classes: the one remaining attack category plus "unknown"), not
        # just an edge case.
        df = pd.DataFrame({cls: mean_abs for cls in clf.classes_}, index=feature_names)
    else:
        df = pd.DataFrame(mean_abs, index=feature_names, columns=clf.classes_)
    return df.sort_values(by=list(df.columns), ascending=False)
