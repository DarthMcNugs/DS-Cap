"""Stage 2: supervised classifier and the Zero-Day Residual Override Trap.

Stage2Classifier names which known attack category a Stage-1-flagged window
most resembles. ZeroDayOverrideTrap then decides whether to trust that
classification, using three independent statistical checks against each
class's training-time residual behavior.
"""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .config import CascadeConfig
from .logging_setup import _BOOSTER, logger

if _BOOSTER == "lightgbm":
    import lightgbm as lgb
else:
    import xgboost as xgb


class Stage2Classifier:
    """Supervised multiclass classifier over known attack categories (label2).

    Trained only on rows Stage 1 would flag (or, more simply during
    training, on all attack + a benign sample) with the zero-day holdout
    category entirely excluded, so it has genuinely never seen that
    category's traffic pattern. Its job is to name *which known* attack
    category a flagged window most resembles -- the override trap then
    decides whether to trust that name.

    Attributes:
        config: CascadeConfig.
        model: Fitted LightGBM (or XGBoost) multiclass classifier.
        classes_: Ordered list of class labels the model was trained on.
    """

    def __init__(self, config: CascadeConfig):
        self.config = config
        self.model = None
        self.classes_: list[str] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fits the Stage 2 multiclass classifier.

        Args:
            X: (n, n_features) scaled feature matrix (benign + all known
                attack categories, zero-day category excluded). May include
                the Stage 1 meta-feature columns appended at the end (see
                meta_features.py) -- the classifier doesn't need to know
                which columns are which, only that fit/predict see the
                same column layout.
            y: (n,) string labels (label2 values).

        Raises:
            ValueError: If fewer than 2 classes are present in y.
        """
        self.classes_ = sorted(np.unique(y).tolist())
        if len(self.classes_) < 2:
            raise ValueError("Stage 2 needs at least 2 classes to train a classifier.")

        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        y_idx = np.array([class_to_idx[label] for label in y])

        logger.info(f"Fitting Stage 2 classifier on {len(self.classes_)} classes: {self.classes_}")
        try:
            if _BOOSTER == "lightgbm":
                self.model = lgb.LGBMClassifier(
                    n_estimators=self.config.stage2_n_estimators,
                    learning_rate=self.config.stage2_learning_rate,
                    num_leaves=self.config.stage2_num_leaves,
                    objective=self.config.stage2_objective,
                    class_weight="balanced", random_state=self.config.random_state, verbosity=-1,
                )
                self.model.fit(X, y_idx)
            else:
                # XGBoost has no built-in class_weight="balanced" -- compute
                # equivalent per-sample weights manually so rare classes
                # (e.g. web, bruteforce) aren't ignored in favor of the
                # dominant dos/ddos/recon categories.
                class_counts = np.bincount(y_idx)
                class_weights = len(y_idx) / (len(self.classes_) * class_counts)
                sample_weight = class_weights[y_idx]

                self.model = xgb.XGBClassifier(
                    n_estimators=self.config.stage2_n_estimators,
                    learning_rate=self.config.stage2_learning_rate,
                    max_depth=self.config.stage2_max_depth,
                    random_state=self.config.random_state, eval_metric="mlogloss",
                )
                self.model.fit(X, y_idx, sample_weight=sample_weight)
        except Exception:
            logger.exception("Stage 2 classifier training failed.")
            raise

    def predict_proba(self, X: np.ndarray) -> pd.DataFrame:
        """Returns per-class probabilities plus the top predicted label and its confidence.

        Raises:
            RuntimeError: If called before `fit`.
        """
        if self.model is None:
            raise RuntimeError("Stage2Classifier not fit yet -- call fit() first.")
        proba = self.model.predict_proba(X)
        top_idx = proba.argmax(axis=1)
        return pd.DataFrame({
            "predicted_label": [self.classes_[i] for i in top_idx],
            "confidence": proba.max(axis=1),
        })


class ZeroDayOverrideTrap:
    """Statistically overrides Stage 2 classifications that don't actually fit.

    Combines THREE independent signals, any of which can trigger an
    override to "zero_day_candidate":

    (1) Low classifier confidence -- Stage 2's own max class probability
        below `min_class_confidence`.

    (2) KS distributional mismatch -- a batched two-sample KS test
        (statistic D, not p-value, since D is a genuine sample-size-
        independent effect size -- p-values were found to reject the null
        on almost every large batch regardless of true novelty) between
        the predicted class's reference residuals and the current batch.

        Mathematically, for two samples with empirical CDFs F1(x) and
        F2(x), the KS statistic is:

            D = sup_x | F1(x) - F2(x) |

        i.e. the largest vertical gap between the two empirical CDFs
        anywhere along the residual axis.

    (3) Zero-Day Separation (ZDS) Ratio -- adapted from Ullah et al.
        (2026), "Hybrid dual-head IDS... zero-day and imbalanced attack
        detection in IoT networks." Their original formulation compares
        mean anomaly scores between attack and normal traffic globally;
        here it's adapted to a class-conditional form:

            ZDS = E[residual | current batch] / E[residual | class c reference]

        A pure effect-size ratio, not a hypothesis test -- a ratio near
        1.0 means the current batch's residuals look like the same regime
        as class c's training-time reference; a ratio well above 1.0
        means the traffic Stage 2 called class c is systematically MORE
        anomalous than genuine class-c traffic ever was during training.

    Using KS and ZDS together checks for two different kinds of mismatch:
    KS asks "does the whole shape of this distribution look different,"
    ZDS asks "is the average magnitude meaningfully bigger" -- a batch
    could fail one without the other.

    Reference residual distributions are built ONLY from windows Stage 1
    itself would have flagged during training (not all training rows), so
    the comparison at evaluation time is "extreme-but-known" vs.
    "extreme-and-unlabeled," not "typical" vs. "extreme."

    Attributes:
        config: CascadeConfig.
        reference_residuals: Dict mapping class label -> array of Stage 1
            residual scores observed for that class during training,
            restricted to Stage-1-flagged windows only.
    """

    def __init__(self, config: CascadeConfig):
        self.config = config
        self.reference_residuals: dict[str, np.ndarray] = {}

    def fit_reference(self, labels: np.ndarray, residuals: np.ndarray) -> None:
        """Builds per-class reference residual distributions from training data.

        Args:
            labels: (n,) string class labels, aligned with residuals.
            residuals: (n,) Stage 1 combined anomaly score (e.g. lstm_ae_score)
                for the same rows, restricted to Stage-1-flagged windows.

        Raises:
            ValueError: If labels and residuals have mismatched lengths.
        """
        if len(labels) != len(residuals):
            raise ValueError("labels and residuals must be the same length.")
        for cls in np.unique(labels):
            self.reference_residuals[cls] = residuals[labels == cls]
        min_n = min(len(v) for v in self.reference_residuals.values())
        logger.info(f"Built KS/ZDS reference distributions for {len(self.reference_residuals)} classes "
                    f"(min n={min_n}).")
        if min_n < 50:
            logger.warning(f"Smallest KS/ZDS reference class has only {min_n} samples -- "
                            f"p-values/ratios for that class may be unreliable.")

    @staticmethod
    def _zds_ratio(reference: np.ndarray, current: np.ndarray) -> float:
        """Zero-Day Separation Ratio: E[residual|current] / E[residual|reference].

        A small epsilon guards against a near-zero reference mean producing
        an unstable/infinite ratio.
        """
        return float(current.mean() / (reference.mean() + 1e-8))

    def evaluate(self, predictions: pd.DataFrame, residuals: np.ndarray, batch_size: int = 200) -> pd.DataFrame:
        """Applies the override trap (confidence + KS + ZDS) to Stage 2 predictions.

        Residuals are evaluated in small sub-batches per predicted class
        (default 200 windows) so both the KS test's statistical power and
        the ZDS ratio's stability stay reasonable.

        Args:
            predictions: Output of Stage2Classifier.predict_proba.
            residuals: (n,) Stage 1 combined anomaly scores, same order as predictions.
            batch_size: Sub-batch size for each KS/ZDS comparison.

        Returns:
            predictions with `ks_statistic`, `zds_ratio`, `override_triggered`,
            `override_reason`, and `final_label` columns added.
        """
        out = predictions.copy()
        ks_stats = np.full(len(out), np.nan)
        zds_ratios = np.full(len(out), np.nan)

        for cls, ref in self.reference_residuals.items():
            mask = (out["predicted_label"] == cls).to_numpy()
            idx = np.where(mask)[0]
            if len(idx) == 0:
                continue
            for start in range(0, len(idx), batch_size):
                batch_idx = idx[start:start + batch_size]
                batch_residuals = residuals[batch_idx]

                stat, _ = ks_2samp(ref, batch_residuals)  # p-value discarded; D is the decision variable
                ks_stats[batch_idx] = stat

                ratio = self._zds_ratio(ref, batch_residuals)
                zds_ratios[batch_idx] = ratio

        out["ks_statistic"] = ks_stats
        out["zds_ratio"] = zds_ratios

        low_confidence = out["confidence"] < self.config.min_class_confidence
        ks_mismatch = out["ks_statistic"] > self.config.ks_d_threshold
        zds_mismatch = out["zds_ratio"] > self.config.zds_threshold

        out["override_triggered"] = (
            low_confidence | ks_mismatch.fillna(False) | zds_mismatch.fillna(False)
        )
        out["override_reason"] = [
            "+".join(filter(None, [
                "low_confidence" if lc else None,
                "ks_mismatch" if ks else None,
                "zds_mismatch" if zd else None,
            ])) or "none"
            for lc, ks, zd in zip(
                low_confidence, ks_mismatch.fillna(False), zds_mismatch.fillna(False)
            )
        ]
        out["final_label"] = np.where(
            out["override_triggered"], "zero_day_candidate", out["predicted_label"]
        )

        n_override = out["override_triggered"].sum()
        logger.info(f"Zero-day override trap fired on {n_override:,} / {len(out):,} "
                    f"predictions ({n_override/len(out)*100:.1f}%).")
        return out
