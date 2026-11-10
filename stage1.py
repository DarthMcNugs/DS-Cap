"""Stage 1: parallel unsupervised screener.

Isolation Forest + LSTM Autoencoder + DeepAnT (1D-CNN), all trained
benign-only, combined via a high-recall OR-rule. Stage 1's only job is to
make sure nothing genuinely anomalous slips through un-flagged -- it
deliberately trades precision for recall, leaving precision to Stage 2 and
the zero-day override trap.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest

from .config import CascadeConfig
from .logging_setup import DEVICE, logger


class LSTMAutoencoder(nn.Module):
    """LSTM Autoencoder for sequence reconstruction-based anomaly detection.

    Trained on benign-only sequences. At inference, a window's anomaly
    score is its reconstruction error (MSE between input and output
    sequence) -- windows the model can't reconstruct well are ones whose
    temporal pattern doesn't resemble anything seen in benign training data.
    Tuned to catch gradual/slow-building deviations, since it summarizes
    the whole sequence rather than focusing on any single transition.

    Attributes:
        encoder: LSTM compressing the input sequence into a latent vector.
        decoder: LSTM reconstructing the full sequence from that latent vector.
        output_layer: Linear projection back to the original feature dimension.
    """

    def __init__(self, n_features: int, hidden_dim: int = 64, latent_dim: int = 16, n_layers: int = 1):
        super().__init__()
        self.n_features = n_features
        self.encoder = nn.LSTM(n_features, hidden_dim, n_layers, batch_first=True)
        self.to_latent = nn.Linear(hidden_dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, hidden_dim)
        self.decoder = nn.LSTM(hidden_dim, hidden_dim, n_layers, batch_first=True)
        self.output_layer = nn.Linear(hidden_dim, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstructs the input sequence.

        Args:
            x: Tensor of shape (batch, seq_len, n_features).

        Returns:
            Reconstructed tensor of the same shape.
        """
        _, (h_n, _) = self.encoder(x)
        latent = self.to_latent(h_n[-1])
        hidden = self.from_latent(latent).unsqueeze(1).repeat(1, x.size(1), 1)
        decoded, _ = self.decoder(hidden)
        return self.output_layer(decoded)


class DeepAnT(nn.Module):
    """1D-CNN time-series predictor (DeepAnT-style) for anomaly detection.

    Rather than reconstructing the input, DeepAnT *predicts* the next
    window's feature vector from the preceding sequence. The anomaly score
    is the prediction error: large error means the immediate future didn't
    unfold the way normal (benign-trained) dynamics would predict --
    catching abrupt regime shifts (e.g. a flood suddenly starting) that a
    reconstruction-only model can sometimes smooth over.

    Attributes:
        conv1, conv2: 1D convolutional feature extractors over the time axis.
        predictor: Fully-connected head mapping extracted features to a
            single predicted next-step feature vector.
    """

    def __init__(self, n_features: int, seq_len: int, n_filters: int = 32, kernel_size: int = 3):
        super().__init__()
        self.conv1 = nn.Conv1d(n_features, n_filters, kernel_size, padding=kernel_size // 2)
        self.conv2 = nn.Conv1d(n_filters, n_filters, kernel_size, padding=kernel_size // 2)
        self.pool = nn.MaxPool1d(2)
        self.relu = nn.ReLU()
        flat_dim = n_filters * (seq_len // 2)
        self.predictor = nn.Sequential(
            nn.Linear(flat_dim, 64), nn.ReLU(), nn.Linear(64, n_features)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predicts the next feature vector following the input sequence.

        Args:
            x: Tensor of shape (batch, seq_len, n_features).

        Returns:
            Predicted next-step tensor of shape (batch, n_features).
        """
        x = x.transpose(1, 2)  # -> (batch, n_features, seq_len) for Conv1d
        x = self.relu(self.conv1(x))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.flatten(start_dim=1)
        return self.predictor(x)


def _train_torch_model(
    model: nn.Module, sequences: np.ndarray, epochs: int, lr: float, mode: str, batch_size: int = 256
) -> nn.Module:
    """Shared training loop for LSTM-AE (mode='reconstruct') and DeepAnT (mode='predict').

    Args:
        model: The nn.Module to train (LSTMAutoencoder or DeepAnT).
        sequences: Array (n, seq_len, n_features) of benign-only training sequences.
        epochs: Number of training epochs.
        lr: Adam learning rate.
        mode: 'reconstruct' trains the model to reproduce the full input
            sequence; 'predict' trains it to predict the last timestep from
            the preceding ones (DeepAnT-style next-step prediction).
        batch_size: Mini-batch size.

    Returns:
        The trained model, moved to DEVICE and set to eval mode.

    Raises:
        RuntimeError: If training diverges (loss becomes NaN).
    """
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    if mode == "predict":
        X = torch.tensor(sequences[:, :-1, :], dtype=torch.float32)
        y = torch.tensor(sequences[:, -1, :], dtype=torch.float32)
    else:
        X = torch.tensor(sequences, dtype=torch.float32)
        y = X.clone()

    dataset = torch.utils.data.TensorDataset(X, y)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    try:
        for epoch in range(epochs):
            epoch_loss = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                optimizer.zero_grad()
                out = model(xb)
                loss = criterion(out, yb)
                if torch.isnan(loss):
                    raise RuntimeError("Training loss became NaN -- check input scaling / learning rate.")
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * xb.size(0)
            if (epoch + 1) % max(1, epochs // 5) == 0 or epoch == 0:
                logger.info(f"  [{model.__class__.__name__}] epoch {epoch+1}/{epochs} "
                            f"loss={epoch_loss/len(dataset):.5f}")
    except Exception:
        logger.exception(f"Training failed for {model.__class__.__name__}.")
        raise

    model.eval()
    return model


class ParallelScreener:
    """Stage 1: orchestrates Isolation Forest, LSTM-AE, and DeepAnT under an OR-rule.

    All three models are fit on benign-only data (Isolation Forest on flat
    feature rows; LSTM-AE and DeepAnT on benign sequences). Each model's
    anomaly threshold is the `stage1_percentile`-th percentile of its own
    score distribution *on the benign training data itself* -- this makes
    each model flag roughly the same proportion of its own training data as
    "extreme," giving comparable false-positive budgets across three very
    different scoring mechanisms.

    A window is passed to Stage 2 if ANY of the three models flags it
    (logical OR / union). This deliberately trades precision for recall:
    Stage 1's only job is to make sure nothing genuinely anomalous slips
    through un-flagged; Stage 2 and the override trap handle precision.

    Attributes:
        config: CascadeConfig.
        iso_forest: Fitted sklearn IsolationForest.
        lstm_ae: Fitted LSTMAutoencoder.
        deepant: Fitted DeepAnT.
        thresholds: Dict of per-model anomaly-score thresholds.
    """

    def __init__(self, config: CascadeConfig):
        self.config = config
        self.iso_forest: IsolationForest | None = None
        self.lstm_ae: LSTMAutoencoder | None = None
        self.deepant: DeepAnT | None = None
        self.thresholds: dict[str, float] = {}

    def fit(self, X_flat: np.ndarray, X_seq: np.ndarray, epochs: int = 15) -> None:
        """Fits all three Stage 1 models on benign-only data.

        Args:
            X_flat: (n_rows, n_features) scaled benign feature matrix for
                Isolation Forest.
            X_seq: (n_sequences, seq_len, n_features) scaled benign
                sequences for LSTM-AE / DeepAnT.
            epochs: Training epochs for each PyTorch model.
        """
        logger.info("Fitting Isolation Forest...")
        self.iso_forest = IsolationForest(
            contamination=self.config.if_contamination, random_state=self.config.random_state, n_jobs=-1
        ).fit(X_flat)
        if_scores = -self.iso_forest.score_samples(X_flat)  # higher = more anomalous
        self.thresholds["isolation_forest"] = np.percentile(if_scores, self.config.stage1_percentile)

        logger.info("Fitting LSTM Autoencoder...")
        self.lstm_ae = LSTMAutoencoder(n_features=X_seq.shape[2])
        self.lstm_ae = _train_torch_model(self.lstm_ae, X_seq, epochs, lr=1e-3, mode="reconstruct")
        ae_errors = self._reconstruction_error(self.lstm_ae, X_seq)
        self.thresholds["lstm_ae"] = np.percentile(ae_errors, self.config.stage1_percentile)

        logger.info("Fitting DeepAnT...")
        self.deepant = DeepAnT(n_features=X_seq.shape[2], seq_len=self.config.seq_len - 1)
        self.deepant = _train_torch_model(self.deepant, X_seq, epochs, lr=1e-3, mode="predict")
        pred_errors = self._prediction_error(self.deepant, X_seq)
        self.thresholds["deepant"] = np.percentile(pred_errors, self.config.stage1_percentile)

        logger.info(f"Stage 1 thresholds (p{self.config.stage1_percentile}): {self.thresholds}")

    def calibrate_thresholds(self, X_flat: np.ndarray, X_seq: np.ndarray) -> None:
        """Re-sets the three anomaly thresholds from held-out BENIGN data.

        Thresholds from `fit` are percentiles of scores on the very data the
        models were trained on, which is optimistic: unseen benign traffic
        scores higher, so the realised flag rate exceeds the target. Calling
        this with session-disjoint validation benign windows (scaled the same
        way as the training data) makes the flag rate on unseen benign
        traffic match `stage1_percentile`.
        """
        if self.iso_forest is None:
            raise RuntimeError("ParallelScreener not fit yet -- call fit() first.")
        q = self.config.stage1_percentile
        old = dict(self.thresholds)
        self.thresholds["isolation_forest"] = np.percentile(-self.iso_forest.score_samples(X_flat), q)
        self.thresholds["lstm_ae"] = np.percentile(self._reconstruction_error(self.lstm_ae, X_seq), q)
        self.thresholds["deepant"] = np.percentile(self._prediction_error(self.deepant, X_seq), q)
        logger.info(f"Stage 1 thresholds recalibrated on {len(X_flat):,} validation benign windows "
                    f"(p{q}): {old} -> {self.thresholds}")

    @staticmethod
    def _reconstruction_error(model: LSTMAutoencoder, X_seq: np.ndarray, batch_size: int = 4096) -> np.ndarray:
        """Per-sequence mean-squared reconstruction error, computed in
        batches to avoid allocating memory for the entire input at once --
        a single unbatched forward pass over a large sequence array (e.g.
        millions of sequences) can request a single allocation of several
        GB, which fails even when total available memory would be enough
        if the work were chunked.
        """
        errors = []
        with torch.no_grad():
            for start in range(0, len(X_seq), batch_size):
                xb = torch.tensor(X_seq[start:start + batch_size], dtype=torch.float32).to(DEVICE)
                recon = model(xb)
                err = ((recon - xb) ** 2).mean(dim=(1, 2)).cpu().numpy()
                errors.append(err)
        return np.concatenate(errors)

    @staticmethod
    def _prediction_error(model: DeepAnT, X_seq: np.ndarray, batch_size: int = 4096) -> np.ndarray:
        """Per-sequence squared error between DeepAnT's predicted and
        actual next step, computed in batches (see _reconstruction_error
        docstring for why)."""
        errors = []
        with torch.no_grad():
            for start in range(0, len(X_seq), batch_size):
                xb = torch.tensor(X_seq[start:start + batch_size, :-1, :], dtype=torch.float32).to(DEVICE)
                yb = torch.tensor(X_seq[start:start + batch_size, -1, :], dtype=torch.float32).to(DEVICE)
                pred = model(xb)
                err = ((pred - yb) ** 2).mean(dim=1).cpu().numpy()
                errors.append(err)
        return np.concatenate(errors)

    def score(self, X_flat: np.ndarray, X_seq: np.ndarray) -> pd.DataFrame:
        """Scores new data with all three models and applies the OR-rule.

        Note: X_flat and X_seq must correspond row-for-row / sequence-for-
        sequence to the same underlying windows (caller's responsibility --
        typically X_flat is the last row of each sequence in X_seq).

        Args:
            X_flat: (n, n_features) scaled feature matrix.
            X_seq: (n, seq_len, n_features) scaled sequences, same n as X_flat.

        Returns:
            DataFrame with per-model scores, per-model flags, and the
            combined `stage1_flag` (logical OR across all three).

        Raises:
            RuntimeError: If called before `fit`.
        """
        if self.iso_forest is None:
            raise RuntimeError("ParallelScreener not fit yet -- call fit() first.")

        if_scores = -self.iso_forest.score_samples(X_flat)
        ae_scores = self._reconstruction_error(self.lstm_ae, X_seq)
        dt_scores = self._prediction_error(self.deepant, X_seq)

        result = pd.DataFrame({
            "isolation_forest_score": if_scores,
            "lstm_ae_score": ae_scores,
            "deepant_score": dt_scores,
        })
        result["flag_if"] = result["isolation_forest_score"] > self.thresholds["isolation_forest"]
        result["flag_ae"] = result["lstm_ae_score"] > self.thresholds["lstm_ae"]
        result["flag_deepant"] = result["deepant_score"] > self.thresholds["deepant"]
        # OR-rule: union of all three flags. High recall by construction --
        # any one model's suspicion is enough to escalate to Stage 2.
        result["stage1_flag"] = result["flag_if"] | result["flag_ae"] | result["flag_deepant"]

        flagged_pct = result["stage1_flag"].mean() * 100
        logger.info(f"Stage 1 flagged {result['stage1_flag'].sum():,} / {len(result):,} "
                    f"windows ({flagged_pct:.1f}%) for Stage 2.")
        return result
