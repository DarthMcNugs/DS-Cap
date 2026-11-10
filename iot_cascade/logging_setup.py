"""Logging, device/backend detection, memory diagnostics, and seeding.

Import this module first, before anything else in the package -- every
other module logs through the `logger` defined here, and `DEVICE`/`_BOOSTER`
are read by stage1.py and stage2.py respectively.

Unlike the notebook version of this pipeline, a script process exits and
hands all memory back to the OS when it finishes -- so the long-lived-kernel
memory fragmentation that caused repeated crashes during notebook
development should no longer be an issue here. `log_memory()` is kept
anyway, since it's still useful for catching a genuine leak within a single
run (e.g. across folds in one process) rather than across repeated Jupyter
sessions.
"""

import logging
import os
import random
import warnings

import numpy as np
import psutil
import torch

# ---------------------------------------------------------------------------
# Logging setup -- every module in this package logs through this logger.
# ---------------------------------------------------------------------------
logger = logging.getLogger("iot_cascade")
logger.setLevel(logging.INFO)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s", "%H:%M:%S")
    )
    logger.addHandler(_handler)

    # Also log to a file so a crash doesn't lose the run's history the way
    # a dead Jupyter kernel used to. File handler is additive to the
    # console handler, not a replacement for it.
    _log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(_log_dir, exist_ok=True)
    _file_handler = logging.FileHandler(os.path.join(_log_dir, "iot_cascade.log"))
    _file_handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    )
    logger.addHandler(_file_handler)

warnings.filterwarnings("ignore", category=UserWarning)
# Quiets a repeating, harmless sklearn internal warning from IsolationForest's
# joblib parallelism -- see notebook history for why this is safe to ignore.
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.utils.parallel")

# ---------------------------------------------------------------------------
# Device and boosting backend detection
# ---------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

try:
    import lightgbm as lgb  # noqa: F401
    _BOOSTER = "lightgbm"
except ImportError:
    import xgboost as xgb  # noqa: F401
    _BOOSTER = "xgboost"

logger.info(f"Using device: {DEVICE} | boosting backend: {_BOOSTER}")


def log_memory(label: str) -> None:
    """Logs currently available system RAM, tagged with a stage label.

    Used to pinpoint which preprocessing/modeling step spikes memory
    usage. Less critical now that each script run gets a fresh process
    (no more cross-run accumulation from a long-lived notebook kernel),
    but still useful for catching genuine leaks within one run.

    Args:
        label: A short tag identifying which point in the pipeline this
            check corresponds to, e.g. "after add_session_cardinality".
    """
    logger.info(f"[{label}] Available RAM: {psutil.virtual_memory().available / 1e9:.1f} GB")


def set_all_seeds(seed: int) -> None:
    """Seeds every source of randomness in the pipeline for a given run.

    CascadeConfig.random_state alone only feeds sklearn's GroupShuffleSplit,
    IsolationForest, and the benign/stage2 subsampling calls -- it does NOT
    seed PyTorch, which otherwise lets the LSTM-AE/DeepAnT weight
    initialization and training vary independently of the configured seed.
    That was a real contributor to run-to-run instability observed during
    notebook development (e.g. the override trap's discrimination direction
    flipping between otherwise-identical runs). Call this before each
    seeded run, and again before each seed in a multi-seed rotation.

    Args:
        seed: The seed value to apply everywhere.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.info(f"All random seeds set to {seed}")
