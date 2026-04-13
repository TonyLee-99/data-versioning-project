"""
config.py — Central configuration: paths, hyperparameters.
All other modules import from here.
"""
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent.parent
DATA_DIR      = BASE_DIR / "data"
RAW_DIR       = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
V1_DIR        = PROCESSED_DIR / "v1"
V2_DIR        = PROCESSED_DIR / "v2"
# Resolve raw data path: prefer data/raw/, fall back to project root
_candidates = [RAW_DIR / "athletes.csv", BASE_DIR / "athletes.csv"]
RAW_DATA = next((p for p in _candidates if p.exists()), _candidates[0])

REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"

# Ensure output dirs exist at import time
for _d in [V1_DIR, V2_DIR, FIGURES_DIR, METRICS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ── Data version paths ────────────────────────────────────────────────────────
VERSION_PATHS = {
    "v1": V1_DIR / "data.csv",
    "v2": V2_DIR / "data.csv",
}

# ── Model hyperparameters ────────────────────────────────────────────────────
SEED         = 42
TEST_SIZE    = 0.2
N_ESTIMATORS = 100

# ── DP hyperparameters ────────────────────────────────────────────────────────
DP_EPOCHS           = 20
DP_BATCH_SIZE       = 256
DP_LR               = 1e-3
DP_NOISE_MULTIPLIER = 1.1   # sigma: higher → more private, less accurate
DP_MAX_GRAD_NORM    = 1.0   # gradient clipping bound C
DP_TARGET_DELTA     = 1e-5  # delta for (epsilon, delta)-DP
MLP_HIDDEN1         = 128
MLP_HIDDEN2         = 64
