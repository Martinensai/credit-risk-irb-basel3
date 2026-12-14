"""Central configuration and Basel III regulatory constants."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"

UCI_TAIWAN_URL = (
    "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
)

# Basel III IRB regulatory parameters
BASEL_CONFIDENCE_LEVEL = 0.999
BASEL_CAPITAL_MULTIPLIER = 12.5
BASEL_PD_FLOOR = 0.0003  # 3 bps minimum PD floor under Basel III
BASEL_LGD_FLOOR = 0.05   # 5% minimum LGD floor for unsecured exposures

# Credit Scorecard scaling (Base 600 at 50:1 odds, PDO = 20)
SCORECARD_BASE_SCORE = 600.0
SCORECARD_BASE_ODDS = 50.0
SCORECARD_PDO = 20.0

RANDOM_STATE = 42
