import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def cfg():
    from src.utils.config import load_config
    c = load_config()
    c["data"]["n_rows"] = 20000
    c["xgb"]["n_estimators"] = 60
    c["dragonnet"]["epochs"] = 6
    return c


@pytest.fixture(scope="session")
def small_data(cfg):
    from src.data.ghost_ad_generator import generate_dataset, split_dataset
    df = generate_dataset(20000, 0.85, cfg["data"]["quadrant_mix"], 7)
    return df, split_dataset(df, cfg["data"]["splits"], 7)
