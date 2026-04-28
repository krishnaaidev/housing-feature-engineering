from pathlib import Path

RAW_DATA_URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
RAW_DATA_PATH = DATA_DIR / "housing.csv"
ENGINEERED_DATA_PATH = DATA_DIR / "engineered_housing.csv"
TARGET_COL = "median_house_value"
RANDOM_STATE = 42