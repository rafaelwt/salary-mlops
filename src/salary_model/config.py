from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

RAW_TRAINING_SURVEY = RAW_DATA_DIR / "so-2024.csv"
RAW_PRODUCTION_SURVEY = RAW_DATA_DIR / "so-2025.csv"

REFERENCE_DATASET = PROCESSED_DATA_DIR / "reference_2024.csv"
PRODUCTION_DATASET = PROCESSED_DATA_DIR / "production_2025.csv"
DATASET_METADATA = PROCESSED_DATA_DIR / "metadata.json"

RANDOM_SEED = 42
TEST_SIZE = 0.2

EXPERIMENT_NAME = "salary-classifier"
REGISTERED_MODEL_NAME = "salary-classifier"
CHAMPION_ALIAS = "champion"
CHALLENGER_ALIAS = "challenger"
PRIMARY_METRIC = "accuracy"
TIEBREAK_METRIC = "roc_auc"
