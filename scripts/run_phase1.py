import sys
import os
import json

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from src.core.loader import load_csv
from src.core.validator import validate_dataset
from src.core.profiler import profile_dataset

DATASET_PATH = "data/raw/dataset.csv"
TARGET_COLUMN = "target"   
OUTPUT_PATH = "outputs/metadata/dataset_profile.json"

def main():
    print("========== PHASE 1 STARTED ==========")

    df = load_csv(DATASET_PATH)
    validate_dataset(df, TARGET_COLUMN)

    metadata = profile_dataset(df, TARGET_COLUMN)

    with open(OUTPUT_PATH, "w") as f:
        json.dump(metadata, f, indent=4)

    print(f"[INFO] Metadata saved to {OUTPUT_PATH}")
    print("========== PHASE 1 COMPLETED ==========")

if __name__ == "__main__":
    main()
