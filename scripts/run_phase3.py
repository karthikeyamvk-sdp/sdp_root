import sys
import os
import json
import numpy as np
import pandas as pd


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from src.ml.preprocessing_pipeline import build_preprocessing_pipeline


DATA_PATH = "data/raw/dataset.csv"
METADATA_PATH = "outputs/metadata/dataset_profile.json"
DECISION_PATH = "outputs/decisions/preprocessing_decision.json"
OUTPUT_PATH = "outputs/processed/X_processed.npy"


def main():
    print("========== PHASE 3 STARTED ==========")


    df = pd.read_csv(DATA_PATH)


    with open(METADATA_PATH, "r") as f:
        metadata = json.load(f)


    target_col = metadata["target"]["name"]


    if target_col in metadata.get("numerical_features", []):
        metadata["numerical_features"].remove(target_col)

    if target_col in metadata.get("categorical_features", []):
        metadata["categorical_features"].remove(target_col)


    with open(DECISION_PATH, "r") as f:
        decisions = json.load(f)

    X = df.drop(columns=[target_col])


    pipeline = build_preprocessing_pipeline(metadata, decisions)
    X_processed = pipeline.fit_transform(X)


    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    np.save(OUTPUT_PATH, X_processed)

    print("[INFO] Preprocessing applied successfully.")
    print("[INFO] Output shape:", X_processed.shape)
    print("[INFO] Saved to:", OUTPUT_PATH)
    print("========== PHASE 3 COMPLETED ==========")


if __name__ == "__main__":
    main()
