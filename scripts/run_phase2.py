import sys
import os
import json


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from src.llm.preprocessing_decision import decide_preprocessing

METADATA_PATH = "outputs/metadata/dataset_profile.json"
OUTPUT_PATH = "outputs/decisions/preprocessing_decision.json"

def main():
    print("========== PHASE 2 STARTED ==========")

    if not os.path.exists(METADATA_PATH):
        raise FileNotFoundError("Phase-1 metadata not found. Run Phase-1 first.")

    with open(METADATA_PATH, "r") as f:
        metadata = json.load(f)

    decision = decide_preprocessing(metadata)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(decision, f, indent=4)

    print("[INFO] Preprocessing decisions generated.")
    print(f"[INFO] Saved to {OUTPUT_PATH}")
    print("========== PHASE 2 COMPLETED ==========")

if __name__ == "__main__":
    main()
