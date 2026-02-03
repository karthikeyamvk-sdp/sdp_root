def validate_dataset(df, target_column: str):
    """
    Validates dataset before profiling.
    """
    if df.empty:
        raise ValueError("Dataset is empty.")

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")

    print("[INFO] Dataset validation passed.")
    print(f"[INFO] Target column: {target_column}")

    return True
