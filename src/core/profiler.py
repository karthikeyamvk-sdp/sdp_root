import pandas as pd

def profile_dataset(df: pd.DataFrame, target_column: str) -> dict:
    """
    Generates column-wise and dataset-level metadata.
    """
    profile = {}

    profile["num_rows"] = df.shape[0]
    profile["num_columns"] = df.shape[1]


    profile["columns"] = {}

    for col in df.columns:
        col_data = df[col]

        profile["columns"][col] = {
            "dtype": str(col_data.dtype),
            "missing_percent": round(col_data.isnull().mean() * 100, 2),
            "unique_values": int(col_data.nunique())
        }

    profile["categorical_features"] = df.select_dtypes(include=["object", "category"]).columns.tolist()
    profile["numerical_features"] = df.select_dtypes(exclude=["object", "category"]).columns.tolist()

    profile["target"] = {
        "name": target_column,
        "class_distribution": df[target_column]
        .value_counts(normalize=True)
        .round(3)
        .to_dict()
    }

    print("[INFO] Dataset profiling completed.")

    return profile
