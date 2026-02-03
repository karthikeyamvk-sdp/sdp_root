import pandas as pd

def load_csv(path: str) -> pd.DataFrame:
    """
    Loads a CSV file into a pandas DataFrame.
    """
    try:
        df = pd.read_csv(path)
        print(f"[INFO] CSV loaded successfully: {path}")
        print(f"[INFO] Shape: {df.shape}")
        return df
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset not found at path: {path}")
    except Exception as e:
        raise RuntimeError(f"Error loading CSV: {e}")
