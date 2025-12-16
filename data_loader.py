from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

def load_dataset(csv_path: str | Path = "data/network_traffic_sample.csv") -> pd.DataFrame:
    """Load the network traffic dataset into a pandas DataFrame."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}.")
    df = pd.read_csv(csv_path)
    return df

def train_val_split(df: pd.DataFrame, target_col: str = "is_malicious", test_size: float = 0.3, seed: int = 42
                    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split the DataFrame into train/validation sets."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    return X_train, X_val, y_train, y_val
