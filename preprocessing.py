from typing import Tuple, List
import pandas as pd
from sklearn.preprocessing import StandardScaler

NUMERIC_FEATURES: List[str] = [
    "packet_rate",
    "byte_rate",
    "duration",
    "src_port",
    "dst_port",
    "flag_syn",
    "flag_fin"
]

CATEGORICAL_FEATURES: List[str] = [
    "protocol"
]

def preprocess_features(
    X_train: pd.DataFrame, X_val: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Apply preprocessing: one-hot encode protocol + scale numeric features."""
    # One-hot encode categorical features
    train_cat = pd.get_dummies(X_train[CATEGORICAL_FEATURES], drop_first=True)
    val_cat = pd.get_dummies(X_val[CATEGORICAL_FEATURES], drop_first=True)

    # Align columns
    train_cat, val_cat = train_cat.align(val_cat, join="left", axis=1)
    val_cat = val_cat.fillna(0)

    # Numeric
    train_num = X_train[NUMERIC_FEATURES].copy()
    val_num = X_val[NUMERIC_FEATURES].copy()

    scaler = StandardScaler()
    train_num_scaled = scaler.fit_transform(train_num)
    val_num_scaled = scaler.transform(val_num)

    train_num_df = pd.DataFrame(train_num_scaled, columns=NUMERIC_FEATURES, index=X_train.index)
    val_num_df = pd.DataFrame(val_num_scaled, columns=NUMERIC_FEATURES, index=X_val.index)

    X_train_proc = pd.concat([train_num_df, train_cat], axis=1)
    X_val_proc = pd.concat([val_num_df, val_cat], axis=1)

    return X_train_proc, X_val_proc, scaler
