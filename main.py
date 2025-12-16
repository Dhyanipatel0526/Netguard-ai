"""Entry point for the Network Anomaly Detection ML project."""

from src.utils import set_seed
from src.data_loader import load_dataset, train_val_split
from src.preprocessing import preprocess_features
from src.models import (
    train_random_forest,
    evaluate_random_forest,
    train_isolation_forest,
    train_lof,
)
from src.evaluate import summarize_supervised, summarize_unsupervised

def main():
    print("=== Network Anomaly Detection using Machine Learning ===")
    set_seed(42)

    # Load data
    df = load_dataset()
    print(f"Loaded dataset with shape: {df.shape}")
    print(df.head())

    # Train/val split for supervised model
    X_train, X_val, y_train, y_val = train_val_split(df, target_col="is_malicious")
    X_train_proc, X_val_proc, scaler = preprocess_features(X_train, X_val)

    # Supervised model: RandomForest
    print("\nTraining RandomForest classifier (supervised baseline)...")
    rf = train_random_forest(X_train_proc, y_train)
    rf_result = evaluate_random_forest(rf, X_val_proc, y_val)
    print(summarize_supervised(rf_result))

    # Unsupervised model: IsolationForest (on full dataset features)
    print("\nTraining IsolationForest (unsupervised anomaly detector)...")
    # Reuse the scaler on all data for unsupervised training
    X_all = df.drop(columns=["is_malicious"])
    from src.preprocessing import NUMERIC_FEATURES, CATEGORICAL_FEATURES
    import pandas as pd
    cat = pd.get_dummies(X_all[CATEGORICAL_FEATURES], drop_first=True)
    cat, _ = cat.align(cat, join="left", axis=1)
    num = X_all[NUMERIC_FEATURES].copy()
    num_scaled = scaler.transform(num)
    num_df = pd.DataFrame(num_scaled, columns=NUMERIC_FEATURES, index=X_all.index)
    X_all_proc = pd.concat([num_df, cat], axis=1)

    iso_result = train_isolation_forest(X_all_proc, contamination=0.25)
    print(summarize_unsupervised(iso_result, y_true=df["is_malicious"].to_numpy()))

    # Unsupervised model: LocalOutlierFactor
    print("\nTraining LocalOutlierFactor (unsupervised anomaly detector)...")
    lof_result = train_lof(X_all_proc, contamination=0.25)
    print(summarize_unsupervised(lof_result, y_true=df["is_malicious"].to_numpy()))

    print("\n=== Done. You can now open the notebook for deeper EDA and visualization. ===")

if __name__ == "__main__":
    main()
