from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.neighbors import LocalOutlierFactor

@dataclass
class SupervisedModelResult:
    model: Any
    y_true: np.ndarray
    y_pred: np.ndarray
    y_proba: np.ndarray | None

@dataclass
class UnsupervisedModelResult:
    model: Any
    scores: np.ndarray
    predictions: np.ndarray  # -1 anomaly, 1 normal

def train_random_forest(
    X_train: pd.DataFrame, y_train: pd.Series,
    n_estimators: int = 200, random_state: int = 42
) -> RandomForestClassifier:
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        class_weight="balanced"
    )
    clf.fit(X_train, y_train)
    return clf

def evaluate_random_forest(
    model: RandomForestClassifier, X_val: pd.DataFrame, y_val: pd.Series
) -> SupervisedModelResult:
    y_pred = model.predict(X_val)
    try:
        y_proba = model.predict_proba(X_val)[:, 1]
    except Exception:
        y_proba = None
    return SupervisedModelResult(
        model=model,
        y_true=y_val.to_numpy(),
        y_pred=y_pred,
        y_proba=y_proba
    )

def train_isolation_forest(
    X: pd.DataFrame, contamination: float = 0.2, random_state: int = 42
) -> UnsupervisedModelResult:
    iso = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=random_state
    )
    iso.fit(X)
    scores = iso.decision_function(X)
    preds = iso.predict(X)  # -1 anomaly, 1 normal
    return UnsupervisedModelResult(model=iso, scores=scores, predictions=preds)

def train_lof(
    X: pd.DataFrame, contamination: float = 0.2, n_neighbors: int = 20
) -> UnsupervisedModelResult:
    lof = LocalOutlierFactor(
        n_neighbors=n_neighbors,
        contamination=contamination,
        novelty=False
    )
    preds = lof.fit_predict(X)
    scores = lof.negative_outlier_factor_
    return UnsupervisedModelResult(model=lof, scores=scores, predictions=preds)
