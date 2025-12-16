from typing import Tuple

import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

from .models import SupervisedModelResult, UnsupervisedModelResult

def summarize_supervised(result: SupervisedModelResult) -> str:
    acc = accuracy_score(result.y_true, result.y_pred)
    prec = precision_score(result.y_true, result.y_pred)
    rec = recall_score(result.y_true, result.y_pred)
    f1 = f1_score(result.y_true, result.y_pred)

    report = classification_report(result.y_true, result.y_pred, digits=3)

    summary = [
        "=== RandomForest Supervised Evaluation ===",
        f"Accuracy : {acc:.3f}",
        f"Precision: {prec:.3f}",
        f"Recall   : {rec:.3f}",
        f"F1-score : {f1:.3f}",
        "",
        "Classification report:",
        report
    ]
    return "\n".join(summary)

def summarize_unsupervised(
    result: UnsupervisedModelResult,
    y_true: np.ndarray | None = None
) -> str:
    lines = ["=== Unsupervised Anomaly Detection Summary ==="]
    unique, counts = np.unique(result.predictions, return_counts=True)
    lines.append("Predictions distribution (1=normal, -1=anomaly):")
    for u, c in zip(unique, counts):
        lines.append(f"  {u}: {c}")

    if y_true is not None:
        # Map: anomalies (-1) -> 1, normal (1) -> 0
        pred_binary = (result.predictions == -1).astype(int)
        acc = accuracy_score(y_true, pred_binary)
        prec = precision_score(y_true, pred_binary)
        rec = recall_score(y_true, pred_binary)
        f1 = f1_score(y_true, pred_binary)
        lines.append("")
        lines.append("Against ground truth (1=malicious, 0=benign):")
        lines.append(f"Accuracy : {acc:.3f}")
        lines.append(f"Precision: {prec:.3f}")
        lines.append(f"Recall   : {rec:.3f}")
        lines.append(f"F1-score : {f1:.3f}")

    return "\n".join(lines)
