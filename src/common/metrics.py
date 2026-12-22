import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .cost import C_FP_BASE, financial_cost


def evaluate(name, y_true, y_pred, y_score, amount, c_fp=C_FP_BASE, train_time=np.nan):
    """Fonction d'évaluation unique pour comparer tous les modèles équitablement."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "model": name,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, y_score),
        "roc_auc": roc_auc_score(y_true, y_score),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "financial_loss": financial_cost(y_true, y_pred, amount, c_fp),
        "train_time_s": train_time,
    }
