"""Comparaison honnête des stratégies de gestion du déséquilibre (Étape 5)."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from ..common.config import FEATURES, TARGET
from .models import build_pipe

IMB_MODELS = ["LogisticRegression", "DecisionTree", "RandomForest", "XGBoost", "LightGBM"]
STRATEGIES = ["none", "class_weight", "smote"]


def cv_strategy(name, params, strategy, data, folds):
    """PR-AUC moyen et écart-type d'une stratégie sur les mêmes folds.

    `ratio` (légitimes / fraudes) est calculé strictement sur le train de chaque fold.
    """
    scores = []
    for tr, va in folds:
        y = data[TARGET].iloc[tr]
        ratio = (y == 0).sum() / max((y == 1).sum(), 1)
        pipe = build_pipe(name, params, strategy, ratio)
        pipe.fit(data[FEATURES].iloc[tr], y)
        p = pipe.predict_proba(data[FEATURES].iloc[va])[:, 1]
        scores.append(average_precision_score(data[TARGET].iloc[va], p))
    return float(np.mean(scores)), float(np.std(scores))


def compare(best_params, data, folds, models=IMB_MODELS):
    """Compare `none`, `class_weight` et `smote` pour les 5 modèles compatibles."""
    rows = []
    for name in models:
        for strategy in STRATEGIES:
            m, s = cv_strategy(name, best_params[name], strategy, data, folds)
            rows.append(
                {
                    "model": name,
                    "strategy": strategy,
                    "pr_auc_mean": m,
                    "pr_auc_std": s,
                }
            )
            print(f"{name:20s} {strategy:13s} {m:.4f} +/- {s:.4f}")
    return pd.DataFrame(rows)
