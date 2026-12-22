"""Validation croisée temporelle (Étape 3).

Utilise `TimeSeriesSplit` exclusivement sur le jeu d'entraînement (Day 1) trié par `Time`
afin d'éviter toute fuite de données du futur vers le passé (data leakage temporel).
"""

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit

from src.common.cost import C_FP_BASE
from src.common.metrics import evaluate


def make_time_cv(n_splits=5, gap=0):
    """Crée un splitter chronologique `TimeSeriesSplit`."""
    return TimeSeriesSplit(n_splits=n_splits, gap=gap)


def get_temporal_folds(X_train, n_splits=5, gap=0):
    """Matérialise la liste `(train_idx, val_idx)` sur `X_train` (supposé trié par `Time`)."""
    splitter = make_time_cv(n_splits=n_splits, gap=gap)
    return list(splitter.split(X_train))


def summarize_cv_folds(X_train, y_train, folds, time_col="Time"):
    """Vérifie et résume la taille, les fraudes et les bornes temporelles de chaque fold."""
    y_arr = np.asarray(y_train)
    t_arr = X_train[time_col].to_numpy()
    rows = []
    for i, (tr_idx, val_idx) in enumerate(folds, start=1):
        tr_frauds = int(y_arr[tr_idx].sum())
        val_frauds = int(y_arr[val_idx].sum())
        rows.append(
            {
                "fold": i,
                "train_size": len(tr_idx),
                "train_frauds": tr_frauds,
                "train_rate": y_arr[tr_idx].mean(),
                "val_size": len(val_idx),
                "val_frauds": val_frauds,
                "val_rate": y_arr[val_idx].mean(),
                "val_time_min": float(t_arr[val_idx].min()),
                "val_time_max": float(t_arr[val_idx].max()),
            }
        )
    df_folds = pd.DataFrame(rows)
    if (df_folds["val_frauds"] == 0).any():
        raise ValueError("Au moins un fold de validation ne contient aucune fraude.")
    return df_folds


def get_model_scores(estimator, X):
    """Retourne un score continu de fraude (`predict_proba[:, 1]` ou `decision_function`)."""
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)[:, 1]
    if hasattr(estimator, "decision_function"):
        return estimator.decision_function(X)
    raise AttributeError(f"{type(estimator).__name__} n'expose ni predict_proba ni decision_function.")


def cv_evaluate_model(name, pipeline, X_train, y_train, amount_train, folds, c_fp=C_FP_BASE):
    """Évalue un pipeline sur tous les folds temporels avec la fonction unique `evaluate()`.

    Retourne `(fold_results_df, summary_dict)`.
    Le seuil utilisé est le seuil par défaut du modèle (0.5 pour `predict_proba`, 0.0 pour `decision_function`),
    en attendant la calibration et l'optimisation du seuil métier aux étapes suivantes.
    """
    amount_arr = np.asarray(amount_train)
    fold_rows = []

    for fold_num, (tr_idx, val_idx) in enumerate(folds, start=1):
        est = clone(pipeline)
        X_tr, y_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
        X_va, y_va = X_train.iloc[val_idx], y_train.iloc[val_idx]
        amt_va = amount_arr[val_idx]

        t0 = time.perf_counter()
        est.fit(X_tr, y_tr)
        tt = time.perf_counter() - t0

        y_pred = est.predict(X_va)
        y_score = get_model_scores(est, X_va)

        row = evaluate(name, y_va, y_pred, y_score, amt_va, c_fp=c_fp, train_time=tt)
        row["fold"] = fold_num
        fold_rows.append(row)

    fold_df = pd.DataFrame(fold_rows)
    summary = {
        "model": name,
        "pr_auc_mean": fold_df["pr_auc"].mean(),
        "pr_auc_std": fold_df["pr_auc"].std(ddof=1),
        "roc_auc_mean": fold_df["roc_auc"].mean(),
        "roc_auc_std": fold_df["roc_auc"].std(ddof=1),
        "precision_mean": fold_df["precision"].mean(),
        "recall_mean": fold_df["recall"].mean(),
        "f1_mean": fold_df["f1"].mean(),
        "financial_loss_mean": fold_df["financial_loss"].mean(),
        "financial_loss_sum": fold_df["financial_loss"].sum(),
        "train_time_s_mean": fold_df["train_time_s"].mean(),
    }
    return fold_df, summary
