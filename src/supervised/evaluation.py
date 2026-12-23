"""Évaluation comparative sur `day1_B`, graphiques et verrou `day2` (Étape 6)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve

from ..common.config import FEATURES, TARGET
from ..common.cost import C_FP_BASE
from ..common.metrics import evaluate


def get_score(model, X):
    """Retourne la probabilité si disponible, sinon `decision_function` (SVM non calibré)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def default_thr(model):
    """Seuil provisoire : `0.5` pour une probabilité, `0.0` pour un score SVM."""
    return 0.5 if hasattr(model, "predict_proba") else 0.0


def evaluate_all(models, data, train_times=None, thresholds=None, c_fp=C_FP_BASE):
    """Évalue tous les modèles d'un dictionnaire avec la fonction unique `evaluate()`."""
    train_times = train_times or {}
    thresholds = thresholds or {}
    X, y, amount = data[FEATURES], data[TARGET], data["Amount"].values
    rows, scores = [], {}
    for name, m in models.items():
        s = get_score(m, X)
        scores[name] = s
        t = thresholds.get(name, default_thr(m))
        rows.append(
            evaluate(
                name,
                y,
                (s >= t).astype(int),
                s,
                amount,
                c_fp=c_fp,
                train_time=train_times.get(name, np.nan),
            )
        )
    return pd.DataFrame(rows), scores


def plot_curves(scores, y, path=None, show=True):
    """Trace les courbes Precision-Recall (principale) et ROC (supplémentaire)."""
    y = np.asarray(y)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for name, s in scores.items():
        p, r, _ = precision_recall_curve(y, s)
        ax[0].plot(r, p, label=name)
        fpr, tpr, _ = roc_curve(y, s)
        ax[1].plot(fpr, tpr, label=name)
    ax[0].axhline(y.mean(), ls="--", c="gray", label=f"prevalence={y.mean():.4f}")
    ax[0].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall Curves (Day 1-B)")
    ax[1].plot([0, 1], [0, 1], "--", c="gray")
    ax[1].set(xlabel="FPR", ylabel="TPR", title="ROC Curves (Supplementary)")
    ax[0].legend(fontsize=7)
    ax[1].legend(fontsize=7)
    plt.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def plot_confusions(models, scores, y, thresholds=None, path=None, show=True):
    """Trace les matrices de confusion sur une grille 2×4."""
    thresholds = thresholds or {}
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    axes = axes.ravel()
    for ax, (name, m) in zip(axes, models.items()):
        t = thresholds.get(name, default_thr(m))
        ConfusionMatrixDisplay.from_predictions(
            y, (scores[name] >= t).astype(int), ax=ax, colorbar=False
        )
        ax.set_title(name, fontsize=9)
    for ax in axes[len(models) :]:
        ax.axis("off")
    plt.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def final_day2_report(models, day2, thresholds, train_times=None, c_fp=C_FP_BASE, reports_dir="reports"):
    """À exécuter UNE SEULE FOIS. Un fichier verrou `DAY2_USED.lock` bloque toute 2e exécution."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    lock = reports_dir / "DAY2_USED.lock"
    if lock.exists():
        raise RuntimeError("Day 2 already used. No going back.")
    table, _ = evaluate_all(models, day2, train_times, thresholds, c_fp)
    table.to_csv(reports_dir / "day2_final.csv", index=False)
    lock.write_text("Day 2 already evaluated. Do not re-run.", encoding="utf-8")
    return table
