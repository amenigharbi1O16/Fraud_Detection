"""Calibration des probabilités prédites (`sigmoid` vs `isotonic`, Étape 7)."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.frozen import FrozenEstimator  # scikit-learn >= 1.6
from sklearn.metrics import average_precision_score, brier_score_loss

from ..common.config import FEATURES, TARGET


def make_calibrator(model, method):
    """Le modèle est gelé : seul le calibrateur apprend."""
    return CalibratedClassifierCV(FrozenEstimator(model), method=method)


def compare_calibration(models, day1_B):
    """B1 = 1re moitié chronologique de `day1_B` (fit), B2 = 2e moitié (comparaison)."""
    mid = len(day1_B) // 2
    B1, B2 = day1_B.iloc[:mid], day1_B.iloc[mid:]
    print(
        f"B1 : {len(B1)} lignes, {int(B1[TARGET].sum())} fraudes | "
        f"B2 : {len(B2)} lignes, {int(B2[TARGET].sum())} fraudes"
    )
    rows, probs = [], {}
    for name, m in models.items():
        out = {}
        if hasattr(m, "predict_proba"):  # le SVM brut n'a pas de probabilité
            out["none"] = m.predict_proba(B2[FEATURES])[:, 1]
        for method in ["sigmoid", "isotonic"]:
            cal = make_calibrator(m, method).fit(B1[FEATURES], B1[TARGET])
            out[method] = cal.predict_proba(B2[FEATURES])[:, 1]
        for k, p in out.items():
            rows.append(
                {
                    "model": name,
                    "method": k,
                    "brier": float(brier_score_loss(B2[TARGET], p)),
                    "pr_auc": float(average_precision_score(B2[TARGET], p)),
                }
            )
        probs[name] = out
    return pd.DataFrame(rows), probs, B2[TARGET].values


def calibrate_all(models, methods, day1_B):
    """Réajuste le calibrateur final sur TOUT `day1_B`. `methods[name]` : none | sigmoid | isotonic."""
    out = {}
    for name, m in models.items():
        if methods[name] == "none":
            out[name] = m
        else:
            out[name] = make_calibrator(m, methods[name]).fit(day1_B[FEATURES], day1_B[TARGET])
    return out


def plot_reliability(probs, y, name, n_bins=6, path=None, show=True):
    """Courbe de fiabilité par quantile (`n_bins` petit car peu de fraudes)."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for k, p in probs[name].items():
        frac, mean_p = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
        ax.plot(mean_p, frac, "o-", label=k)
    mx = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([0, mx], [0, mx], "--", c="gray", label="parfait")
    ax.set(
        xlabel="Probabilite predite",
        ylabel="Frequence observee de fraude",
        title=f"Reliability, {name} (courbe bruitee : peu de fraudes)",
    )
    ax.legend()
    plt.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
