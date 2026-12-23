"""Optimisation du seuil métier, analyse de sensibilité sur `c_fp` et niveau de risque (Étape 8)."""

import numpy as np
import pandas as pd

from ..common.cost import C_FP_BASE, financial_cost

# Seuils fins dans la zone des petites probabilités + reste de l'intervalle + 1.01 (= aucune alerte)
GRID = np.unique(np.concatenate([np.logspace(-4, -1, 60), np.linspace(0.1, 0.99, 90), [1.01]]))


def sweep(y, p, amount, c_fp=C_FP_BASE, grid=GRID):
    """Calcule le coût financier et le nombre d'alertes pour chaque seuil de la grille."""
    y, p, amount = map(np.asarray, (y, p, amount))
    rows = []
    for t in grid:
        pred = (p >= t).astype(int)
        rows.append(
            {
                "threshold": float(t),
                "cost": financial_cost(y, pred, amount, c_fp),
                "alerts": int(pred.sum()),
            }
        )
    return pd.DataFrame(rows)


def best_threshold(y, p, amount, c_fp=C_FP_BASE):
    """Retourne `(seuil_optimal, cout_minimal)`."""
    s = sweep(y, p, amount, c_fp)
    row = s.loc[s["cost"].idxmin()]
    return float(row["threshold"]), float(row["cost"])


def sensitivity(y, p, amount, values=(1, 5, 10, 25)):
    """Teste la sensibilité du seuil optimal et du coût à l'hypothèse `c_fp`."""
    rows = []
    for c in values:
        t, cost = best_threshold(y, p, amount, c)
        rows.append({"c_fp": c, "best_threshold": t, "cost": cost})
    return pd.DataFrame(rows)


def risk_level(p, t):
    """High si `p >= t` ; Medium si `t/2 <= p < t` ; sinon Low (convention d'affichage)."""
    p = np.asarray(p)
    return np.where(p >= t, "High", np.where(p >= t / 2, "Medium", "Low"))
