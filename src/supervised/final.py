"""Sélection finale sur `day1_B`, sauvegarde et vérification du rechargement (Étape 9)."""

from pathlib import Path

import joblib
import numpy as np


def select_final(table_B):
    """Plus petite perte financière d'abord, puis plus grand PR-AUC en cas d'égalité."""
    ranked = table_B.sort_values(["financial_loss", "pr_auc"], ascending=[True, False])
    return str(ranked.iloc[0]["model"])


def save_and_check(model, sample, path):
    """Sauvegarde, recharge et vérifie que les probabilités sont identiques."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    before = model.predict_proba(sample)[:, 1]
    joblib.dump(model, path)
    after = joblib.load(path).predict_proba(sample)[:, 1]
    assert np.allclose(before, after), "Reloaded model gives different probabilities"
    print("OK: saved and reloaded probabilities match ->", path)
