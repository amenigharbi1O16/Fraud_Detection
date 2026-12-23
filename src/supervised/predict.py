"""Wrapper de prédiction prêt pour l'application de Member 3 (Étape 10)."""

from pathlib import Path

import joblib
import pandas as pd

from ..common.config import FEATURES
from .threshold import risk_level

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "best_model.joblib"
_model = None  # cache : le modèle est chargé une seule fois


def load_model(path=MODEL_PATH):
    """Charge et met en cache le pipeline final."""
    global _model
    if _model is None:
        _model = joblib.load(path)
    return _model


def predict_transaction(df, threshold, model=None):
    """Entrée : DataFrame avec `Time`, `V1`..`V28`, `Amount`.

    Note : `Time` reste requis en entrée même si le pipeline le supprime lui-même.
    Sortie : DataFrame avec `fraud_probability`, `prediction`, `risk_level`.
    """
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if model is None:
        model = load_model()
    p = model.predict_proba(df[FEATURES])[:, 1]
    return pd.DataFrame(
        {
            "fraud_probability": p,
            "prediction": (p >= threshold).astype(int),
            "risk_level": risk_level(p, threshold),
        },
        index=df.index,
    )
