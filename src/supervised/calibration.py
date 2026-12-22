"""Calibration des probabilités prédites (Étape 7).

Permet de comparer `raw`, `sigmoid` (Platt scaling) et `isotonic` honnêtement :
- Ajustement des calibrateurs sur `B1` (première moitié chronologique de `day1_B`).
- Comparaison (Brier score, Brier / constant, PR-AUC, reliability curves) sur `B2` (seconde moitié).
- Réajustement du calibrateur retenu sur `day1_B` entier pour alimenter l'étape 8.
"""

import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss

try:
    from sklearn.frozen import FrozenEstimator  # scikit-learn >= 1.6

    CALIBRATION_API = "FrozenEstimator"

    def make_calibrator(model, method):
        """Construit un calibrateur pour un estimateur déjà entraîné."""
        return CalibratedClassifierCV(FrozenEstimator(model), method=method)

except ImportError:  # pragma: no cover - fallback pour anciens scikit-learn
    CALIBRATION_API = 'cv="prefit"'

    def make_calibrator(model, method):
        """Construit un calibrateur (fallback `cv='prefit'`)."""
        return CalibratedClassifierCV(model, method=method, cv="prefit")


def split_calibration_blocks(day1_B):
    """Découpe `day1_B` (trié chronologiquement) en deux moitiés `B1` et `B2`."""
    mid = len(day1_B) // 2
    return day1_B.iloc[:mid].copy(), day1_B.iloc[mid:].copy()


def _get_score(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def evaluate_calibrations(fitted, B1, B2, features, target="Class", methods=("sigmoid", "isotonic")):
    """Compare raw / sigmoid / isotonic sur `B2` après ajustement sur `B1`.

    Retourne `(cal_table, curves, prev_B2, brier_const)`.
    """
    XB1, yB1 = B1[features], B1[target]
    XB2, yB2 = B2[features], B2[target]
    prev_B2 = float(yB2.mean())
    brier_const = prev_B2 * (1.0 - prev_B2)

    rows = []
    curves = {}
    for name, model in fitted.items():
        out = {"raw": _get_score(model, XB2)}
        for method in methods:
            cal = make_calibrator(model, method).fit(XB1, yB1)
            out[method] = cal.predict_proba(XB2)[:, 1]

        for label, preds in out.items():
            # Un modèle sans predict_proba (ex. SVM brut) n'a pas de Brier score défini pour "raw"
            has_prob = (label != "raw") or hasattr(model, "predict_proba")
            brier = float(brier_score_loss(yB2, preds)) if has_prob else np.nan
            rows.append(
                {
                    "model": name,
                    "calibration": label,
                    "brier": brier,
                    "brier_vs_const": (brier / brier_const) if has_prob else np.nan,
                    "pr_auc": float(average_precision_score(yB2, preds)),
                }
            )
        curves[name] = out

    cal_table = pd.DataFrame(rows).round(6)
    return cal_table, curves, prev_B2, brier_const


def choose_calibration_methods(cal_table, fitted, tie_tol=1e-6, manual_overrides=None):
    """Retient pour chaque modèle la méthode de calibration au meilleur Brier sur `B2`.

    - Compare `raw`, `sigmoid` et `isotonic` pour les modèles probabilistes (et impose une calibration
      pour les modèles sans `predict_proba`, ex. SVM).
    - En cas d'égalité / écart inférieur à `tie_tol`, préfère `sigmoid` (plus stable avec peu de fraudes).
    - Permet des surcharges manuelles documentées via `manual_overrides`.
    """
    cal_method = {}
    for name, model in fitted.items():
        sub = cal_table[cal_table["model"] == name].dropna(subset=["brier"]).copy()
        if not hasattr(model, "predict_proba"):
            sub = sub[sub["calibration"] != "raw"]
        sig_brier = float(sub.loc[sub["calibration"] == "sigmoid", "brier"].iloc[0])
        iso_brier = float(sub.loc[sub["calibration"] == "isotonic", "brier"].iloc[0])
        best_row = sub.sort_values("brier").iloc[0]
        if abs(sig_brier - iso_brier) <= tie_tol and best_row["calibration"] == "isotonic":
            cal_method[name] = "sigmoid"
        elif best_row["calibration"] == "raw":
            cal_method[name] = "none"
        else:
            cal_method[name] = str(best_row["calibration"])

    if manual_overrides:
        cal_method.update(manual_overrides)
    return cal_method


def fit_final_calibrators(fitted, cal_method, day1_B, features, target="Class"):
    """Réajuste le calibrateur retenu sur `day1_B` entier.

    Si `cal_method[name] == 'none'`, conserve le modèle brut (qui expose déjà `predict_proba`).
    """
    XB, yB = day1_B[features], day1_B[target]
    calibrated = {}
    for name, model in fitted.items():
        method = cal_method[name]
        if method == "none":
            calibrated[name] = model
        else:
            calibrated[name] = make_calibrator(model, method).fit(XB, yB)
    return calibrated


def get_sklearn_calibration_info():
    """Retourne la version de scikit-learn et l'API de calibration utilisée."""
    return {"scikit_learn_version": sklearn.__version__, "calibration_api": CALIBRATION_API}


def compute_reliability_points(y_true, y_prob, n_bins=6):
    """Calcule `(mean_pred_prob, fraction_of_positives)` par quantile."""
    frac, mean_p = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="quantile")
    return mean_p, frac
