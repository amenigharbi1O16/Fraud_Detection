"""Définition, tuning et sauvegarde des modèles supervisés (Étape 4).

Stratégie anti-rework (tant que Member 1 n'a pas livré le preprocessing officiel) :
- Logistic Regression : recherche complète (rapide, livrable temporaire pour Member 3).
- RandomForest, XGBoost, LightGBM : smoke tests avec peu de configurations (`n_iter` petit).
- LinearSVC : smoke test linéaire rapide (un `SVC(kernel='rbf')` complet est trop coûteux sur ~145k lignes).
"""

import json
import time
from pathlib import Path

import imblearn
import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
import xgboost
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.common.config import DAY_BOUNDARY_S, FEATURES, SEED

from .preproc import make_preprocessor


def compute_scale_pos_weight(y_train):
    """Calcule le ratio légitimes / fraudes sur le train pour XGBoost."""
    y_arr = np.asarray(y_train)
    n_pos = int(y_arr.sum())
    n_neg = int(len(y_arr) - n_pos)
    if n_pos == 0:
        raise ValueError("Aucune fraude présente dans y_train.")
    return n_neg / n_pos


def build_base_models(random_state=42, scale_pos_weight=1.0):
    """Retourne un dictionnaire de modèles de base prêts à être encapsulés dans `make_pipeline()`."""
    return {
        "LogReg": LogisticRegression(
            alpha=1.0, l1_ratio=0.0, max_iter=1000, random_state=random_state
        ),
        "LogReg balanced": LogisticRegression(
            alpha=1.0, l1_ratio=0.0, class_weight="balanced", max_iter=1000, random_state=random_state
        ),
        "LinearSVC balanced": LinearSVC(
            C=1.0, class_weight="balanced", max_iter=2000, random_state=random_state
        ),
        "RandomForest balanced_sub": RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        ),
        "XGBoost spw": XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            tree_method="hist",
            random_state=random_state,
            n_jobs=-1,
        ),
        "LightGBM balanced": LGBMClassifier(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        ),
    }


def get_logreg_param_grid():
    """Grille complète (rapide) pour LogisticRegression (API scikit-learn 1.10 : `alpha` et `l1_ratio`)."""
    return {
        "clf__alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
        "clf__class_weight": [None, "balanced"],
        "clf__l1_ratio": [0.0],
    }


def get_quick_param_distributions(scale_pos_weight=1.0):
    """Petits espaces de recherche (SMOKE TESTS UNIQUEMENT avant preprocessing officiel Member 1)."""
    return {
        "RandomForest": {
            "clf__n_estimators": [100, 150],
            "clf__max_depth": [8, 12, None],
            "clf__min_samples_leaf": [1, 3, 5],
            "clf__class_weight": ["balanced", "balanced_subsample"],
        },
        "XGBoost": {
            "clf__n_estimators": [100, 150, 200],
            "clf__max_depth": [3, 4, 6],
            "clf__learning_rate": [0.03, 0.05, 0.1],
            "clf__subsample": [0.8, 1.0],
            "clf__scale_pos_weight": [1.0, scale_pos_weight],
        },
        "LightGBM": {
            "clf__n_estimators": [100, 150, 200],
            "clf__num_leaves": [15, 31, 63],
            "clf__learning_rate": [0.03, 0.05, 0.1],
            "clf__min_child_samples": [20, 50],
            "clf__class_weight": [None, "balanced"],
        },
    }


def tune_model(
    name,
    pipeline,
    params,
    X_train,
    y_train,
    folds,
    scoring="average_precision",
    n_iter=3,
    random_state=42,
    full_grid=False,
):
    """Optimise un pipeline sur la CV temporelle (`scoring='average_precision'` = PR-AUC).

    - `full_grid=True` : `GridSearchCV` (utilisé pour la Logistic Regression complète).
    - `full_grid=False` : `RandomizedSearchCV` avec `n_iter` petit (smoke tests).
    """
    if full_grid:
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=params,
            scoring=scoring,
            cv=folds,
            refit=True,
            n_jobs=1,
        )
    else:
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=params,
            n_iter=n_iter,
            scoring=scoring,
            cv=folds,
            refit=True,
            random_state=random_state,
            n_jobs=1,
        )

    t0 = time.perf_counter()
    search.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0

    best_idx = search.best_index_
    summary = {
        "model": name,
        "search_type": "GridSearchCV (full)" if full_grid else f"RandomizedSearchCV (n_iter={n_iter}, SMOKE)",
        "best_cv_pr_auc": float(search.best_score_),
        "best_cv_pr_auc_std": float(search.cv_results_["std_test_score"][best_idx]),
        "best_params": search.best_params_,
        "fit_time_s": elapsed,
    }
    return search, summary


def save_temp_model_artifact(model, model_path, metadata_path=None, extra_metadata=None):
    """Sauvegarde un pipeline temporaire `.joblib` et ses métadonnées JSON pour Member 3."""
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    metadata = {
        "status": "OFFICIAL_MEMBER1_PREPROC_PROVISIONAL",
        "model_file": model_path.name,
        "features": FEATURES,
        "day_boundary_s": DAY_BOUNDARY_S,
        "seed": SEED,
        "note_import": "Charger ce fichier .joblib avec src/ importable (src/common/ et src/preprocessing/).",
        "versions": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
            "imbalanced-learn": imblearn.__version__,
            "xgboost": xgboost.__version__,
            "lightgbm": lightgbm.__version__,
            "joblib": joblib.__version__,
        },
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    if metadata_path is not None:
        metadata_path = Path(metadata_path)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    return model_path, metadata


# ---------------------------------------------------------------------------
# Utilitaires Étapes 5, 6 et 7 (comparaison des stratégies de déséquilibre)
# ---------------------------------------------------------------------------

# Fraudes = 10 % des légitimes après SMOTE (documenté, ajustable)
SMOTE_RATIO = 0.1

# Modèles inclus dans la comparaison none / class_weight / smote.
# KNN (pas de class_weight, SMOTE coûteux) et SVM (trop lent avec SMOTE) sont exclus (documenté).
IMB_MODELS = ["LogisticRegression", "DecisionTree", "RandomForest", "XGBoost", "LightGBM"]


def get_score(model, X):
    """Retourne un score continu : `predict_proba[:, 1]` si disponible, sinon `decision_function`."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def default_thr(model):
    """Seuil provisoire par défaut (0.5 pour probabilités, 0.0 pour `decision_function`)."""
    return 0.5 if hasattr(model, "predict_proba") else 0.0


def build_models_registry(random_state=SEED):
    """Registre des 7 modèles au format `(est, scale_v, grid, n_iter, use_sub)`.

    Pipeline officiel Member 1 : `time_mode="drop"`, `log_amount=False`.
    `scale_v=False` est fixé par MESURE (expériences PENDING KNN & SVM sur `day1_A_sub`).
    - `n_iter=None` : `GridSearchCV` complet (LogisticRegression uniquement, rapide).
    - `n_iter=3` : smoke test `RandomizedSearchCV`.
    - `use_sub=True` : sous-échantillon Member 1 (toutes fraudes + 1 légitime/5, ordre conservé).
    """
    return {
        "LogisticRegression": (
            LogisticRegression(l1_ratio=0.0, max_iter=1000, random_state=random_state),
            False,
            {"clf__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
            None,
            False,
        ),
        "DecisionTree": (
            DecisionTreeClassifier(random_state=random_state),
            False,
            {"clf__max_depth": [4, 6, 8, 12], "clf__min_samples_leaf": [5, 10, 20]},
            3,
            False,
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=random_state, n_jobs=-1),
            False,
            {
                "clf__n_estimators": [100, 150],
                "clf__max_depth": [8, 12, None],
                "clf__min_samples_leaf": [1, 3, 5],
            },
            3,
            False,
        ),
        "XGBoost": (
            XGBClassifier(
                eval_metric="aucpr",
                tree_method="hist",
                random_state=random_state,
                n_jobs=-1,
            ),
            False,
            {
                "clf__n_estimators": [100, 150, 200],
                "clf__max_depth": [3, 4, 6],
                "clf__learning_rate": [0.03, 0.05, 0.1],
                "clf__subsample": [0.8, 1.0],
            },
            3,
            False,
        ),
        "LightGBM": (
            LGBMClassifier(random_state=random_state, n_jobs=-1, verbose=-1),
            False,
            {
                "clf__n_estimators": [100, 150, 200],
                "clf__num_leaves": [15, 31, 63],
                "clf__learning_rate": [0.03, 0.05, 0.1],
                "clf__min_child_samples": [20, 50],
            },
            3,
            False,
        ),
        "KNN": (
            KNeighborsClassifier(n_jobs=-1),
            False,  # mesuré : 0.7346 (False) vs 0.7198 (True) en 3f
            {"clf__n_neighbors": [5, 11, 21], "clf__weights": ["uniform", "distance"]},
            3,
            True,
        ),
        "SVM": (
            # probability=False -> expose decision_function (Brier brut non défini, calibré à l'étape 7)
            SVC(kernel="rbf", random_state=random_state),
            False,  # mesuré : 0.8145 (False) vs 0.8006 (True) en 3f
            {"clf__C": [0.5, 1.0, 5.0], "clf__gamma": ["scale", "auto"]},
            3,
            True,
        ),
    }


def build_pipe_for_strategy(
    name,
    strategy,
    models_registry,
    searches,
    neg_pos_ratio=1.0,
    smote_ratio=SMOTE_RATIO,
    random_state=SEED,
):
    """Construit un `ImbPipeline` (prep officiel Member 1 + SMOTE optionnel + modèle tuné)."""
    est, scale_v, _, _, _ = models_registry[name]
    params = {k.replace("clf__", ""): v for k, v in searches[name].best_params_.items()}
    clf = clone(est).set_params(**params)

    if strategy == "class_weight":
        if name in ("XGBoost", "LightGBM"):
            clf.set_params(scale_pos_weight=neg_pos_ratio)
        else:
            clf.set_params(class_weight="balanced")

    steps = [("prep", make_preprocessor(scale_v=scale_v))]
    if strategy == "smote":
        steps.append(
            ("smote", SMOTE(sampling_strategy=smote_ratio, k_neighbors=5, random_state=random_state))
        )
    steps.append(("clf", clf))
    return ImbPipeline(steps)


def cv_imbalance_strategy(
    name,
    strategy,
    df_part,
    folds,
    features,
    models_registry,
    searches,
    target="Class",
    smote_ratio=SMOTE_RATIO,
    random_state=42,
):
    """Évalue une stratégie (`none` / `class_weight` / `smote`) en CV temporelle par PR-AUC.

    Le ratio `scale_pos_weight` est recalculé strictement sur le train de chaque fold.
    """
    ap_scores, fit_times = [], []
    for tr_idx, va_idx in folds:
        y_tr = df_part[target].iloc[tr_idx]
        ratio = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
        pipe = build_pipe_for_strategy(
            name,
            strategy,
            models_registry,
            searches,
            neg_pos_ratio=ratio,
            smote_ratio=smote_ratio,
            random_state=random_state,
        )
        t0 = time.perf_counter()
        pipe.fit(df_part[features].iloc[tr_idx], y_tr)
        fit_times.append(time.perf_counter() - t0)
        scores = get_score(pipe, df_part[features].iloc[va_idx])
        ap_scores.append(average_precision_score(df_part[target].iloc[va_idx], scores))
    return float(np.mean(ap_scores)), float(np.std(ap_scores)), float(np.mean(fit_times))

