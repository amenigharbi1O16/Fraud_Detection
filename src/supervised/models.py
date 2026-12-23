"""Définition des 7 modèles supervisés, sous-échantillonnage, pipeline et tuning (Étape 4).

Note API scikit-learn 1.10.0 : `LogisticRegression` utilise `alpha` (inverse de `C`)
et `l1_ratio=0.0` (L2). `C` est déprécié et `penalty` est retiré.
"""

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid, RandomizedSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from ..common.config import FEATURES, SEED, TARGET
from .preproc import make_preprocessor


def spec(est, grid, scale_v=False, n_iter=10, sub=False):
    """Construit la fiche de configuration d'un modèle."""
    return dict(est=est, grid=grid, scale_v=scale_v, n_iter=n_iter, sub=sub)


MODELS = {
    "LogisticRegression": spec(
        LogisticRegression(l1_ratio=0.0, max_iter=5000, random_state=SEED),
        {"clf__alpha": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]},
        n_iter=6,
    ),
    "KNN": spec(
        KNeighborsClassifier(n_jobs=-1),
        {"clf__n_neighbors": [3, 5, 11, 21], "clf__weights": ["uniform", "distance"]},
        n_iter=8,
        sub=True,
    ),
    "SVM": spec(
        SVC(random_state=SEED),
        {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01]},
        n_iter=6,
        sub=True,
    ),
    "DecisionTree": spec(
        DecisionTreeClassifier(random_state=SEED),
        {"clf__max_depth": [3, 5, 8, 12], "clf__min_samples_leaf": [1, 5, 20, 50]},
        n_iter=10,
    ),
    "RandomForest": spec(
        RandomForestClassifier(n_jobs=-1, random_state=SEED),
        {
            "clf__n_estimators": [100, 300],
            "clf__max_depth": [8, 12, None],
            "clf__min_samples_leaf": [1, 5],
        },
        n_iter=6,
    ),
    "XGBoost": spec(
        XGBClassifier(tree_method="hist", eval_metric="aucpr", n_jobs=-1, random_state=SEED),
        {
            "clf__learning_rate": [0.03, 0.1, 0.3],
            "clf__max_depth": [3, 5, 7],
            "clf__n_estimators": [100, 300],
            "clf__subsample": [0.7, 1.0],
        },
        n_iter=10,
    ),
    "LightGBM": spec(
        LGBMClassifier(n_jobs=-1, random_state=SEED, verbose=-1, subsample_freq=1),
        {
            "clf__learning_rate": [0.03, 0.1, 0.3],
            "clf__num_leaves": [15, 31],
            "clf__n_estimators": [100, 300],
            "clf__min_child_samples": [20, 100],
            "clf__subsample": [0.7, 1.0],
        },
        n_iter=10,
    ),
}


def subsample(d, step=5):
    """Toutes les fraudes + 1 légitime sur `step` (méthode de Member 1), ordre chronologique conservé.

    Attention : la prévalence de fraude est multipliée par ~step ; les scores PR-AUC ne sont donc
    pas comparables directement aux modèles complets et les probabilités brutes sont gonflées.
    """
    part = pd.concat([d[d[TARGET] == 1], d[d[TARGET] == 0].iloc[::step]], ignore_index=True)
    return part.sort_values("Time", kind="stable").reset_index(drop=True)


def build_pipe(name, params=None, strategy="none", neg_pos=1.0, log_amount=False):
    """Pipeline = preprocessing -> (SMOTE) -> modèle. `strategy` : none | class_weight | smote."""
    s = MODELS[name]
    clf = clone(s["est"])
    if params:
        clf.set_params(**{k.replace("clf__", ""): v for k, v in params.items()})
    if strategy == "class_weight":
        if name in ("XGBoost", "LightGBM"):
            clf.set_params(scale_pos_weight=neg_pos)
        else:
            clf.set_params(class_weight="balanced")
    steps = [("prep", make_preprocessor(s["scale_v"], log_amount))]
    if strategy == "smote":
        steps.append(("smote", SMOTE(sampling_strategy=0.1, random_state=SEED)))
    steps.append(("clf", clf))
    return Pipeline(steps)


def tune(name, data, folds, log_amount=False):
    """Recherche d'hyperparamètres (`RandomizedSearchCV`, critère `average_precision`)."""
    s = MODELS[name]
    n_iter = min(s["n_iter"], len(ParameterGrid(s["grid"])))
    search = RandomizedSearchCV(
        build_pipe(name, log_amount=log_amount),
        s["grid"],
        n_iter=n_iter,
        cv=folds,
        scoring="average_precision",
        random_state=SEED,
        n_jobs=1,
        refit=True,
    )
    return search.fit(data[FEATURES], data[TARGET])
