"""[DÉPRÉCIÉ — CONSERVÉ POUR HISTORIQUE] Split et preprocessing TEMPORAIRES (Étapes 1–4).

⚠️ REMPLACÉ par `src/supervised/preproc.py` qui intègre les livrables officiels de Member 1
(`src/common/config.py`, `src/common/data.py`, `src/preprocessing/pipeline.py`).
"""

from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

# Convention d'équipe : 30 colonnes brutes dans cet ordre exact
TARGET = "Class"
V_FEATURES = [f"V{i}" for i in range(1, 29)]
FEATURES_TMP = ["Time"] + V_FEATURES + ["Amount"]

# ⚠️ TEMPORAIRE : frontière Day 1 / Day 2 (24 heures) — à remplacer par Member 1
BOUNDARY_TEMP = 86_400

# Proportion chronologique de Day 1 réservée à l'entraînement / CV (`day1_A`).
# Les 30 % finaux (`day1_B`) servent à l'évaluation comparative (étape 6) et à la calibration (étape 7).
DAY1_A_RATIO_TEMP = 0.70


def time_split_tmp(df, boundary=BOUNDARY_TEMP):
    """Split chronologique temporaire (non officiel).

    Trie par `Time`, puis sépare `< boundary` (train / Day 1) et `>= boundary` (test / Day 2).
    """
    df_sorted = df.sort_values("Time").reset_index(drop=True)
    train_df = df_sorted[df_sorted["Time"] < boundary].copy()
    test_df = df_sorted[df_sorted["Time"] >= boundary].copy()
    return train_df, test_df


def split_day1_AB_day2_tmp(df, boundary=BOUNDARY_TEMP, day1_a_ratio=DAY1_A_RATIO_TEMP):
    """Découpe chronologique en 3 blocs (TEMP) : `(day1_A, day1_B, day2)`.

    - `day1_A` : entraînement, CV temporelle et recherche d'hyperparamètres.
    - `day1_B` : évaluation comparative (étape 6) et calibration (étape 7, B1/B2).
    - `day2`   : jeu de test final (coffre-fort, à évaluer UNE seule fois après l'étape 8).
    """
    day1, day2 = time_split_tmp(df, boundary=boundary)
    cut = int(len(day1) * day1_a_ratio)
    day1_A = day1.iloc[:cut].copy()
    day1_B = day1.iloc[cut:].copy()
    return day1_A, day1_B, day2


def make_stratified_subsample(df_part, max_rows=25_000, target=TARGET, random_state=42):
    """Sous-échantillon stratifié de `day1_A` pour les modèles lents (KNN, SVM).

    Préserve la prévalence de la classe et reste trié par `Time` pour la CV temporelle.
    """
    if len(df_part) <= max_rows:
        return df_part.copy()
    sub, _ = train_test_split(
        df_part,
        train_size=max_rows,
        stratify=df_part[target],
        random_state=random_state,
    )
    return sub.sort_values("Time").reset_index(drop=True)


def make_preprocessor(scale_all=False):
    """Construit le pipeline de preprocessing TEMPORAIRE.

    À fit strictement à l'intérieur de chaque fold / Pipeline pour éviter toute fuite de données.

    - Par défaut (`scale_all=False`) : `RobustScaler` sur `Time` et `Amount` (robuste aux outliers),
      `passthrough` sur `V1`–`V28` (déjà issues d'une PCA), en conservant l'ordre exact des 30 colonnes.
    - Si `scale_all=True` : `RobustScaler` sur les 30 colonnes.
    """
    if scale_all:
        return ColumnTransformer(
            transformers=[("scale_all", RobustScaler(), FEATURES_TMP)],
            remainder="drop",
        )
    return ColumnTransformer(
        transformers=[
            ("scale_time", RobustScaler(), ["Time"]),
            ("v_pca", "passthrough", V_FEATURES),
            ("scale_amount", RobustScaler(), ["Amount"]),
        ],
        remainder="drop",
    )


def make_pipeline(estimator, sampler=None, scale_all=False):
    """Assemble preprocessing (+ rééchantillonnage optionnel) + modèle sans data leakage.

    Si un `sampler` (ex. `SMOTE`, `RandomUnderSampler`) est fourni, on utilise
    `imblearn.pipeline.Pipeline` afin que le rééchantillonnage ne soit appliqué
    qu'au fold d'entraînement lors de `.fit()` et jamais au fold de validation/test.
    """
    preproc = make_preprocessor(scale_all=scale_all)
    if sampler is not None:
        return ImbPipeline([("preproc", preproc), ("sampler", sampler), ("clf", estimator)])
    return Pipeline([("preproc", preproc), ("clf", estimator)])
