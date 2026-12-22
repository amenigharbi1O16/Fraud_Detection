"""Preprocessing et découpage officiels intégrés depuis Member 1.

Remplace `src/supervised/preproc_tmp.py` (conservé uniquement pour l'historique des étapes 1–4).
Utilise `src/common/config.py`, `src/common/data.py` et `src/preprocessing/pipeline.py`.
"""

import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.pipeline import Pipeline

from src.common.config import DAY_BOUNDARY_S, FEATURES, SEED, TARGET
from src.common.data import load_data, time_split
from src.preprocessing.pipeline import build_preprocessor

# Découpage interne de Day 1 : 75 % train/CV (day1_A), 25 % éval/calibration (day1_B)
DAY1_A_RATIO = 0.75


def load_and_split_official(csv_path):
    """Charge `creditcard.csv`, découpe Day 1 / Day 2 et trie par `Time` (stable).

    `time_split()` de Member 1 ne trie pas : on trie explicitement pour le forward-chaining.
    Vérifie aussi les comptages officiels partagés avec Member 1.
    """
    df = load_data(csv_path)
    day1, day2 = time_split(df, boundary=DAY_BOUNDARY_S)
    day1 = day1.sort_values("Time", kind="stable").reset_index(drop=True)
    day2 = day2.sort_values("Time", kind="stable").reset_index(drop=True)

    assert (len(day1), int(day1[TARGET].sum())) == (144_786, 281), f"Day 1 inattendu: {day1.shape}"
    assert (len(day2), int(day2[TARGET].sum())) == (140_021, 211), f"Day 2 inattendu: {day2.shape}"
    return day1, day2


def split_day1_ab(day1, ratio=DAY1_A_RATIO):
    """Découpe chronologiquement Day 1 en `day1_A` (train/CV) et `day1_B` (éval/calibration)."""
    cut = int(len(day1) * ratio)
    day1_A = day1.iloc[:cut].reset_index(drop=True)
    day1_B = day1.iloc[cut:].reset_index(drop=True)
    return day1_A, day1_B


def make_member1_subsample(day1_A, legit_step=5, target=TARGET):
    """Sous-échantillon documenté de Member 1 : toutes les fraudes + 1 légitime sur 5.

    L'ordre chronologique est conservé.
    Attention : la prévalence de fraude est multipliée par ~5 dans ce sous-échantillon
    (PR-AUC CV gonflé et probabilités brutes déformées -> calibration indispensable sur `day1_B`).
    """
    frauds = day1_A[day1_A[target] == 1]
    legit = day1_A[day1_A[target] == 0].iloc[::legit_step]
    return pd.concat([frauds, legit], ignore_index=True).sort_values("Time", kind="stable").reset_index(drop=True)


def make_preprocessor(scale_v=False, time_mode="drop", log_amount=False):
    """Wrapper officiel autour de `build_preprocessor()` de Member 1.

    On passe les valeurs explicitement car les défauts du code de Member 1 sont
    `time_mode='time_of_day'` et `log_amount=True` (la recommandation de son md est `drop` + `False`).
    """
    return build_preprocessor(time_mode=time_mode, log_amount=log_amount, scale_v=scale_v)


def make_pipeline(estimator, sampler=None, scale_v=False, time_mode="drop", log_amount=False):
    """Assemble preprocessing officiel (+ rééchantillonnage optionnel) + modèle sans leakage."""
    prep = make_preprocessor(scale_v=scale_v, time_mode=time_mode, log_amount=log_amount)
    if sampler is not None:
        return ImbPipeline([("prep", prep), ("sampler", sampler), ("clf", estimator)])
    return Pipeline([("prep", prep), ("clf", estimator)])
