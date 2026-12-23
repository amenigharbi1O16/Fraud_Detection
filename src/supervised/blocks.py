"""Chargement et découpage officiel en 3 blocs chronologiques (Étape 3)."""

from ..common.config import TARGET
from ..common.data import load_data, time_split


def load_blocks(path, ratio_a=0.75):
    """Retourne `day1_A` (train/tuning), `day1_B` (calibration/seuil/choix) et `day2` (examen final).

    Trie explicitement par `Time` (stable) car `time_split()` de Member 1 ne trie pas.
    """
    day1, day2 = time_split(load_data(path))
    day1 = day1.sort_values("Time", kind="stable").reset_index(drop=True)
    day2 = day2.sort_values("Time", kind="stable").reset_index(drop=True)

    assert (len(day1), int(day1[TARGET].sum())) == (144_786, 281), "Day 1 differs from Member 1"
    assert (len(day2), int(day2[TARGET].sum())) == (140_021, 211), "Day 2 differs from Member 1"

    cut = int(len(day1) * ratio_a)
    day1_A = day1.iloc[:cut].reset_index(drop=True)
    day1_B = day1.iloc[cut:].reset_index(drop=True)
    return day1_A, day1_B, day2
