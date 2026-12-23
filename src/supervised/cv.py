"""Validation croisée temporelle en forward-chaining (Étape 3)."""

import numpy as np
import pandas as pd


def get_cv_folds(times, y, n_folds=3, min_val_frauds=10):
    """Forward-chaining : `n_folds + 1` blocs contigus.

    Fold k : train = blocs 0..k-1, validation = bloc k.
    Les données doivent déjà être triées par `Time`.
    """
    times = np.asarray(times)
    y = np.asarray(y)
    edges = np.linspace(0, len(times), n_folds + 2, dtype=int)
    folds = []
    for k in range(1, n_folds + 1):
        tr = np.arange(0, edges[k])
        va = np.arange(edges[k], edges[k + 1])
        assert times[tr].max() <= times[va].min(), f"fold {k}: temporal order violated"
        if y[va].sum() < min_val_frauds:
            print(f"WARNING fold {k}: only {int(y[va].sum())} frauds in validation")
        folds.append((tr, va))
    return folds


def describe_folds(folds, y):
    """Résume la taille et le nombre de fraudes de chaque fold."""
    y = np.asarray(y)
    rows = []
    for i, (tr, va) in enumerate(folds, 1):
        rows.append(
            {
                "fold": i,
                "n_train": len(tr),
                "frauds_train": int(y[tr].sum()),
                "n_val": len(va),
                "frauds_val": int(y[va].sum()),
            }
        )
    return pd.DataFrame(rows)
