"""Wrapper explicite autour du pipeline officiel de Member 1 (Étape 4)."""

from ..preprocessing.pipeline import build_preprocessor


def make_preprocessor(scale_v=False, log_amount=False):
    """Décisions de Member 1 écrites explicitement : `Time` supprimé, `Amount` sans log.

    (Les valeurs par défaut du code de Member 1 sont `time_of_day` et `log_amount=True`.)
    """
    return build_preprocessor(time_mode="drop", log_amount=log_amount, scale_v=scale_v)
