import numpy as np

# HYPOTHÈSE (pas une donnée du dataset) : coût fixe d'un faux positif
C_FP_BASE = 5.0


def financial_cost(y_true, y_pred, amount, c_fp=C_FP_BASE, c_tp=0.0):
    """Calcule le coût financier total.

    Convention : FN = Amount | FP = c_fp | TP = c_tp (0 par défaut) | TN = 0.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    amount = np.asarray(amount)

    fn = (y_true == 1) & (y_pred == 0)
    fp = (y_true == 0) & (y_pred == 1)
    tp = (y_true == 1) & (y_pred == 1)

    return float(amount[fn].sum() + c_fp * fp.sum() + c_tp * tp.sum())
