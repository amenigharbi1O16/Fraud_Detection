import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from ..common.config import DAY_SECONDS

V_COLS = [f"V{i}" for i in range(1, 29)]


def _time_of_day(X):
    return np.mod(X, DAY_SECONDS)


def _log1p(X):
    return np.log1p(X)


def build_preprocessor(time_mode="time_of_day", log_amount=True, scale_v=False):
    """ColumnTransformer for the 30 raw columns (Time, V1..V28, Amount).

    time_mode: "time_of_day" (Time mod 86,400, scaled), "raw" (scaled), or "drop".
    All statistics are learned in fit(), so fit on training data only.
    """
    parts = []
    if time_mode == "time_of_day":
        parts.append(("time", Pipeline([
            ("tod", FunctionTransformer(_time_of_day, feature_names_out="one-to-one")),
            ("scale", StandardScaler())]), ["Time"]))
    elif time_mode == "raw":
        parts.append(("time", StandardScaler(), ["Time"]))
    elif time_mode != "drop":
        raise ValueError("time_mode must be 'time_of_day', 'raw' or 'drop'")

    amount = []
    if log_amount:
        amount.append(("log", FunctionTransformer(_log1p, feature_names_out="one-to-one")))
    amount.append(("scale", StandardScaler()))
    parts.append(("amount", Pipeline(amount), ["Amount"]))
    parts.append(("v", StandardScaler() if scale_v else "passthrough", V_COLS))

    ct = ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=False)
    ct.set_output(transform="pandas")
    return ct


def build_preprocessing_pipeline(**kwargs):
    """Pipeline with one step named 'preprocess'. Member 2 appends the model as a last step."""
    return Pipeline([("preprocess", build_preprocessor(**kwargs))])
