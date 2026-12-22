import pandas as pd
from .config import FEATURES, TARGET, DAY_BOUNDARY_S


def load_data(path):
    """Load creditcard.csv and check the shared schema."""
    df = pd.read_csv(path)
    assert list(df.columns) == FEATURES + [TARGET], "Unexpected columns"
    return df


def time_split(data, boundary=DAY_BOUNDARY_S):
    """Chronological split: day 1 = train, day 2 = test. No shuffling."""
    train = data[data["Time"] < boundary].copy()
    test = data[data["Time"] >= boundary].copy()
    return train, test
