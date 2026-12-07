# Canonical MILK10k class order and one-hot validation.
from __future__ import annotations

CLASSES = (
    "AKIEC", "BCC", "BEN_OTH", "BKL", "DF", "INF",
    "MAL_OTH", "MEL", "NV", "SCCKA", "VASC",
)


def validate_onehot(frame):
    expected = list(CLASSES)
    missing = [name for name in expected if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing class columns: {missing}")
    values = frame.loc[:, expected]
    if values.isna().any().any():
        raise ValueError("One-hot labels contain missing values")
    if not values.isin([0, 1]).all().all():
        raise ValueError("One-hot labels must contain only 0 and 1")
    if not values.sum(axis=1).eq(1).all():
        raise ValueError("Each lesion must have exactly one positive class")
    return frame


def onehot_to_labels(frame):
    validate_onehot(frame)
    return frame.loc[:, list(CLASSES)].idxmax(axis=1).rename("label")
