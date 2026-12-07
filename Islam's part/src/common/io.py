# Shared MILK10k loaders. Import as src.common.io.
from __future__ import annotations

import os
from pathlib import Path
import pandas as pd

from .classes import CLASSES, validate_onehot, onehot_to_labels

DEFAULT_DATA_ROOT = Path("/kaggle/input/datasets/rabahabdallah/milk10k")


def get_data_root(data_root=None):
    value = data_root or os.environ.get("MILK10K_DATA_ROOT") or os.environ.get("DATA_ROOT")
    root = Path(value).expanduser() if value else DEFAULT_DATA_ROOT
    if not root.exists():
        raise FileNotFoundError(
            f"MILK10k data root not found: {root}. Set MILK10K_DATA_ROOT."
        )
    return root.resolve()


def resolve_data_file(filename, data_root=None):
    root = get_data_root(data_root)
    for path in (root / filename, root / "supplements" / filename):
        if path.is_file():
            return path
    raise FileNotFoundError(f"Cannot find {filename} under {root} or supplements/")


def read_table(filename, data_root=None):
    # The supplied MILK10k training_gt.csv and training_input.csv are comma-separated.
    # Note: the common contract PDF currently says training_gt.csv is tab-separated;
    # this is a documented source/contract discrepancy, not silently corrected here.
    if filename not in {"training_gt.csv", "training_input.csv"}:
        raise ValueError(f"Unsupported source table: {filename}")
    path = resolve_data_file(filename, data_root)
    return pd.read_csv(path, sep=",")

def load_ground_truth_for_split_creation(data_root=None):
    # Rabah-only setup helper: read all labels once to create the frozen split.
    frame = read_table("training_gt.csv", data_root)
    expected = ["lesion_id", *CLASSES]
    if list(frame.columns) != expected:
        raise ValueError(f"Expected ground-truth columns {expected}; got {list(frame.columns)}")
    if frame["lesion_id"].isna().any() or frame["lesion_id"].duplicated().any():
        raise ValueError("Ground truth has missing or duplicate lesion IDs")
    validate_onehot(frame)
    return frame


def load_training_input(data_root=None):
    frame = read_table("training_input.csv", data_root)
    required = {"lesion_id", "image_type", "isic_id"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"training_input.csv is missing columns: {sorted(missing)}")
    return frame


def load_pairs(repo_root="."):
    path = Path(repo_root) / "splits" / "pairs.csv"
    frame = pd.read_csv(path, dtype={"lesion_id": str, "isic_clin": str, "isic_derm": str})
    expected = ["lesion_id", "isic_clin", "isic_derm"]
    if list(frame.columns) != expected:
        raise ValueError(f"pairs.csv columns must be {expected}")
    if frame.isna().any().any() or frame.lesion_id.duplicated().any():
        raise ValueError("pairs.csv has missing values or duplicate lesion IDs")
    return frame


def load_split(repo_root="."):
    # Return Trainval rows only; the shared helper never returns Test labels.
    path = Path(repo_root) / "splits" / "split_v1.csv"
    frame = pd.read_csv(path, dtype={"lesion_id": str})
    expected = ["lesion_id", "label", "set", "fold"]
    if list(frame.columns) != expected:
        raise ValueError(f"split_v1.csv columns must be {expected}")
    trainval = frame.loc[frame["set"].eq("trainval"), expected].copy()
    if trainval["label"].isna().any() or not trainval["label"].isin(CLASSES).all():
        raise ValueError("Trainval contains missing or unknown labels")
    trainval["fold"] = trainval["fold"].astype(int)
    return trainval.reset_index(drop=True)


def load_test_ids(repo_root="."):
    # Return Test lesion IDs and fold only; never return Test labels.
    path = Path(repo_root) / "splits" / "split_v1.csv"
    frame = pd.read_csv(path, usecols=["lesion_id", "set", "fold"], dtype={"lesion_id": str})
    test = frame.loc[frame["set"].eq("test"), ["lesion_id", "fold"]].copy()
    return test.reset_index(drop=True)


def load_image(isic_id, data_root=None):
    # Load one ISIC image as RGB using pairs.csv image IDs.
    from PIL import Image
    path = get_data_root(data_root) / "images" / f"{isic_id}.jpg"
    if not path.is_file():
        raise FileNotFoundError(path)
    with Image.open(path) as image:
        image.load()
        return image.convert("RGB")
