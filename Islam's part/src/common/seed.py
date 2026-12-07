# Single project-wide random seed.
from __future__ import annotations
import os
import random
import numpy as np

GLOBAL_SEED = 42


def seed_everything(seed: int = GLOBAL_SEED) -> int:
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return seed
