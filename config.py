import os
import random
from pathlib import Path

import numpy as np
import torch

# Base directory (set OOV_ROOT env var on Colab to point to Google Drive)
ROOT = Path(os.environ.get("OOV_ROOT", Path(__file__).resolve().parent))
DATA_DIR = ROOT / "data"
AQUARIUM_DIR = DATA_DIR / "aquarium"
BASE_DIR = DATA_DIR / "aquarium_base"
CLEAN_DIR = DATA_DIR / "aquarium_clean_base"
M0_DIR = DATA_DIR / "m0"

M1_RUNS = ROOT / "runs" / "m1"
M1_OUT = ROOT / "outputs" / "m1"

SEED = 42
CLASS_NAMES = ["fish", "jellyfish", "penguin", "shark", "stingray", "puffin", "starfish"]

# In raw Roboflow aquarium labels, shark is class 4; remap Base classes to 0..3
RAW_TO_BASE = {0: 0, 1: 1, 2: 2, 4: 3}


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
