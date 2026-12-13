"""Project paths, fixed constants, and deterministic seeding utilities."""

import os
import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("ETR_DATA_DIR", ROOT / "data" / "raw"))
ARTIFACTS_DIR = ROOT / "artifacts"
OOF_DIR = ARTIFACTS_DIR / "oof"
MODELS_DIR = ARTIFACTS_DIR / "models"
EXPERIMENTS_DIR = ROOT / "experiments"
RECIPES_DIR = EXPERIMENTS_DIR / "recipes"
SUBMISSIONS_DIR = ROOT / "submissions"

TARGET = "GASTOFI_TOTAL"
ID_COL = "ID"

SEED = 2026
LOCKBOX_FRAC = 0.20
N_FOLDS = 5
PRIMARY_REPEATS = (0, 1, 2)
ALL_REPEATS = (0, 1, 2, 100)

NON_MARKET_LODGING = {
    "Viviendas de familiares, amigos o empresa cedidas gratuitamente",
    "Vivienda en propiedad",
    "Otros alojamientos no de mercado",
    "Viviendas de uso compartido (multipropiedad)",
    "Viviendas intercambiadas",
}


def ensure_dirs():
    """Create pipeline artifact and experiment directories if absent."""
    for path in (ARTIFACTS_DIR, OOF_DIR, MODELS_DIR, EXPERIMENTS_DIR, RECIPES_DIR, SUBMISSIONS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int = SEED):
    """Set Python, NumPy, and PyTorch (CPU + CUDA) random seeds deterministically."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
