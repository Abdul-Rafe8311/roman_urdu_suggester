"""Seed management, config loading and device selection."""
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path else ROOT / "configs" / "default.yaml"
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(cfg_path: str) -> Path:
    """Resolve a config path relative to the repo root."""
    p = Path(cfg_path)
    return p if p.is_absolute() else ROOT / p


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch. Some GPU/MPS ops stay nondeterministic."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(False)  # some ops (e.g. GRU on CUDA) have no deterministic kernel
    except ImportError:
        pass


def get_device(pref: str = "auto"):
    import torch
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
