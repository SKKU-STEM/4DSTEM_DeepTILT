from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(device: str | None = None) -> torch.device:
    if device and device.startswith("cuda") and torch.cuda.is_available():
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def normalize_minmax(array: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    array = array.astype(np.float32, copy=False)
    mn = float(np.nanmin(array))
    mx = float(np.nanmax(array))
    if not np.isfinite(mn) or not np.isfinite(mx) or (mx - mn) < eps:
        return np.zeros_like(array, dtype=np.float32)
    return (array - mn) / (mx - mn)


def normalize_standard(array: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    array = array.astype(np.float32, copy=False)
    mean = float(np.nanmean(array))
    std = float(np.nanstd(array))
    if not np.isfinite(std) or std < eps:
        return np.zeros_like(array, dtype=np.float32)
    return (array - mean) / std


def range_from_config(config: dict[str, int]) -> list[int]:
    """Inclusive integer range used for tilt labels."""
    return list(range(int(config["start"]), int(config["stop"]) + 1, int(config["step"])))
