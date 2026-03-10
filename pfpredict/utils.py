from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def choose_device(name: str) -> torch.device:
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def save_json(data: Dict, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def train_val_split(n: int, val_ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_val = max(1, int(math.floor(n * val_ratio)))
    return idx[n_val:], idx[:n_val]


def stack_list(items: Sequence[np.ndarray]) -> np.ndarray:
    if not items:
        raise ValueError("Empty list cannot be stacked")
    return np.stack(items, axis=0)


def relative_angle_to_coi(delta_rad: np.ndarray, inertia: np.ndarray | None = None) -> np.ndarray:
    if inertia is None:
        coi = delta_rad.mean(axis=1, keepdims=True)
    else:
        w = inertia[None, :]
        coi = (delta_rad * w).sum(axis=1, keepdims=True) / w.sum()
    return delta_rad - coi


def detect_out_of_step_labels(delta_rad: np.ndarray, threshold_deg: float = 360.0, inertia: np.ndarray | None = None) -> np.ndarray:
    rel = np.rad2deg(relative_angle_to_coi(delta_rad, inertia=inertia))
    max_abs = np.max(np.abs(rel), axis=0)
    return (max_abs < threshold_deg).astype(np.float32)


def system_stable_from_generator_labels(gen_labels: np.ndarray) -> int:
    return int(np.all(gen_labels > 0.5))


def to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()
