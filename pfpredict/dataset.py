from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


@dataclass
class Normalizers:
    y_main: StandardScaler
    y_single: StandardScaler


class TrajectoryDataset(Dataset):
    def __init__(self, z_i: np.ndarray, g: np.ndarray, y: np.ndarray):
        self.z_i = torch.as_tensor(z_i, dtype=torch.float32)
        self.g = torch.as_tensor(g, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return self.z_i.shape[0]

    def __getitem__(self, idx: int):
        return self.z_i[idx], self.g[idx], self.y[idx]


class DetectorDataset(Dataset):
    def __init__(self, z_i: np.ndarray, g: np.ndarray, labels: np.ndarray):
        self.z_i = torch.as_tensor(z_i, dtype=torch.float32)
        self.g = torch.as_tensor(g, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return self.z_i.shape[0]

    def __getitem__(self, idx: int):
        return self.z_i[idx], self.g[idx], self.labels[idx]


def load_npz(path: str | Path) -> Dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def fit_normalizers(y_main: np.ndarray, y_single: np.ndarray) -> Normalizers:
    return Normalizers(
        y_main=StandardScaler().fit(y_main),
        y_single=StandardScaler().fit(y_single),
    )
