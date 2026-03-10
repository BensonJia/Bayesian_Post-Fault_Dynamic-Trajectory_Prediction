from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from .dataset import load_npz
from .models import OutOfStepDetector, SVDKR
from .utils import choose_device


class EnsemblePredictor:
    def __init__(self, config: Dict[str, Any], checkpoint_dir: str | Path):
        self.config = config
        self.ckpt = Path(checkpoint_dir)
        self.device = choose_device(config["training"].get("device", "cuda"))
        with open(self.ckpt / "normalizers.pkl", "rb") as f:
            self.norm = pickle.load(f)

    def _load_models(self, data: Dict[str, np.ndarray]):
        dz = data["z_i"].shape[1]
        n_bus = data["G"].shape[1]
        t1 = data["z_i"].shape[2]
        n_gen = data["s"].shape[1]
        t_out = len(data["time_out"])
        ydim = data["y_main"].shape[1]
        det = OutOfStepDetector(dz, n_bus, n_gen, t1).to(self.device)
        det.load_state_dict(torch.load(self.ckpt / "detector.pt", map_location=self.device))
        det.eval()

        def load_reg(out_dim: int, name: str):
            m = SVDKR(
                dz=dz,
                n_bus=n_bus,
                t1_steps=t1,
                out_dim=out_dim,
                latent_dim=self.config["model"]["latent_dim"],
                inducing_points=self.config["model"]["inducing_points"],
                z_channels=tuple(self.config["model"]["z_branch_channels"]),
                g_dims=tuple(self.config["model"]["g_branch_dims"]),
                fusion_dim=self.config["model"]["fusion_dim"],
            ).to(self.device)
            m.load_state_dict(torch.load(self.ckpt / f"{name}.pt", map_location=self.device))
            m.eval()
            return m

        stable = load_reg(ydim, "stable_svdk")
        unstable = load_reg(ydim, "unstable_svdk")
        corrections = {}
        for gen_idx in range(n_gen):
            p = self.ckpt / f"correction_gen_{gen_idx+1}.pt"
            if p.exists():
                corrections[gen_idx] = load_reg(2 * t_out, f"correction_gen_{gen_idx+1}")
        return det, stable, unstable, corrections

    def predict_from_npz(self, data_path: str | Path, index: int) -> Dict[str, np.ndarray]:
        data = load_npz(data_path)
        det, stable_model, unstable_model, corr_models = self._load_models(data)
        z = torch.as_tensor(data["z_i"][index:index+1], dtype=torch.float32, device=self.device)
        g = torch.as_tensor(data["G"][index:index+1], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            s_prob = torch.sigmoid(det(z, g)).cpu().numpy()[0]
            s_pred = (s_prob >= 0.5).astype(np.float32)
            is_stable = bool(np.all(s_pred > 0.5))
            main_model = stable_model if is_stable else unstable_model
            main_pred = main_model(z, g)
            mean = self.norm.y_main.inverse_transform(main_pred.mean.cpu().numpy())
            var = (main_pred.var.cpu().numpy()) * (self.norm.y_main.scale_[None, :] ** 2)
            if not is_stable:
                n_gen = data["s"].shape[1]
                t_out = len(data["time_out"])
                mean_3d = mean.reshape(1, t_out, 2 * n_gen)
                var_3d = var.reshape(1, t_out, 2 * n_gen)
                for gen_idx, cm in corr_models.items():
                    if s_pred[gen_idx] < 0.5:
                        continue
                    corr_pred = cm(z, g)
                    corr_mean = self.norm.y_single.inverse_transform(corr_pred.mean.cpu().numpy()).reshape(1, t_out, 2)
                    corr_var = (corr_pred.var.cpu().numpy()) * (self.norm.y_single.scale_[None, :] ** 2)
                    corr_var = corr_var.reshape(1, t_out, 2)
                    mean_3d[:, :, gen_idx] = corr_mean[:, :, 0]
                    mean_3d[:, :, gen_idx + n_gen] = corr_mean[:, :, 1]
                    var_3d[:, :, gen_idx] = corr_var[:, :, 0]
                    var_3d[:, :, gen_idx + n_gen] = corr_var[:, :, 1]
                mean = mean_3d.reshape(1, -1)
                var = var_3d.reshape(1, -1)
        return {
            "s_prob": s_prob,
            "s_pred": s_pred,
            "stable": np.array([is_stable], dtype=np.int64),
            "mean": mean[0],
            "var": var[0],
            "time_out": data["time_out"],
        }
