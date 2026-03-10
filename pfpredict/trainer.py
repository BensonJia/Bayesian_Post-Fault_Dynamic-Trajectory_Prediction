from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import gpytorch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from .dataset import DetectorDataset, Normalizers, TrajectoryDataset, fit_normalizers, load_npz
from .models import OutOfStepDetector, SVDKR
from .utils import choose_device, ensure_dir, save_json, set_seed, to_numpy, train_val_split


def _make_loader(dataset, indices, batch_size, shuffle, num_workers):
    return DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


class EnsembleTrainer:
    def __init__(self, config: Dict[str, Any], workdir: str | Path):
        self.config = config
        self.workdir = ensure_dir(workdir)
        set_seed(int(config["seed"]))
        self.device = choose_device(config["training"].get("device", "cuda"))

    def _dims_from_data(self, data: Dict[str, np.ndarray]) -> Tuple[int, int, int, int]:
        n_samples, dz, t1 = data["z_i"].shape
        n_bus = data["G"].shape[1]
        n_gen = data["s"].shape[1]
        return dz, n_bus, t1, n_gen

    def _log(self, msg: str) -> None:
        print(f"[TRAIN] {msg}")

    def _resolve_plot_path(self, plot_path: str | Path | None) -> Optional[Path]:
        if not plot_path:
            return None
        p = Path(plot_path)
        if p.suffix.lower() != ".png":
            p = p / "training_loss_curves.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def _save_loss_plot(self, histories: Dict[str, Dict[str, list[float]]], plot_path: Path) -> None:
        plt.figure(figsize=(12, 7))
        for name, h in histories.items():
            train_curve = h.get("train", [])
            val_curve = h.get("val", [])
            if train_curve:
                plt.plot(np.arange(1, len(train_curve) + 1), train_curve, label=f"{name}/train")
            if val_curve:
                plt.plot(np.arange(1, len(val_curve) + 1), val_curve, linestyle="--", label=f"{name}/val")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training Loss Curves")
        plt.grid(alpha=0.3)
        plt.legend(fontsize=8, ncol=2)
        plt.tight_layout()
        plt.savefig(plot_path, dpi=160)
        plt.close()

    def train(self, data_path: str | Path, plot_path: str | Path | None = None) -> None:
        data = load_npz(data_path)
        resolved_plot_path = self._resolve_plot_path(plot_path)
        histories: Dict[str, Dict[str, list[float]]] = {}
        dz, n_bus, t1, n_gen = self._dims_from_data(data)
        t_out = len(data["time_out"])
        y_main = data["y_main"]
        unstable_mask = data["stable"] == 0
        stable_mask = data["stable"] == 1
        stable_count = int(np.sum(stable_mask))
        unstable_count = int(np.sum(unstable_mask))
        self._log(f"Data: {data_path}")
        self._log(
            "Shapes: "
            f"z_i={tuple(data['z_i'].shape)}, G={tuple(data['G'].shape)}, "
            f"y_main={tuple(y_main.shape)}, s={tuple(data['s'].shape)}, time_out={tuple(data['time_out'].shape)}"
        )
        self._log(f"Samples: total={len(y_main)}, stable={stable_count}, unstable={unstable_count}")
        self._log(
            "Hyperparams: "
            f"batch_size={self.config['training']['batch_size']}, "
            f"epochs_detector={self.config['training']['epochs_detector']}, "
            f"epochs_regressor={self.config['training']['epochs_regressor']}, "
            f"lr_detector={self.config['training']['learning_rate_detector']}, "
            f"lr_regressor={self.config['training']['learning_rate_regressor']}, "
            f"beta_kl={self.config['training']['beta_kl']}, "
            f"val_split={self.config['training']['val_split']}, "
            f"device={self.device}"
        )
        y_single_reference = y_main.reshape((-1, t_out, 2 * n_gen))[:, :, [0, n_gen]].reshape((-1, 2 * t_out))
        normalizers = fit_normalizers(y_main=y_main, y_single=y_single_reference)
        with open(self.workdir / "normalizers.pkl", "wb") as f:
            pickle.dump(normalizers, f)
        self._log(f"Saved normalizers to {self.workdir / 'normalizers.pkl'}")

        summary = {
            "data_stats": {
                "n_samples": int(len(y_main)),
                "n_stable": stable_count,
                "n_unstable": unstable_count,
            }
        }
        summary["detector"] = self._train_detector(data, dz, n_bus, n_gen, t1, histories)
        if stable_count > 0:
            stable_z = data["z_i"][stable_mask]
            stable_g = data["G"][stable_mask]
            stable_y = normalizers.y_main.transform(y_main[stable_mask])
            stable_source = "stable_only"
        else:
            # Fallback for degenerate datasets with no stable samples.
            stable_z = data["z_i"]
            stable_g = data["G"]
            stable_y = normalizers.y_main.transform(y_main)
            stable_source = "all_samples_fallback"

        if unstable_count > 0:
            unstable_z = data["z_i"][unstable_mask]
            unstable_g = data["G"][unstable_mask]
            unstable_y = normalizers.y_main.transform(y_main[unstable_mask])
            unstable_source = "unstable_only"
        else:
            # Fallback: keep pipeline runnable when all samples are stable.
            unstable_z = data["z_i"]
            unstable_g = data["G"]
            unstable_y = normalizers.y_main.transform(y_main)
            unstable_source = "all_samples_fallback"

        summary["stable_svdk"] = self._train_regressor(
            name="stable_svdk",
            z_i=stable_z,
            g=stable_g,
            y=stable_y,
            dz=dz,
            n_bus=n_bus,
            t1=t1,
            out_dim=y_main.shape[1],
            histories=histories,
        )
        summary["stable_svdk"]["data_source"] = stable_source
        self._log(f"stable_svdk data_source={stable_source}, n_samples={len(stable_z)}")
        summary["unstable_svdk"] = self._train_regressor(
            name="unstable_svdk",
            z_i=unstable_z,
            g=unstable_g,
            y=unstable_y,
            dz=dz,
            n_bus=n_bus,
            t1=t1,
            out_dim=y_main.shape[1],
            histories=histories,
        )
        summary["unstable_svdk"]["data_source"] = unstable_source
        self._log(f"unstable_svdk data_source={unstable_source}, n_samples={len(unstable_z)}")

        for gen_idx in range(n_gen):
            corr_path = Path(data_path).with_name(f"correction_gen_{gen_idx+1}.npz")
            if not corr_path.exists():
                continue
            corr = load_npz(corr_path)
            self._log(f"correction_gen_{gen_idx+1}: n_samples={len(corr['z_i'])}")
            summary[f"correction_gen_{gen_idx+1}"] = self._train_regressor(
                name=f"correction_gen_{gen_idx+1}",
                z_i=corr["z_i"],
                g=corr["G"],
                y=normalizers.y_single.transform(corr["y_main"]),
                dz=dz,
                n_bus=n_bus,
                t1=t1,
                out_dim=corr["y_main"].shape[1],
                histories=histories,
            )

        save_json(summary, self.workdir / "training_summary.json")
        self._log(f"Saved training summary to {self.workdir / 'training_summary.json'}")
        if resolved_plot_path is not None:
            self._save_loss_plot(histories, resolved_plot_path)
            self._log(f"Saved loss curves to {resolved_plot_path}")

    def _train_detector(self, data: Dict[str, np.ndarray], dz: int, n_bus: int, n_gen: int, t1: int, histories: Dict[str, Dict[str, list[float]]]) -> Dict[str, float]:
        dataset = DetectorDataset(data["z_i"], data["G"], data["s"])
        train_idx, val_idx = train_val_split(len(dataset), self.config["training"]["val_split"], self.config["seed"])
        self._log(f"detector split: train={len(train_idx)}, val={len(val_idx)}")
        train_loader = _make_loader(dataset, train_idx, self.config["training"]["batch_size"], True, self.config["training"]["num_workers"])
        val_loader = _make_loader(dataset, val_idx, self.config["training"]["batch_size"], False, self.config["training"]["num_workers"])
        model = OutOfStepDetector(dz=dz, n_bus=n_bus, n_gen=n_gen, t1_steps=t1).to(self.device)
        opt = torch.optim.Adam(model.parameters(), lr=self.config["training"]["learning_rate_detector"], weight_decay=self.config["training"]["weight_decay"])
        criterion = nn.BCEWithLogitsLoss()
        best = {"val_loss": float("inf")}
        train_losses: list[float] = []
        val_losses: list[float] = []

        for _ in range(int(self.config["training"]["epochs_detector"])):
            model.train()
            epoch_train_losses = []
            for z_i, g, y in train_loader:
                z_i, g, y = z_i.to(self.device), g.to(self.device), y.to(self.device)
                opt.zero_grad()
                logits = model(z_i, g)
                loss = criterion(logits, y)
                loss.backward()
                opt.step()
                epoch_train_losses.append(float(loss.item()))
            train_loss = float(np.mean(epoch_train_losses)) if epoch_train_losses else float("inf")
            val_loss = self._eval_detector(model, val_loader, criterion)
            train_losses.append(train_loss)
            val_losses.append(float(val_loss))
            if val_loss < best["val_loss"]:
                best = {"val_loss": float(val_loss)}
                torch.save(model.state_dict(), self.workdir / "detector.pt")
        histories["detector"] = {"train": train_losses, "val": val_losses}
        return best

    def _eval_detector(self, model, loader, criterion) -> float:
        model.eval()
        losses = []
        with torch.no_grad():
            for z_i, g, y in loader:
                z_i, g, y = z_i.to(self.device), g.to(self.device), y.to(self.device)
                losses.append(float(criterion(model(z_i, g), y).item()))
        return float(np.mean(losses)) if losses else float("inf")

    def _train_regressor(
        self,
        name: str,
        z_i: np.ndarray,
        g: np.ndarray,
        y: np.ndarray,
        dz: int,
        n_bus: int,
        t1: int,
        out_dim: int,
        histories: Dict[str, Dict[str, list[float]]],
    ) -> Dict[str, float]:
        dataset = TrajectoryDataset(z_i, g, y)
        if len(dataset) < 2:
            idx = np.arange(len(dataset))
            train_idx, val_idx = idx, idx
        else:
            train_idx, val_idx = train_val_split(len(dataset), self.config["training"]["val_split"], self.config["seed"])
        self._log(f"{name} split: train={len(train_idx)}, val={len(val_idx)}, out_dim={out_dim}")
        train_loader = _make_loader(dataset, train_idx, self.config["training"]["batch_size"], True, self.config["training"]["num_workers"])
        val_loader = _make_loader(dataset, val_idx, self.config["training"]["batch_size"], False, self.config["training"]["num_workers"])
        model = SVDKR(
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
        opt = torch.optim.Adam(model.parameters(), lr=self.config["training"]["learning_rate_regressor"], weight_decay=self.config["training"]["weight_decay"])
        best = {"val_loss": float("inf")}
        train_losses: list[float] = []
        val_losses: list[float] = []

        for _ in range(int(self.config["training"]["epochs_regressor"])):
            model.train()
            epoch_train_losses = []
            for z_b, g_b, y_b in train_loader:
                z_b, g_b, y_b = z_b.to(self.device), g_b.to(self.device), y_b.to(self.device)
                opt.zero_grad()
                pred = model(z_b, g_b)
                loss = model.loss(y_b, pred, beta_kl=float(self.config["training"]["beta_kl"]), batch_size=len(train_idx))
                loss.backward()
                opt.step()
                epoch_train_losses.append(float(loss.item()))
            train_loss = float(np.mean(epoch_train_losses)) if epoch_train_losses else float("inf")
            val_loss = self._eval_regressor(model, val_loader, len(train_idx))
            train_losses.append(train_loss)
            val_losses.append(float(val_loss))
            if val_loss < best["val_loss"]:
                best = {"val_loss": float(val_loss)}
                torch.save(model.state_dict(), self.workdir / f"{name}.pt")
        histories[name] = {"train": train_losses, "val": val_losses}
        return best

    def _eval_regressor(self, model, loader, train_size: int) -> float:
        model.eval()
        losses = []
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            for z_b, g_b, y_b in loader:
                z_b, g_b, y_b = z_b.to(self.device), g_b.to(self.device), y_b.to(self.device)
                pred = model(z_b, g_b)
                loss = model.loss(y_b, pred, beta_kl=float(self.config["training"]["beta_kl"]), batch_size=train_size)
                losses.append(float(loss.item()))
        return float(np.mean(losses)) if losses else float("inf")
