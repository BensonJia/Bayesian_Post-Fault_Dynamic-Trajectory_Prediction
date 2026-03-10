from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pfpredict.config import load_config
from pfpredict.dataset import load_npz
from pfpredict.predictor import EnsemblePredictor
from pfpredict.utils import train_val_split


def gaussian_nll(y_true: np.ndarray, mean: np.ndarray, var: np.ndarray, eps: float = 1e-6) -> float:
    safe_var = np.maximum(var, eps)
    return float(np.mean(0.5 * (np.log(2.0 * np.pi * safe_var) + ((y_true - mean) ** 2) / safe_var)))


def interval_coverage(y_true: np.ndarray, mean: np.ndarray, var: np.ndarray, z_value: float = 1.96) -> float:
    std = np.sqrt(np.maximum(var, 1e-6))
    lower = mean - z_value * std
    upper = mean + z_value * std
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


def summarize_subset(y_true: np.ndarray, mean: np.ndarray, var: np.ndarray) -> Dict[str, float]:
    if len(y_true) == 0:
        return {"n_samples": 0}
    err = mean - y_true
    return {
        "n_samples": int(len(y_true)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "gaussian_nll": gaussian_nll(y_true, mean, var),
        "coverage_95": interval_coverage(y_true, mean, var),
        "avg_pred_var": float(np.mean(var)),
    }


def reshape_outputs(arr: np.ndarray, t_out: int, n_gen: int) -> np.ndarray:
    return arr.reshape(arr.shape[0], t_out, 2 * n_gen)


def per_generator_metrics(y_true_3d: np.ndarray, mean_3d: np.ndarray, var_3d: np.ndarray, n_gen: int) -> Dict[str, Dict[str, float]]:
    metrics: Dict[str, Dict[str, float]] = {}
    for gen_idx in range(n_gen):
        gen_true = np.concatenate([y_true_3d[:, :, gen_idx], y_true_3d[:, :, gen_idx + n_gen]], axis=1)
        gen_mean = np.concatenate([mean_3d[:, :, gen_idx], mean_3d[:, :, gen_idx + n_gen]], axis=1)
        gen_var = np.concatenate([var_3d[:, :, gen_idx], var_3d[:, :, gen_idx + n_gen]], axis=1)
        metrics[f"gen_{gen_idx + 1}"] = summarize_subset(gen_true, gen_mean, gen_var)
    return metrics


def per_variable_metrics(y_true_3d: np.ndarray, mean_3d: np.ndarray, var_3d: np.ndarray, n_gen: int) -> Dict[str, Dict[str, float]]:
    delta_true = y_true_3d[:, :, :n_gen]
    delta_mean = mean_3d[:, :, :n_gen]
    delta_var = var_3d[:, :, :n_gen]
    omega_true = y_true_3d[:, :, n_gen:]
    omega_mean = mean_3d[:, :, n_gen:]
    omega_var = var_3d[:, :, n_gen:]
    return {
        "delta": summarize_subset(delta_true.reshape(len(y_true_3d), -1), delta_mean.reshape(len(y_true_3d), -1), delta_var.reshape(len(y_true_3d), -1)),
        "omega": summarize_subset(omega_true.reshape(len(y_true_3d), -1), omega_mean.reshape(len(y_true_3d), -1), omega_var.reshape(len(y_true_3d), -1)),
    }


def calibration_curve(y_true: np.ndarray, mean: np.ndarray, var: np.ndarray, nominal_levels: Iterable[float]) -> Dict[str, List[float]]:
    std = np.sqrt(np.maximum(var, 1e-6))
    z_map = {
        0.50: 0.67448975,
        0.60: 0.84162123,
        0.70: 1.03643339,
        0.80: 1.28155157,
        0.90: 1.64485363,
        0.95: 1.95996398,
        0.98: 2.32634787,
        0.99: 2.5758293,
    }
    nominal = []
    empirical = []
    for level in nominal_levels:
        z_value = z_map[round(level, 2)]
        lower = mean - z_value * std
        upper = mean + z_value * std
        nominal.append(float(level))
        empirical.append(float(np.mean((y_true >= lower) & (y_true <= upper))))
    return {"nominal": nominal, "empirical": empirical}


def subset_metrics(y_true_2d: np.ndarray, mean_2d: np.ndarray, var_2d: np.ndarray, n_gen: int, t_out: int) -> Dict[str, Any]:
    summary = summarize_subset(y_true_2d, mean_2d, var_2d)
    if len(y_true_2d) == 0:
        return summary
    y_true_3d = reshape_outputs(y_true_2d, t_out, n_gen)
    mean_3d = reshape_outputs(mean_2d, t_out, n_gen)
    var_3d = reshape_outputs(var_2d, t_out, n_gen)
    summary["by_variable"] = per_variable_metrics(y_true_3d, mean_3d, var_3d, n_gen)
    summary["by_generator"] = per_generator_metrics(y_true_3d, mean_3d, var_3d, n_gen)
    return summary


def choose_typical_sample_ids(indices: np.ndarray, sample_rmse: np.ndarray, count: int) -> List[int]:
    if len(indices) == 0 or count <= 0:
        return []
    count = min(count, len(indices))
    subset_rmse = sample_rmse[indices]
    median_rmse = float(np.median(subset_rmse))
    order = np.argsort(np.abs(subset_rmse - median_rmse))
    return [int(indices[i]) for i in order[:count]]


def plot_typical_samples(
    outdir: Path,
    sample_ids: List[int],
    subset_name: str,
    time_out: np.ndarray,
    y_true_3d: np.ndarray,
    mean_3d: np.ndarray,
    var_3d: np.ndarray,
    n_gen: int,
) -> List[str]:
    saved = []
    for sample_id in sample_ids:
        fig, axes = plt.subplots(2, n_gen, figsize=(4.5 * n_gen, 7), sharex=True)
        axes = np.atleast_2d(axes)
        for gen_idx in range(n_gen):
            for row_idx, offset, label in [(0, 0, "delta"), (1, n_gen, "omega")]:
                ax = axes[row_idx, gen_idx]
                truth = y_true_3d[sample_id, :, gen_idx + offset]
                pred = mean_3d[sample_id, :, gen_idx + offset]
                std = np.sqrt(np.maximum(var_3d[sample_id, :, gen_idx + offset], 1e-6))
                ax.plot(time_out, truth, color="#1b1f3b", linewidth=1.3, label="true")
                ax.plot(time_out, pred, color="#c84c09", linewidth=1.3, label="pred mean")
                ax.fill_between(time_out, pred - 1.96 * std, pred + 1.96 * std, color="#f4a261", alpha=0.28, label="95% interval")
                ax.set_title(f"{label} gen{gen_idx + 1}")
                ax.grid(alpha=0.25)
                if row_idx == 1:
                    ax.set_xlabel("time (s)")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
        fig.suptitle(f"{subset_name} sample {sample_id}")
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        outpath = outdir / f"{subset_name}_sample_{sample_id}.png"
        fig.savefig(outpath, dpi=160)
        plt.close(fig)
        saved.append(str(outpath))
    return saved


def plot_calibration_curve(outdir: Path, calibration: Dict[str, List[float]]) -> str:
    fig, ax = plt.subplots(figsize=(6, 5))
    nominal = np.asarray(calibration["nominal"], dtype=float)
    empirical = np.asarray(calibration["empirical"], dtype=float)
    ax.plot(nominal, empirical, marker="o", linewidth=1.8, color="#2a6f97", label="empirical coverage")
    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="#888888", label="ideal")
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(0.45, 1.0)
    ax.set_xlabel("nominal coverage")
    ax.set_ylabel("empirical coverage")
    ax.set_title("Uncertainty calibration")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    outpath = outdir / "calibration_curve.png"
    fig.savefig(outpath, dpi=160)
    plt.close(fig)
    return str(outpath)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate end-to-end ensemble predictor performance.")
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--split", choices=["val", "all"], default="val")
    p.add_argument("--output", help="Optional JSON output path")
    p.add_argument("--plot-dir", help="Directory for plots; defaults to <checkpoint>/eval_plots")
    p.add_argument("--n-stable-plots", type=int, default=2)
    p.add_argument("--n-unstable-plots", type=int, default=2)
    return p


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    data = load_npz(args.data)

    if args.split == "val":
        _, eval_idx = train_val_split(len(data["z_i"]), config["training"]["val_split"], config["seed"])
    else:
        eval_idx = np.arange(len(data["z_i"]))

    predictor = EnsemblePredictor(config, args.checkpoint)
    n_gen = int(data["s"].shape[1])
    t_out = int(len(data["time_out"]))
    plot_dir = Path(args.plot_dir) if args.plot_dir else Path(args.checkpoint) / "eval_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    y_true_list = []
    mean_list = []
    var_list = []
    s_true_list = []
    s_pred_list = []
    stable_true_list = []
    stable_pred_list = []

    for idx in eval_idx:
        result = predictor.predict_from_npz(args.data, int(idx))
        y_true_list.append(data["y_main"][idx])
        mean_list.append(result["mean"])
        var_list.append(result["var"])
        s_true_list.append(data["s"][idx])
        s_pred_list.append(result["s_pred"])
        stable_true_list.append(int(data["stable"][idx]))
        stable_pred_list.append(int(result["stable"][0]))

    y_true = np.asarray(y_true_list, dtype=np.float32)
    mean = np.asarray(mean_list, dtype=np.float32)
    var = np.asarray(var_list, dtype=np.float32)
    s_true = np.asarray(s_true_list, dtype=np.float32)
    s_pred = np.asarray(s_pred_list, dtype=np.float32)
    stable_true = np.asarray(stable_true_list, dtype=np.int64)
    stable_pred = np.asarray(stable_pred_list, dtype=np.int64)

    stable_mask = stable_true == 1
    unstable_mask = stable_true == 0
    sample_rmse = np.sqrt(np.mean((mean - y_true) ** 2, axis=1))
    nominal_levels = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.98, 0.99]
    calibration = calibration_curve(y_true, mean, var, nominal_levels)

    y_true_3d = reshape_outputs(y_true, t_out, n_gen)
    mean_3d = reshape_outputs(mean, t_out, n_gen)
    var_3d = reshape_outputs(var, t_out, n_gen)

    stable_ids = choose_typical_sample_ids(np.where(stable_mask)[0], sample_rmse, args.n_stable_plots)
    unstable_ids = choose_typical_sample_ids(np.where(unstable_mask)[0], sample_rmse, args.n_unstable_plots)
    saved_plots = {
        "stable_samples": plot_typical_samples(plot_dir, stable_ids, "stable", data["time_out"], y_true_3d, mean_3d, var_3d, n_gen),
        "unstable_samples": plot_typical_samples(plot_dir, unstable_ids, "unstable", data["time_out"], y_true_3d, mean_3d, var_3d, n_gen),
        "calibration_curve": plot_calibration_curve(plot_dir, calibration),
    }

    metrics: Dict[str, Any] = {
        "split": args.split,
        "n_eval": int(len(eval_idx)),
        "detector": {
            "generator_label_acc": float(np.mean(s_true == s_pred)),
            "generator_label_f1_micro": float(f1_score(s_true.reshape(-1), s_pred.reshape(-1), average="micro")),
            "generator_label_f1_macro": float(f1_score(s_true.reshape(-1), s_pred.reshape(-1), average="macro")),
            "system_stable_acc": float(accuracy_score(stable_true, stable_pred)),
            "system_stable_f1": float(f1_score(stable_true, stable_pred, zero_division=0)),
            "system_stable_precision": float(precision_score(stable_true, stable_pred, zero_division=0)),
            "system_stable_recall": float(recall_score(stable_true, stable_pred, zero_division=0)),
        },
        "trajectory": {
            "overall": subset_metrics(y_true, mean, var, n_gen, t_out),
            "stable_true_subset": subset_metrics(y_true[stable_mask], mean[stable_mask], var[stable_mask], n_gen, t_out),
            "unstable_true_subset": subset_metrics(y_true[unstable_mask], mean[unstable_mask], var[unstable_mask], n_gen, t_out),
            "sample_rmse": {
                "min": float(np.min(sample_rmse)),
                "median": float(np.median(sample_rmse)),
                "max": float(np.max(sample_rmse)),
            },
        },
        "uncertainty_calibration": calibration,
        "typical_samples": {
            "stable_ids": stable_ids,
            "unstable_ids": unstable_ids,
        },
        "plot_files": saved_plots,
    }

    text = json.dumps(metrics, indent=2, ensure_ascii=False)
    print(text)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
