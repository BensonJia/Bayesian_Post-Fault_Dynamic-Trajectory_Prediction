from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from .utils import (
    detect_out_of_step_labels,
    ensure_dir,
    stack_list,
    system_stable_from_generator_labels,
)


@dataclass
class CaseRecord:
    case_id: str
    scale: float
    fault_bus: Any
    fault_duration_s: float
    line_outage: Any
    stable: int


class TopologyExtractor:
    def extract(self, ss: Any) -> np.ndarray:
        # Try common attributes first.
        candidate_attrs = [
            ("Ybus", None),
            ("PFlow", "Ybus"),
            ("TDS", "Ybus"),
        ]
        for outer, inner in candidate_attrs:
            obj = getattr(ss, outer, None)
            if obj is None:
                continue
            matrix = getattr(obj, inner, None) if inner else obj
            if matrix is None:
                continue
            try:
                arr = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
                return np.abs(np.diag(arr)).astype(np.float32)
            except Exception:
                pass
        # Conservative fallback: use bus degree-like proxy from enabled lines.
        if hasattr(ss, "Line") and hasattr(ss, "Bus"):
            n_bus = len(getattr(ss.Bus.idx, "v", []))
            diag = np.zeros(n_bus, dtype=np.float32)
            bus_pos = {int(b): i for i, b in enumerate(np.asarray(ss.Bus.idx.v).astype(int).tolist())}
            bus1 = np.asarray(ss.Line.bus1.v).astype(int)
            bus2 = np.asarray(ss.Line.bus2.v).astype(int)
            status = np.asarray(ss.Line.u.v).astype(float)
            x = np.asarray(getattr(ss.Line, "x", ss.Line.x).v, dtype=float)
            r = np.asarray(getattr(ss.Line, "r", ss.Line.r).v, dtype=float)
            z = np.sqrt(r ** 2 + x ** 2)
            z[z == 0.0] = 1e-6
            y = status / z
            for b1, b2, yy in zip(bus1, bus2, y):
                if b1 in bus_pos:
                    diag[bus_pos[b1]] += yy
                if b2 in bus_pos:
                    diag[bus_pos[b2]] += yy
            return diag
        raise RuntimeError("Failed to extract topology vector G. Please customize TopologyExtractor.extract().")


class AndesMeasurementExtractor:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.mm = config["measurement_map"]

    def _get_model_var(self, ss: Any, model_name: str, var_name: str):
        model = getattr(ss, model_name)
        return getattr(model, var_name)

    def _find_first_var(self, ss: Any, model_name: str, candidates: Sequence[str]):
        model = getattr(ss, model_name, None)
        if model is None:
            return None
        for name in candidates:
            if hasattr(model, name):
                obj = getattr(model, name)
                if hasattr(obj, "a"):
                    return obj
        return None

    def _count_model_instances(self, model: Any) -> int:
        try:
            return len(getattr(getattr(model, "idx"), "v"))
        except Exception:
            return 0

    def _resolve_generator_model_name(self, ss: Any) -> str:
        preferred = str(self.config["andes"].get("generator_model", "GENROU"))
        candidates = [preferred, "GENROU", "GENCLS"]
        seen = set()
        for name in candidates:
            if name in seen:
                continue
            seen.add(name)
            model = getattr(ss, name, None)
            if model is None:
                continue
            if self._count_model_instances(model) > 0:
                return name
        raise RuntimeError(
            "No dynamic generator instances found. "
            "Provide a dynamic case (e.g. with DYR), or enable andes.auto_add_gencls for static cases."
        )

    def _slice_var_ts(self, ss: Any, var_obj: Any) -> np.ndarray:
        # Works for TDS results stored in ss.dae.ts.x / y as documented.
        if not hasattr(var_obj, "a"):
            raise RuntimeError("Variable object missing address attribute 'a'.")
        a = np.asarray(var_obj.a, dtype=int)
        if a.size == 0:
            return np.empty((len(ss.dae.ts.t), 0), dtype=np.float32)
        x_width = ss.dae.ts.x.shape[1] if hasattr(ss.dae.ts, "x") else 0
        if int(np.max(a)) < x_width:
            return np.asarray(ss.dae.ts.x[:, a], dtype=np.float32)
        return np.asarray(ss.dae.ts.y[:, a], dtype=np.float32)

    def _interp_ts(self, t: np.ndarray, data: np.ndarray, t_query: np.ndarray) -> np.ndarray:
        if data.shape[1] == 0:
            return np.zeros((len(t_query), 0), dtype=np.float32)
        cols = [np.interp(t_query, t, data[:, j]) for j in range(data.shape[1])]
        return np.asarray(np.stack(cols, axis=1), dtype=np.float32)

    def extract_inputs_outputs(self, ss: Any, fault_clear_time: float) -> Dict[str, np.ndarray]:
        bus_v = self._slice_var_ts(ss, self._get_model_var(ss, *self.mm["bus_voltage"]))
        bus_a = self._slice_var_ts(ss, self._get_model_var(ss, *self.mm["bus_angle"]))

        gen_model_name = self._resolve_generator_model_name(ss)
        gen_model = getattr(ss, gen_model_name)
        gen_p_var = self._find_first_var(ss, gen_model_name, self.mm["generator_p_candidates"])
        gen_q_var = self._find_first_var(ss, gen_model_name, self.mm["generator_q_candidates"])
        load_p_var = self._find_first_var(ss, "PQ", self.mm["load_p_candidates"])
        load_q_var = self._find_first_var(ss, "PQ", self.mm["load_q_candidates"])

        gen_p = self._slice_var_ts(ss, gen_p_var) if gen_p_var is not None else np.zeros((len(ss.dae.ts.t), 0), dtype=np.float32)
        gen_q = self._slice_var_ts(ss, gen_q_var) if gen_q_var is not None else np.zeros((len(ss.dae.ts.t), 0), dtype=np.float32)
        load_p = self._slice_var_ts(ss, load_p_var) if load_p_var is not None else np.zeros((len(ss.dae.ts.t), 0), dtype=np.float32)
        load_q = self._slice_var_ts(ss, load_q_var) if load_q_var is not None else np.zeros((len(ss.dae.ts.t), 0), dtype=np.float32)

        delta = self._slice_var_ts(ss, getattr(gen_model, "delta"))
        omega = self._slice_var_ts(ss, getattr(gen_model, "omega"))

        t = np.asarray(ss.dae.ts.t, dtype=np.float32)
        dt = 1.0 / float(self.config["sampling_rate_hz"])
        t1 = int(self.config["trajectory"]["t1_steps"])
        total_steps = int(self.config["trajectory"]["total_steps"])
        # Use a fixed post-fault sampling grid so every case has identical output shape.
        z_times = fault_clear_time + np.arange(0, t1, dtype=np.float32) * dt
        y_times = fault_clear_time + np.arange(t1, total_steps + 1, dtype=np.float32) * dt
        if len(t) == 0 or z_times[-1] > t[-1] or y_times[-1] > t[-1]:
            raise RuntimeError("Not enough post-fault time coverage; increase TDS horizon.")

        bus_v_z = self._interp_ts(t, bus_v, z_times)
        bus_a_z = self._interp_ts(t, bus_a, z_times)
        gen_p_z = self._interp_ts(t, gen_p, z_times)
        gen_q_z = self._interp_ts(t, gen_q, z_times)
        load_p_z = self._interp_ts(t, load_p, z_times)
        load_q_z = self._interp_ts(t, load_q, z_times)
        delta_y = self._interp_ts(t, delta, y_times)
        omega_y = self._interp_ts(t, omega, y_times)

        z_i = np.concatenate(
            [
                bus_v_z.T,
                bus_a_z.T,
                gen_p_z.T,
                gen_q_z.T,
                load_p_z.T,
                load_q_z.T,
            ],
            axis=0,
        ).astype(np.float32)
        y_main = np.concatenate([delta_y, omega_y], axis=1).astype(np.float32)
        return {
            "z_i": z_i,
            "delta": delta_y.astype(np.float32),
            "omega": omega_y.astype(np.float32),
            "y_main": y_main.reshape(-1).astype(np.float32),
            "time_out": y_times.astype(np.float32),
        }


class AndesCaseGenerator:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.outdir = ensure_dir(config["andes"]["output_dir"])
        self.topology_extractor = TopologyExtractor()
        self.measurement_extractor = AndesMeasurementExtractor(config)

    def _import_andes(self):
        try:
            import andes  # type: ignore
        except Exception as exc:
            raise RuntimeError("ANDES is not installed. Install dependencies from requirements.txt first.") from exc
        return andes

    def _load_case(self):
        andes = self._import_andes()
        case = self.config["andes"]["case"]
        addfile = self.config["andes"].get("addfile")
        if addfile:
            ss = andes.load(case, addfile=addfile, setup=False, default_config=True)
        else:
            ss = andes.load(case, setup=False, default_config=True)
        self._auto_add_gencls_if_needed(ss)
        return ss

    def _model_instance_count(self, ss: Any, model_name: str) -> int:
        model = getattr(ss, model_name, None)
        if model is None:
            return 0
        try:
            return len(getattr(getattr(model, "idx"), "v"))
        except Exception:
            return 0

    def _auto_add_gencls_if_needed(self, ss: Any) -> None:
        if not bool(self.config["andes"].get("auto_add_gencls", False)):
            return
        target_model = str(self.config["andes"].get("generator_model", "GENROU"))
        if self._model_instance_count(ss, target_model) > 0:
            return
        if self._model_instance_count(ss, "GENCLS") > 0:
            return

        # Build equivalent classical generators from Slack + PV units.
        rows = []
        if hasattr(ss, "Slack"):
            for i in range(len(ss.Slack.idx.v)):
                rows.append(
                    {
                        "gen": ss.Slack.idx.v[i],
                        "bus": ss.Slack.bus.v[i],
                        "Sn": float(ss.Slack.Sn.v[i]),
                        "Vn": float(ss.Slack.Vn.v[i]),
                    }
                )
        if hasattr(ss, "PV"):
            for i in range(len(ss.PV.idx.v)):
                rows.append(
                    {
                        "gen": ss.PV.idx.v[i],
                        "bus": ss.PV.bus.v[i],
                        "Sn": float(ss.PV.Sn.v[i]),
                        "Vn": float(ss.PV.Vn.v[i]),
                    }
                )

        if not rows:
            return

        m = float(self.config["andes"].get("gencls_m", 8.0))
        d = float(self.config["andes"].get("gencls_d", 2.0))
        for row in rows:
            ss.add(
                "GENCLS",
                {
                    "gen": row["gen"],
                    "bus": row["bus"],
                    "Sn": row["Sn"],
                    "Vn": row["Vn"],
                    "M": m,
                    "D": d,
                },
            )

    def _scale_operating_point(self, ss: Any, scale: float) -> None:
        # Static loads
        for model_name, fields in [("PQ", ("p0", "q0")), ("PV", ("p0",)), ("Slack", ("p0",))]:
            model = getattr(ss, model_name, None)
            if model is None:
                continue
            for field in fields:
                if hasattr(model, field):
                    vals = np.asarray(getattr(model, field).v, dtype=float)
                    for idx, v in zip(np.asarray(model.idx.v).tolist(), vals * scale):
                        model.alter(field, idx, float(v))

    def _enumerate_fault_buses(self, ss: Any) -> List[Any]:
        cfg_buses = self.config["fault"].get("bus_ids") or []
        if cfg_buses:
            return list(cfg_buses)
        return np.asarray(ss.Bus.idx.v).tolist()

    def _enumerate_line_outages(self, ss: Any) -> List[Any]:
        outages = self.config["network"].get("line_outage_ids") or []
        if outages:
            return list(outages)
        if hasattr(ss, "Line"):
            return [None] + np.asarray(ss.Line.idx.v).tolist()
        return [None]

    def _apply_topology_change(self, ss: Any, outage_line: Any) -> None:
        if outage_line is not None and hasattr(ss, "Line"):
            ss.Line.alter("u", outage_line, 0)

    def _apply_fault(self, ss: Any, fault_bus: Any, tf: float, tc: float) -> None:
        ss.add("Fault", {"bus": fault_bus, "tf": float(tf), "tc": float(tc), "xf": float(self.config["fault"].get("xf", 1e-4)), "rf": float(self.config["fault"].get("rf", 0.0))})

    def _run_case(self, ss: Any, tfinal: float) -> Any:
        ss.setup()
        ss.PFlow.run()
        ss.TDS.config.tf = tfinal
        ok = ss.TDS.run()
        if not ok:
            raise RuntimeError("ANDES TDS failed on the current contingency case.")
        return ss

    def generate(self) -> Dict[str, Path]:
        z_list: List[np.ndarray] = []
        g_list: List[np.ndarray] = []
        y_list: List[np.ndarray] = []
        s_list: List[np.ndarray] = []
        stable_mask: List[int] = []
        metadata: List[Dict[str, Any]] = []
        failed_count = 0
        max_warn_print = int(self.config.get("generation", {}).get("max_warn_print", 20))

        base = self._load_case()
        fault_buses = self._enumerate_fault_buses(base)
        line_outages = self._enumerate_line_outages(base)
        fault_apply = float(self.config["fault"]["apply_time_s"])
        durations = [float(x) for x in self.config["fault"]["durations_s"]]
        scales = [float(x) for x in self.config["operating_points"]["scale_values"]]
        t_out = None

        combos = list(itertools.product(scales, fault_buses, durations, line_outages))
        for case_num, (scale, fault_bus, duration, outage_line) in enumerate(tqdm(combos, desc="Generating ANDES cases")):
            ss = self._load_case()
            self._scale_operating_point(ss, scale)
            self._apply_topology_change(ss, outage_line)
            tc = fault_apply + duration
            self._apply_fault(ss, fault_bus, fault_apply, tc)
            tfinal = tc + (self.config["trajectory"]["total_steps"] + 2) / float(self.config["sampling_rate_hz"])
            try:
                ss = self._run_case(ss, tfinal=tfinal)
                x = self.measurement_extractor.extract_inputs_outputs(ss, tc)
                G = self.topology_extractor.extract(ss)
                labels = detect_out_of_step_labels(
                    x["delta"],
                    threshold_deg=float(self.config["trajectory"]["unstable_angle_threshold_deg"]),
                )
                stable = system_stable_from_generator_labels(labels)
            except Exception as exc:
                failed_count += 1
                if failed_count <= max_warn_print:
                    print(f"[WARN] Skip case {case_num}: {exc}")
                elif failed_count == max_warn_print + 1:
                    print("[WARN] Too many failed cases. Suppressing further per-case warnings.")
                continue

            z_list.append(x["z_i"])
            g_list.append(G)
            y_list.append(x["y_main"])
            s_list.append(labels)
            stable_mask.append(stable)
            t_out = x["time_out"]
            metadata.append(asdict(CaseRecord(
                case_id=f"case_{case_num:06d}",
                scale=scale,
                fault_bus=fault_bus,
                fault_duration_s=duration,
                line_outage=outage_line,
                stable=stable,
            )))

        if not z_list:
            raise RuntimeError(
                "No valid cases were generated. "
                "Check that your case has dynamic generators, or enable andes.auto_add_gencls for static cases; "
                "also try reducing fault durations / operating-point and outage combinations."
            )

        z_arr = stack_list(z_list)
        g_arr = stack_list(g_list)
        y_arr = stack_list(y_list)
        s_arr = stack_list(s_list)
        stable_arr = np.asarray(stable_mask, dtype=np.int64)
        t_out_arr = np.asarray(t_out, dtype=np.float32)

        all_path = self.outdir / "all_cases.npz"
        np.savez_compressed(
            all_path,
            z_i=z_arr,
            G=g_arr,
            y_main=y_arr,
            s=s_arr,
            stable=stable_arr,
            time_out=t_out_arr,
        )

        stable_idx = stable_arr == 1
        unstable_idx = stable_arr == 0
        np.savez_compressed(self.outdir / "stable_cases.npz", z_i=z_arr[stable_idx], G=g_arr[stable_idx], y_main=y_arr[stable_idx], s=s_arr[stable_idx], stable=stable_arr[stable_idx], time_out=t_out_arr)
        np.savez_compressed(self.outdir / "unstable_cases.npz", z_i=z_arr[unstable_idx], G=g_arr[unstable_idx], y_main=y_arr[unstable_idx], s=s_arr[unstable_idx], stable=stable_arr[unstable_idx], time_out=t_out_arr)

        n_gen = s_arr.shape[1]
        t_out_len = len(t_out_arr)
        for gen_idx in range(n_gen):
            corr_mask = unstable_idx & (s_arr[:, gen_idx] > 0.5)
            if not np.any(corr_mask):
                continue
            y_corr = y_arr[corr_mask].reshape((-1, t_out_len, 2 * n_gen))[:, :, [gen_idx, gen_idx + n_gen]].reshape((-1, 2 * t_out_len))
            np.savez_compressed(
                self.outdir / f"correction_gen_{gen_idx+1}.npz",
                z_i=z_arr[corr_mask],
                G=g_arr[corr_mask],
                y_main=y_corr,
                s=s_arr[corr_mask],
                stable=stable_arr[corr_mask],
                time_out=t_out_arr,
            )

        pd.DataFrame(metadata).to_csv(self.outdir / "metadata.csv", index=False)
        print(f"Generation finished: {len(z_list)} valid / {len(combos)} total, {failed_count} skipped.")
        return {"all": all_path, "stable": self.outdir / "stable_cases.npz", "unstable": self.outdir / "unstable_cases.npz", "metadata": self.outdir / "metadata.csv"}
