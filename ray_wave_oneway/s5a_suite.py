"""Run the accepted full-path O-mode cases and publish fixed-RX observables."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np

from .ecef_ground_source_link import OUT as SOURCE_OUT
from .pharlap_validation import arrival
from .s4y_fullpath import CASES, OUT as FULL_OUT, run_case


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "output2/ray_wave_oneway/s5/s5a_fullpath"
STEM = "case_{name}_g101_s480_src51"


def coherent_budget(h_bg, delta_h, source_power_w):
    """Return coherent powers and the fixed-port effective-loss decomposition."""
    values = np.asarray([h_bg.real, h_bg.imag, delta_h.real, delta_h.imag, source_power_w])
    if not np.isfinite(values).all() or source_power_w <= 0:
        raise ValueError("finite complex responses and positive source power are required")
    total = h_bg + delta_h
    p_bg, p_delta, p_total = abs(h_bg)**2, abs(delta_h)**2, abs(total)**2
    if p_bg <= 0 or p_total <= 0:
        raise ValueError("finite positive background and total RX power are required for dB loss")
    p_cross = 2.0 * float(np.real(h_bg.conjugate() * delta_h))
    loss_bg = -10.0 * float(np.log10(p_bg / source_power_w))
    loss_total = -10.0 * float(np.log10(p_total / source_power_w))
    loss_sc = -10.0 * float(np.log10(p_total / p_bg))
    return {
        "H_total": [float(total.real), float(total.imag)],
        "power_bg_W": float(p_bg), "power_delta_W": float(p_delta),
        "power_cross_W": p_cross, "power_total_W": float(p_total),
        "power_change_percent": float(100.0 * (p_total / p_bg - 1.0)),
        "L_bg_dB": loss_bg, "L_total_dB": loss_total, "L_sc_eff_dB": loss_sc,
        "loss_closure_residual_dB": float(loss_total - loss_bg - loss_sc),
    }


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _required_inputs(names):
    inputs = [FULL_OUT / "summary.json", SOURCE_OUT / "source_and_rays.npz",
              SOURCE_OUT / "background_fine.npz", FULL_OUT.parent / "s4s_wideband/physical_contract.npz"]
    for name in names:
        inputs.extend(FULL_OUT / f"{stem}{extension}" for stem, extension in (
            (f"rays_{name}", ".npz"), (f"rays_projected_o_{name}_part0", ".npz"),
            (f"beam_{name}", ".npz"), (STEM.format(name=name), ".json"),
            (STEM.format(name=name), ".npz")))
    missing = [str(path) for path in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError("S4y full-path inputs are missing: " + ", ".join(missing))
    return inputs


def _record(name, result, native_path, accepted, run_mode):
    h_bg, delta = complex(*result["H_bg"]), complex(*result["delta_H"])
    source_w = float(result["source_O_power_W"] + result["source_X_power_W"])
    budget = coherent_budget(h_bg, delta, source_w)
    if not np.allclose(complex(*result["H_total"]), complex(*budget["H_total"]), rtol=1e-10, atol=1e-12):
        raise ValueError(f"{name}: saved total field is inconsistent")
    for key, target in (("bg", "power_bg_W"), ("delta", "power_delta_W"),
                        ("cross", "power_cross_W"), ("total", "power_total_W")):
        if not np.isclose(result["power_components_W"][key], budget[target], rtol=1e-10, atol=1e-12):
            raise ValueError(f"{name}: saved coherent power component {key} is inconsistent")
    if abs(budget["loss_closure_residual_dB"]) > 1.e-10:
        raise ValueError(f"{name}: effective-loss decomposition did not close")
    differences = {}
    for key in ("H_bg", "delta_H", "H_total"):
        actual, baseline = complex(*result[key]), complex(*accepted[key])
        differences[key] = float(abs(actual - baseline))
        if not np.isclose(actual, baseline, rtol=1.e-10, atol=1.e-12):
            raise ValueError(f"{name}: {key} differs from same-input S4y result")
    with np.load(native_path, allow_pickle=False) as saved:
        path = saved["path_ecef_km"].copy()
        distance = saved["path_geom_km"].copy()
        delay = saved["path_group_time_s"].copy()
        tx, rx = saved["source_origin_ecef_km"].copy(), saved["rx_center_ecef_km"].copy()
        intersection = saved["rx_intersection_ecef_km"].copy()
        body = saved["body_center_ecef_km"].copy()
        for key, actual in (("H_bg", h_bg), ("delta_H", delta), ("H_total", complex(*budget["H_total"]))):
            if not np.isclose(complex(saved[key]), actual, rtol=1.e-10, atol=1.e-12):
                raise ValueError(f"{name}: {key} differs between JSON and NPZ")
    with np.load(FULL_OUT / f"rays_projected_o_{name}_part0.npz", allow_pickle=False) as ray:
        if not np.allclose(ray["trajectory_ecef_km"], path, rtol=0, atol=1.e-10):
            raise ValueError(f"{name}: full ray and saved path disagree")
        azimuth, elevation = arrival(intersection, ray["wavevector_ecef_rad_km"][-1])
    if not np.allclose(path[0], tx, rtol=0, atol=1.e-10) or not np.allclose(path[-1], intersection, rtol=0, atol=1.e-9):
        raise ValueError(f"{name}: saved path is not source-to-fixed-RX-plane")
    radius = float(np.linalg.norm(tx))
    rx_up = rx / np.linalg.norm(rx)
    east = np.cross([0., 0., 1.], rx_up)
    east /= np.linalg.norm(east)
    north = np.cross(rx_up, east)
    offset = intersection - rx
    estimate = accepted["error_estimate"]
    e_bg, e_delta = float(estimate["background_estimate_abs"]), float(estimate["delta_estimate_abs"])
    if e_bg < 0 or e_delta < 0 or abs(h_bg) <= e_bg:
        raise ValueError(f"{name}: invalid S4y amplitude estimate for normalized modulation")
    ratio = delta / h_bg
    e_ratio = (e_delta + abs(ratio) * e_bg) / (abs(h_bg) - e_bg)
    e_mod_pct_points = float(100.0 * (2 * e_ratio + 2 * abs(ratio) * e_ratio + e_ratio**2))
    direction = ("difference_exceeds_finite_sampling_estimate"
                 if abs(budget["power_change_percent"]) > e_mod_pct_points
                 else "unresolved_by_finite_sampling_estimate")
    return {
        "background": name, "background_tid_amplitude": CASES[name], "frequency_MHz": result["frequency_mhz"],
        "propagation": "one-way", "mode": "O principal branch", "source_power_W": source_w,
        "source_calibration": "1 W simulated ground-plane vector source; not an actual calibrated antenna",
        "receiver": "fixed unit-power Gaussian receiving mode; radius parameter 5 km",
        "H_bg_sqrtW": result["H_bg"], "delta_H_sqrtW": result["delta_H"], **budget,
        "geometric_path_km": float(distance[-1]), "group_delay_ms": float(delay[-1] * 1000.0),
        "reflection_apex_height_km": float(np.max(np.linalg.norm(path, axis=1)) - radius),
        "irregularity_center_height_km": float(np.linalg.norm(body) - radius),
        "rx_plane_crossing_ecef_km": intersection.tolist(), "rx_offset_km": float(np.linalg.norm(offset)),
        "rx_offset_east_km": float(offset @ east), "rx_offset_north_km": float(offset @ north),
        "arrival_phase_azimuth_deg": float(azimuth), "arrival_phase_elevation_deg": float(elevation),
        "arrival_definition": "phase arrival direction -k; azimuth clockwise from north, elevation up",
        "power_modulation_error_estimate_percentage_points": e_mod_pct_points,
        "effective_loss_direction_status": direction,
        "error_estimate_source": "reused S4y finite sampling estimate, after same-input response comparison; not a strict error bound",
        "s4y_field_difference_sqrtW": differences,
        "result_calculation": run_mode,
        "native_json": str(native_path.with_suffix(".json").resolve()),
        "native_npz": str(native_path.resolve()),
        "ray_input": str((FULL_OUT / f"rays_projected_o_{name}_part0.npz").resolve()),
        "beam_input": str((FULL_OUT / f"beam_{name}.npz").resolve()),
    }


def run_suite(names, output_dir, *, reuse_results=False):
    output = Path(output_dir).resolve()
    full = FULL_OUT.resolve()
    if output == full or full in output.parents:
        raise ValueError("output directory must be separate from the accepted S4y directory")
    inputs = _required_inputs(names)
    accepted = _read_json(FULL_OUT / "summary.json")
    output.mkdir(parents=True, exist_ok=True)
    records = {}
    mode = "reused_S4y_native_case" if reuse_results else "fresh_local_window_and_fixed_RX"
    for name in names:
        stem = STEM.format(name=name)
        if reuse_results:
            for suffix in (".json", ".npz"):
                shutil.copy2(FULL_OUT / (stem + suffix), output / (stem + suffix))
        else:
            run_case(name, grid=101, slices=480, source_grid=51, output_dir=output)
        result = _read_json(output / (stem + ".json"))
        records[name] = _record(name, result, output / (stem + ".npz"), accepted["cases"][name], mode)
        print("S5A_CASE_COMPLETE", name, "L_total_dB", records[name]["L_total_dB"],
              "L_sc_eff_dB", records[name]["L_sc_eff_dB"], flush=True)
    summary = {
        "format": "ah3d-oneway-fixed-rx-v1",
        "task": "AH3D-ONEWAY-HYBRID-20261105-S5a", "status": "COMPUTED_PENDING_INDEPENDENT_REVIEW",
        "run_mode": mode, "cases": records,
        "scope": "three controlled parameterized backgrounds; full-path AH/paraxial O branch, local magnetized layered Maxwell and fixed unit-power RX mode",
        "loss_interpretation": "L_sc_eff is the fixed-RX relative coherent power change, including interference and coupling; it may be negative",
        "provenance": {"full_path_rays_and_beams": "reused accepted S4y numerical inputs",
                       "source_and_receiver_contract": "reused; local source projection, window and RX integral recomputed in fresh mode",
                       "input_files": [str(path.resolve()) for path in inputs],
                       "pharlap": {"status": "reused_existing_center_ray_evidence_not_rerun",
                                   "path": str((FULL_OUT / "pharlap/summary.json").resolve())},
                       "wideband_and_drift": {"status": "reused_existing_smooth_case_evidence_not_rerun",
                                              "path": str((FULL_OUT / "dynamic/summary.json").resolve())}},
        "calibration_and_observations": "simulated 1 W vector source and fixed normalized receiver; actual antenna calibration and observational validation not established",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    fields = [key for key, value in next(iter(records.values())).items() if not isinstance(value, (dict, list))]
    fields += [f"{key}_{component}" for key in ("H_bg_sqrtW", "delta_H_sqrtW", "H_total_sqrtW") for component in ("real", "imag")]
    with (output / "observables.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in records.values():
            flat = {key: item[key] for key in fields if key in item}
            for key in ("H_bg_sqrtW", "delta_H_sqrtW", "H_total"):
                column = "H_total_sqrtW" if key == "H_total" else key
                flat[f"{column}_real"], flat[f"{column}_imag"] = item[key]
            writer.writerow(flat)
    lines = ["# S5a full-path one-way results", "", f"Run mode: `{mode}`. Results are pending independent review.", "",
             "| Background | Path (km) | Group delay (ms) | Apex (km) | RX power (W) | L_bg (dB) | L_sc,eff (dB) | L_total (dB) | Sign status |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for name, item in records.items():
        lines.append(f"| {name} | {item['geometric_path_km']:.6f} | {item['group_delay_ms']:.9f} | {item['reflection_apex_height_km']:.6f} | {item['power_total_W']:.9g} | {item['L_bg_dB']:.9g} | {item['L_sc_eff_dB']:.9g} | {item['L_total_dB']:.9g} | {item['effective_loss_direction_status']} |")
    lines += ["", "Effective scattering loss is a fixed-port coherent power ratio and can be negative.",
              "Ray/beam inputs and PHaRLAP and dynamic-spectrum evidence are reused; see summary.json for paths and scope.",
              "The finite-sampling estimate is not a strict error bound; actual antenna calibration and observations remain separate."]
    (output / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("S5A_SUITE_COMPLETE", output, mode, flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--background", choices=("all", *CASES), default="all")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--reuse-results", action="store_true", help="explicitly reuse accepted S4y native case results")
    args = parser.parse_args(argv)
    names = tuple(CASES) if args.background == "all" else (args.background,)
    run_suite(names, args.output_dir, reuse_results=args.reuse_results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
