"""Reproducible S4w PH step-size and AH plasma-constant controls.

Requires the completed ``ray_wave_oneway.pharlap_validation`` baseline.
Writes controls in a sibling directory; does not alter accepted S4 data.
"""
from __future__ import annotations

import json
import time
import argparse
from pathlib import Path
import sys
from types import MethodType

import numpy as np
from scipy.io import loadmat, savemat
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway import pharlap_validation as pv
from ray_wave_oneway.ah_adapter import trace_to_plane
from models.geomagnetic_field_3d import GYRO_MHZ_PER_T


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "output2/ray_wave_oneway/pharlap_validation_20261109"
OUT = BASE / "controls"
PH_PLASMA_COEFFICIENT = 80.6163849431291
PH_GYRO_MHZ_PER_T = 27992.492071667


def _compare(first, second, s1, s2):
    s1 = np.asarray(s1, float) - s1[0]
    s2 = np.asarray(s2, float) - s2[0]
    if not (len(first) == len(s1) and len(second) == len(s2)
            and np.all(np.diff(s1) > 0) and np.all(np.diff(s2) > 0)):
        raise ValueError("invalid geometric path coordinate")
    common = np.linspace(0.0, min(s1[-1], s2[-1]), 1001)
    distance_m = np.linalg.norm(pv.interp_vec(s1, first, common)
                                - pv.interp_vec(s2, second, common), axis=1) * 1000.0
    cubic_m = np.linalg.norm(CubicSpline(s1, first, axis=0)(common)
                             - CubicSpline(s2, second, axis=0)(common), axis=1) * 1000.0
    return {"linear_path_rms_m": float(np.sqrt(np.mean(distance_m ** 2))),
            "linear_path_max_m": float(distance_m.max()),
            "cubic_path_rms_m": float(np.sqrt(np.mean(cubic_m ** 2))),
            "cubic_path_max_m": float(cubic_m.max()),
            "end_plane_m": float(np.linalg.norm(first[-1] - second[-1]) * 1000.0)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-ph", action="store_true",
                        help="reuse already completed max-step-1 km PH runs")
    args = parser.parse_args()
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    cases, reference = pv.load_accepted()
    original = loadmat(BASE / "pharlap_input.mat", simplify_cells=True)
    data = {k: v for k, v in original.items() if not k.startswith("__")}
    data["tol"] = np.array([1e-8, .01, 1.0])
    if not args.reuse_ph:
        savemat(OUT / "pharlap_input.mat", data, do_compression=True)
    pv.OUT = OUT
    if not args.reuse_ph:
        pv.run_matlab()
    gp = np.asarray(data["iono_grid_parms"], float).reshape(-1)
    bp = np.asarray(data["geomag_grid_parms"], float).reshape(-1)
    b = np.array([data["Bx_T"].flat[0], data["By_T"].flat[0], data["Bz_T"].flat[0]])
    pv.analyze(cases, reference, gp, bp, b, tol=data["tol"])
    target = reference["arrays"]["target_ecef_km"]
    normal = reference["arrays"]["output_normal"]
    report = {}
    output_arrays = {}
    for case in cases:
        name = case["name"]
        model = case["model"]
        before = float(model.plasma_coefficient)
        model.plasma_coefficient = PH_PLASMA_COEFFICIENT
        original_field = model._magnetic_field

        def matched_field(self, point, t=0.0):
            gyro, direction = original_field(point, t=t)
            return gyro * (PH_GYRO_MHZ_PER_T / GYRO_MHZ_PER_T), direction

        # An instance-only override; the provider returns the same physical B.
        model._magnetic_field = MethodType(matched_field, model)
        k = case["initial_k_rad_m"] * 1000.0
        trace = trace_to_plane(model, case["path"][0], k, target, normal,
                               max_path_km=600.0, direction=1,
                               medium_time_s=case["case"].medium_time_s,
                               max_step_km=.5)
        if trace["termination_status"] != "receiver_plane_crossed":
            raise RuntimeError(f"{name}: AH reference did not cross the shared plane")
        old_ph, _, _ = pv.cut_to_plane(pv.read_ph(BASE / f"ph_{name}_native.mat"), target, normal)
        fine_ph, _, _ = pv.cut_to_plane(pv.read_ph(OUT / f"ph_{name}_native.mat"), target, normal)
        new_ah = trace["trajectory_ecef_km"]
        old_ah = case["path"]
        np.testing.assert_allclose(old_ah[[0, -1]], case["path"][[0, -1]],
                                   atol=2e-9, rtol=0)
        old_ah_time = float(case["samples"][-1, 6])
        new_ah_time = float(trace["group_time_s"][-1])
        report[name] = {
            "original_ah_plasma_coefficient": before,
            "reference_ah_plasma_coefficient": PH_PLASMA_COEFFICIENT,
            "original_ah_gyro_mhz_per_t": GYRO_MHZ_PER_T,
            "reference_ah_gyro_mhz_per_t": PH_GYRO_MHZ_PER_T,
            "reference_vs_original_ah": {
                **_compare(new_ah, old_ah, trace["path_km"], case["beam"]["planes_m"]/1000.),
                "group_delay_difference_us": (new_ah_time - old_ah_time) * 1e6,
            },
            "fine_vs_original_ph": {
                **_compare(fine_ph["pos"], old_ph["pos"],
                           fine_ph["geometric_km"], old_ph["geometric_km"]),
                "group_delay_difference_us": float((fine_ph["group_s"][-1]
                                                     - old_ph["group_s"][-1]) * 1e6),
            },
            "reference_ah_vs_fine_ph": {
                **_compare(new_ah, fine_ph["pos"], trace["path_km"], fine_ph["geometric_km"]),
                "group_delay_difference_us": float((new_ah_time
                                                     - fine_ph["group_s"][-1]) * 1e6),
            },
            "ah_reference_points": len(new_ah),
            "ph_fine_points": len(fine_ph["pos"]),
            "ah_max_normalized_dispersion_residual": trace["max_normalized_dispersion_residual"],
        }
        output_arrays[f"{name}_ah_reference_ecef_km"] = new_ah
        output_arrays[f"{name}_ah_reference_path_km"] = trace["path_km"]
        output_arrays[f"{name}_ah_reference_time_s"] = trace["group_time_s"]
        output_arrays[f"{name}_ah_reference_k_rad_km"] = trace["wavevector_ecef_rad_km"]
        print(f"S4W_CONTROL {name}: {json.dumps(report[name])}", flush=True)
    np.savez_compressed(OUT / "ah_reference.npz", **output_arrays)
    (OUT / "control_summary.json").write_text(json.dumps({
        "scope": "Identical entrance state, medium and exit plane; PH max step 1 km; "
                 "AH reference uses PH static-inferred plasma and gyro constants.",
        "PH_native_constants_evidence": "tasks/AH3D-PH474-S5-CONSTB-OX-20261029-gyro-static-report.md; constants are inferred from the compiled RHS and are not runtime inputs.",
        "baseline_ph_tolerance": [1e-8, .01, 10.0],
        "control_ph_tolerance": [1e-8, .01, 1.0],
        "interpolation_note": "Linear interpolation of sparse AH native points and dense S4 beam points can produce metre-scale false differences in the curved turn region. For reference-vs-S4 sensitivity use the cubic comparison and direct endpoint/time differences; PH-step comparisons reflect both solver and output representation effects.",
        "cases": report,
        "elapsed_s": time.perf_counter() - started,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"S4W_CONTROLS_COMPLETE {time.perf_counter()-started:.1f} s", flush=True)


if __name__ == "__main__":
    main()
