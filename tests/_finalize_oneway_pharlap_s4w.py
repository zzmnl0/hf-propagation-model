"""Assemble PH-constant-matched AH vs 1 km PH comparison artifacts."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import shutil
from types import MethodType

import numpy as np
from scipy.constants import c
from scipy.interpolate import CubicSpline
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.geomagnetic_field_3d import GYRO_MHZ_PER_T
from ray_wave_oneway import pharlap_validation as pv


BASE = Path(__file__).resolve().parents[1] / "output2/ray_wave_oneway/pharlap_validation_20261109"
CONTROL = BASE / "controls"
OUT = BASE / "matched_primary"
COEFFICIENT = 80.6163849431291
GYRO = 27992.492071667


def main():
    cases, reference = pv.load_accepted()
    saved = np.load(CONTROL / "ah_reference.npz", allow_pickle=False)
    controls = json.loads((CONTROL / "control_summary.json").read_text(encoding="utf-8"))
    # Older control output used unqualified path_rms/path_max field names;
    # label the interpolation method explicitly so it cannot be confused
    # with the material sensitivity or with the resampled main comparison.
    for record in controls["cases"].values():
        for label in ("reference_vs_original_ah", "fine_vs_original_ph", "reference_ah_vs_fine_ph"):
            item = record[label]
            for suffix in ("rms_m", "max_m"):
                old = "path_" + suffix
                if old in item:
                    item["linear_path_" + suffix] = item.pop(old)
    controls["interpolation_note"] = (
        "Linear interpolation of sparse AH native points and dense S4 beam "
        "points can create metre-scale false differences near the curved turn. "
        "For reference-vs-S4 sensitivity use cubic comparisons and direct "
        "endpoint/time differences. PH-step comparisons mix solver and "
        "output-representation effects.")
    (CONTROL / "control_summary.json").write_text(
        json.dumps(controls, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    inp = loadmat(CONTROL / "pharlap_input.mat", simplify_cells=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in pv.NAMES:
        shutil.copy2(CONTROL / f"ph_{name}_native.mat", OUT / f"ph_{name}_native.mat")
    rx = reference["rx"]["center_ecef_km"]
    rx_normal = reference["rx"]["basis_ecef"][:, 0]
    for d in cases:
        name = d["name"]
        p = f"{name}_ah_reference_"
        native_s = saved[p + "path_km"]
        native_pos = saved[p + "ecef_km"]
        native_k = saved[p + "k_rad_km"]
        native_t = saved[p + "time_s"]
        assert len(native_s) == len(native_pos) == len(native_k) == len(native_t)
        count = int(np.ceil((native_s[-1] - native_s[0]) * 1000. / 150.)) + 1
        s = np.linspace(native_s[0], native_s[-1], count)
        xyz = CubicSpline(native_s, native_pos, axis=0)(s)
        wavevector = CubicSpline(native_s, native_k, axis=0)(s) / 1000.
        group_time = CubicSpline(native_s, native_t)(s)
        samples = np.zeros((count, 8))
        samples[:, 3:6] = wavevector
        samples[:, 6] = group_time
        d["path"] = xyz
        d["samples"] = samples
        d["beam"] = {"planes_m": s * 1000.}
        model = d["model"]
        model.plasma_coefficient = COEFFICIENT
        original_field = model._magnetic_field

        def matched_field(self, point, t=0.0, base=original_field):
            gyro, direction = base(point, t=t)
            return gyro * (GYRO / GYRO_MHZ_PER_T), direction

        model._magnetic_field = MethodType(matched_field, model)
        d["initial_n2"] = float(model.n2_raw(xyz[0], native_k[0], t=d["case"].medium_time_s))
        d["initial_dispersion_residual"] = float(d["initial_p"] @ d["initial_p"] - d["initial_n2"])
        intersection, rx_distance = pv.ground_intersection(xyz[-1], wavevector[-1], rx, rx_normal)
        d["result"] = dict(d["result"])
        key = "smooth" if name == "smooth" else "tid"
        d["result"][key + "_rx_intersection_ecef_km"] = intersection
        low_tx = np.linalg.norm(xyz[0] - d["result"]["tx_ecef_km"])
        d["summary"] = dict(d["summary"])
        d["summary"]["group_time_total_s"] = float(group_time[-1] + (low_tx + rx_distance) * 1000. / c)
    b = np.array([inp["Bx_T"].flat[0], inp["By_T"].flat[0], inp["Bz_T"].flat[0]])
    pv.OUT = OUT
    pv.analyze(cases, reference, inp["iono_grid_parms"], inp["geomag_grid_parms"], b,
               tol=inp["tol"])
    summary_file = OUT / "summary.json"
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    summary["primary_reference"] = {
        "AH": "Isolated AH reference retraced using the PH static-inferred plasma and gyro constants. Native AH states cubically interpolated at <=150 m spacing for comparison.",
        "PH": "PHaRLAP 4.7.4 3-D spherical MEX, maximum ODE step 1 km; original input state retained.",
        "initial_state": "Exactly the original S4 AH entrance ECEF position and k/k0; same start state supplied to both solvers.",
        "constants_evidence": "tasks/AH3D-PH474-S5-CONSTB-OX-20261029-gyro-static-report.md; values statically inferred from MEX RHS; no claim of runtime proof for every branch.",
        "medium_representation": "Same physical analytic Ne and ECEF B used to generate PH input nodes. AH evaluates analytic Ne; PH interpolates nodes, so the pointwise medium is not identical. See per-case medium_audit.",
        "sensitivity": "../controls/control_summary.json",
        "s4_assets_unchanged": True,
    }
    summary["medium"].update({
        "plasma_coefficient_si": COEFFICIENT,
        "gyro_mhz_per_t": GYRO,
        "speed_of_light_m_s": c,
        "speed_of_light_scope": "AH core and explicit PH group-path-to-time/low-layer conversion; PH native time constant not separately verified.",
        "chapman_fof2_mhz": cases[0]["case"].fof2_mhz,
        "chapman_hmf2_km": cases[0]["case"].hmf2_km,
        "chapman_ymf2_km": cases[0]["case"].ymf2_km,
        "tid_parameters": {**cases[1]["params"], "amplitude_list": [0., .01, .05]},
    })
    for name, record in summary["cases"].items():
        record["reference_vs_original_s4"] = controls["cases"][name]["reference_vs_original_ah"]
        record["ph_1km_vs_10km"] = controls["cases"][name]["fine_vs_original_ph"]
        record["ah_native_nodes"] = controls["cases"][name]["ah_reference_points"]
        record["ah_resampled_nodes"] = len(next(d for d in cases if d["name"] == name)["path"])
    summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print("S4W_PRIMARY_COMPLETE", OUT, flush=True)


if __name__ == "__main__":
    main()
