"""Matched PHaRLAP full-path comparison for the S5b bubble background."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from scipy.io import loadmat, savemat

from .ecef_tid05_corrected import _batch_ne
from . import pharlap_validation as pharlap
from .s4y_pharlap import K0_RAD_KM, GRID_SOURCE, compare_paths
from .s5b_background import OUT as ROOT_OUT, bubble_model

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT_OUT / "pharlap"


def build_input(output_dir=ROOT_OUT):
    output_dir = Path(output_dir)
    out = output_dir / "pharlap"
    out.mkdir(parents=True, exist_ok=True)
    case, model, _, _ = bubble_model()
    keys = ("collision_Hz", "iono_grid_parms", "geomag_grid_parms", "Bx_T", "By_T", "Bz_T", "tol")
    data = {k: v for k, v in loadmat(GRID_SOURCE, variable_names=keys).items() if not k.startswith("__")}
    gp = data["iono_grid_parms"].ravel()
    lat = gp[0]+gp[1]*np.arange(int(gp[2]))
    lon = gp[3]+gp[4]*np.arange(int(gp[5]))
    height = gp[6]+gp[7]*np.arange(int(gp[8]))
    ne = np.empty((len(lat), len(lon), len(height)))
    for first in range(0, len(lat), 8):
        a, b, h = np.meshgrid(np.deg2rad(lat[first:first+8]), np.deg2rad(lon), height, indexing="ij")
        r = case.earth_radius_km+h
        points = np.stack((r*np.cos(a)*np.cos(b), r*np.cos(a)*np.sin(b), r*np.sin(a)), axis=-1)
        ne[first:first+8] = _batch_ne(case, model.provider, points)/1e6
    rng = np.random.default_rng(731)
    sample = rng.integers([0, 0, 0], list(ne.shape), size=(64, 3))
    errors = []
    for i, j, k in sample:
        value = model.provider.get_Ne_geocentric(lat[i], lon[j], height[k], t=case.medium_time_s)/1e6
        errors.append(abs(ne[i, j, k]-value))
    grid_error = float(max(errors)/max(np.max(ne), 1.))
    if grid_error > 1e-10:
        raise ValueError("PH Ne grid disagrees with the bubble Provider")
    b = model.geomagnetic_provider.get_B_ecef_T(np.array([case.earth_radius_km, 0., 0.]), t=case.medium_time_s)
    for coordinate, component in zip(("Bx_T", "By_T", "Bz_T"), b):
        np.testing.assert_allclose(data[coordinate], component, rtol=0, atol=1e-16)
    with np.load(output_dir / "rays_projected_o_bubble_part0.npz", allow_pickle=False) as ray:
        data["initial_position_km"] = ray["launch_position"][None, :]
        data["initial_p"] = (ray["launch_k"]/K0_RAD_KM)[None, :]
    data["ne_cm3"] = ne
    savemat(out / "pharlap_input.mat", data, do_compression=True)
    metadata = {"grid_shape": list(ne.shape), "ionosphere_grid": gp.tolist(),
                "bubble_grid_scalar_max_abs_over_peak": grid_error,
                "samples_checked": len(sample), "background": "fresh S5b bubble Provider",
                "magnetic_field_ecef_T": np.asarray(b).tolist(), "earth_radius_km": case.earth_radius_km,
                "frequency_mhz": 8., "mode": "O", "collision_Hz": 0.}
    (out / "input_metadata.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    print("S5B_PH_INPUT", json.dumps(metadata), flush=True)


def run_ph(output_dir=ROOT_OUT):
    out = Path(output_dir) / "pharlap"
    out.mkdir(parents=True, exist_ok=True)
    prefs = out / "matlab_preferences"
    prefs.mkdir(exist_ok=True)
    # Preserve the successfully used local MATLAB preferences without modifying
    # the accepted S4y artifacts; a fresh empty prefdir may require sign-in.
    previous_prefs = ROOT / "output2/ray_wave_oneway/s4/s4y_fullpath/pharlap/matlab_preferences"
    if previous_prefs.exists() and not (prefs / "matlab.prf").exists():
        shutil.copytree(previous_prefs, prefs, dirs_exist_ok=True)
    env = os.environ.copy()
    env["MATLAB_PREFDIR"] = str(prefs)
    env["DIR_MODELS_REF_DAT"] = str(pharlap.PHARLAP / "dat")
    env["NRT_NUM_THREADS"] = "1"
    q = lambda path: str(path).replace("\\", "/").replace("'", "''")
    expression = (f"addpath('{q(ROOT / 'ray_wave_oneway/matlab')}'); "
                  f"oneway_s5b_pharlap('{q(out / 'pharlap_input.mat')}', '{q(out)}');")
    proc = subprocess.run([str(pharlap.MATLAB), "-batch", expression], cwd=ROOT, env=env,
                          capture_output=True, text=True, errors="replace", check=False)
    (out / "matlab.log").write_text((proc.stdout or "")+"\n"+(proc.stderr or ""), encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(f"MATLAB/PHaRLAP exited {proc.returncode}; see matlab.log")
    print("S5B_PH_COMPLETE", flush=True)


def compare(output_dir=ROOT_OUT):
    output_dir = Path(output_dir)
    out = output_dir / "pharlap"
    with np.load(output_dir / "rays_projected_o_bubble_part0.npz", allow_pickle=False) as data:
        ah = {"s_km": data["path_km"].copy(), "pos_km": data["trajectory_ecef_km"].copy(),
              "k_rad_km": data["wavevector_ecef_rad_km"].copy(), "group_time_s": data["group_time_s"].copy()}
        receiver = data["rx_center"].copy()
    ph = pharlap.read_ph(out / "ph_bubble_native.mat")
    metrics, arrays = compare_paths(ah, ph, receiver)
    result = {"background": "fresh S5b bubble Provider sampled on full 0-300 km grid",
              "comparison": "same physical source, initial wavevector and RX plane; full medium",
              "metrics": metrics, "ph_label": ph["label"],
              "path_max_below_5m": bool(metrics["path_max_m"] < 5.)}
    np.savez_compressed(out / "comparison.npz", **arrays)
    (out / "comparison.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print("S5B_PH_COMPARISON", json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("input", "run", "compare", "all"))
    parser.add_argument("--output-dir", type=Path, default=ROOT_OUT)
    args = parser.parse_args()
    stage = args.stage
    if stage in ("input", "all"):
        build_input(args.output_dir)
    if stage in ("run", "all"):
        run_ph(args.output_dir)
    if stage in ("compare", "all"):
        compare(args.output_dir)


if __name__ == "__main__":
    main()
