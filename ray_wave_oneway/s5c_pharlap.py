"""Matched PHaRLAP full-path comparisons for parameterized X-mode rays."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

from .ecef_tid05_corrected import _batch_ne
from .full_path_validation import PH_C, PH_G
from . import pharlap_validation as pharlap
from .s4y_fullpath import OUT as S4Y_OUT, _case_model
from .s4y_pharlap import GRID_SOURCE, K0_RAD_KM, compare_paths

ROOT = Path(__file__).resolve().parents[1]
ROOT_OUT = ROOT / "output2/ray_wave_oneway/s5/s5c_modes"
RAY_NAME = "rays_projected_x_smooth_part0.npz"
BACKGROUNDS = ("smooth", "tid05", "bubble05")


def _ray_name(background):
    if background not in BACKGROUNDS:
        raise ValueError(f"unsupported X-mode background: {background}")
    return f"rays_projected_x_{background}_part0.npz"


def _load_x_ray(output_dir, background="smooth"):
    ray_file = Path(output_dir) / _ray_name(background)
    with np.load(ray_file, allow_pickle=False) as data:
        ray = {key: data[key].copy() for key in data.files}
    if str(ray["branch"].item()) != "X":
        raise ValueError("PH initial ray must be the actual X branch")
    if background != "smooth" and "background" not in ray:
        raise ValueError("X ray lacks its background identity")
    if "background" in ray and str(ray["background"].item()) != background:
        raise ValueError("X ray background does not match the requested Provider")
    position, wavevector = ray["trajectory_ecef_km"], ray["wavevector_ecef_rad_km"]
    if position.shape != wavevector.shape or position.ndim != 2 or position.shape[1] != 3:
        raise ValueError("X position and wavevector trajectory shapes are inconsistent")
    if len(ray["path_km"]) != len(position) or len(ray["group_time_s"]) != len(position):
        raise ValueError("X ray path, position and time lengths differ")
    if not all(np.isfinite(ray[key]).all() for key in ("path_km", "trajectory_ecef_km", "wavevector_ecef_rad_km", "group_time_s", "launch_position", "launch_k", "rx_center")):
        raise ValueError("X ray contains non-finite input")
    if not np.all(np.diff(ray["path_km"]) > 0):
        raise ValueError("X geometric path must increase")
    np.testing.assert_allclose(ray["launch_position"], position[0], rtol=0, atol=1.e-10)
    np.testing.assert_allclose(ray["launch_k"], wavevector[0], rtol=0, atol=1.e-10)
    with np.load(S4Y_OUT / "rays_projected_o_smooth_part0.npz", allow_pickle=False) as reference:
        np.testing.assert_allclose(ray["launch_position"], reference["launch_position"], rtol=0, atol=1.e-10)
        np.testing.assert_allclose(ray["rx_center"], reference["rx_center"], rtol=0, atol=1.e-10)
    return ray


def _background_model(background):
    if background == "bubble05":
        from .s5b_background import bubble_model
        case, model, smooth, bubble_meta = bubble_model(delta_max=.05)
        background_parameters = bubble_meta
    else:
        case, model, background_parameters = _case_model(background)
        _, smooth, _ = _case_model("smooth")
        bubble_meta = None
    return case, model, smooth, bubble_meta, background_parameters


def _verify_ray_contract(background, ray, case, model):
    if background == "smooth" and "medium_contract_json" not in ray:
        return "legacy_s5c_smooth_contract"
    from .s5c_modes import x_context
    from .s5d_contract import _provider_contract, check_contract, ray_contract
    case_x, model_x, frozen, source, aperture, _ = x_context(background=background)
    expected = ray_contract(background, case_x, model_x, frozen, source, aperture)
    if "medium_contract_json" not in ray:
        raise ValueError("X ray lacks its physical medium/source/RX contract")
    check_contract(ray["medium_contract_json"].item(), expected, context=background)
    if asdict(case) != expected["case"] or _provider_contract(model.provider) != expected["provider"]:
        raise ValueError("PH Provider or case differs from the actual X-ray contract")
    np.testing.assert_array_equal(model.geomagnetic_provider.b_ecef_T, expected["model"]["B_ecef_T"])
    if model.collision_s != expected["model"]["collision_s"] or model.plasma_coefficient != expected["model"]["plasma_coefficient_si"]:
        raise ValueError("PH collision or plasma coefficient differs from X-ray contract")
    return "full_s5d_ray_and_ph_provider_contract_match"


def _ne_grid(case, model, gp):
    lat = gp[0] + gp[1] * np.arange(int(gp[2]))
    lon = gp[3] + gp[4] * np.arange(int(gp[5]))
    height = gp[6] + gp[7] * np.arange(int(gp[8]))
    ne = np.empty((len(lat), len(lon), len(height)))
    for first in range(0, len(lat), 8):
        a, b, h = np.meshgrid(np.deg2rad(lat[first:first+8]), np.deg2rad(lon), height, indexing="ij")
        radius = case.earth_radius_km + h
        points = np.stack((radius*np.cos(a)*np.cos(b), radius*np.cos(a)*np.sin(b), radius*np.sin(a)), axis=-1)
        ne[first:first+8] = _batch_ne(case, model.provider, points) / 1.e6
    return lat, lon, height, ne


def build_input(output_dir=ROOT_OUT, background="smooth"):
    output_dir = Path(output_dir)
    ray = _load_x_ray(output_dir, background)
    case, model, smooth, bubble_meta, background_parameters = _background_model(background)
    contract_status = _verify_ray_contract(background, ray, case, model)
    if case.frequency_mhz != 8. or case.earth_radius_km != 6371. or model.collision_s != 0.:
        raise ValueError("S5c comparison requires the specified 8 MHz, 6371 km, zero-collision medium")
    np.testing.assert_allclose(model.plasma_coefficient, PH_C, rtol=0, atol=1.e-12)
    keys = ("collision_Hz", "iono_grid_parms", "geomag_grid_parms", "Bx_T", "By_T", "Bz_T", "tol")
    data = {key: value for key, value in loadmat(GRID_SOURCE, variable_names=keys).items() if not key.startswith("__")}
    gp = data["iono_grid_parms"].ravel()
    lat, lon, height, ne = _ne_grid(case, model, gp)
    if not np.isfinite(ne).all() or np.any(ne < 0) or not np.all(data["collision_Hz"] == model.collision_s):
        raise ValueError("PH Ne or collision grid is invalid")
    rng = np.random.default_rng(731)
    sample = rng.integers([0, 0, 0], list(ne.shape), size=(64, 3))
    if bubble_meta is not None:
        center = np.asarray(bubble_meta["center_ecef_km"])
        r_center = np.linalg.norm(center)
        center_lat = np.rad2deg(np.arcsin(center[2] / r_center))
        center_lon = np.rad2deg(np.arctan2(center[1], center[0]))
        target = np.array([np.argmin(abs(lat - center_lat)), np.argmin(abs(lon - center_lon)),
                           np.argmin(abs(height - (r_center - case.earth_radius_km)))])
    else:
        target = np.array(np.unravel_index(np.argmax(ne), ne.shape))
    sample = np.vstack((sample, target))
    errors = []
    for i, j, k in sample:
        value = model.provider.get_Ne_geocentric(lat[i], lon[j], height[k], t=case.medium_time_s) / 1.e6
        errors.append(abs(ne[i, j, k] - value))
    grid_error = float(max(errors) / max(np.max(ne), 1.))
    if grid_error > 1.e-10:
        raise ValueError("PH Ne grid disagrees with the actual background Provider")
    i, j, k = target
    smooth_target = smooth.provider.get_Ne_geocentric(lat[i], lon[j], height[k], t=case.medium_time_s) / 1.e6
    target_delta = float(ne[i, j, k] - smooth_target)
    magnetic = model.geomagnetic_provider.get_B_ecef_T(ray["launch_position"], t=case.medium_time_s)
    for coordinate, component in zip(("Bx_T", "By_T", "Bz_T"), magnetic):
        np.testing.assert_allclose(data[coordinate], component, rtol=0, atol=1.e-16)
    gyro, direction = model._magnetic_field(ray["launch_position"], t=case.medium_time_s)
    np.testing.assert_allclose(gyro, PH_G * np.linalg.norm(magnetic), rtol=1.e-12, atol=1.e-14)
    np.testing.assert_allclose(direction, magnetic / np.linalg.norm(magnetic), rtol=0, atol=1.e-12)
    data.update({"initial_position_km": ray["launch_position"][None, :],
                 "initial_p": (ray["launch_k"] / K0_RAD_KM)[None, :], "ne_cm3": ne,
                 "frequency_mhz": case.frequency_mhz, "earth_radius_km": case.earth_radius_km,
                 "ox_mode": -1., "rx_center_ecef_km": ray["rx_center"][None, :],
                 "background_key": background})
    out = output_dir / "pharlap"
    out.mkdir(parents=True, exist_ok=True)
    savemat(out / "pharlap_input.mat", data, do_compression=True)
    metadata = {
        "background": f"{background} Provider", "background_key": background,
        "mode": "X", "ph_ox_mode": -1,
        "frequency_mhz": case.frequency_mhz, "earth_radius_km": case.earth_radius_km,
        "collision_Hz": model.collision_s, "medium_time_s": case.medium_time_s,
        "chapman": {"fof2_mhz": case.fof2_mhz, "hmf2_km": case.hmf2_km, "ymf2_km": case.ymf2_km},
        "background_parameters": background_parameters,
        "plasma_coefficient_si": PH_C, "gyro_mhz_per_t": PH_G,
        "magnetic_field_ecef_T": np.asarray(magnetic).tolist(), "ionosphere_grid": gp.tolist(),
        "grid_shape": list(ne.shape), "scalar_grid_samples_checked": len(sample),
        "scalar_grid_max_abs_over_peak": grid_error,
        "target_grid_index": target.tolist(), "target_delta_ne_cm3_vs_smooth": target_delta,
        "ray_physical_contract_status": contract_status,
        "initial_position_km": ray["launch_position"].tolist(),
        "initial_wavevector_rad_km": ray["launch_k"].tolist(),
        "initial_ph_p": (ray["launch_k"] / K0_RAD_KM).tolist(),
        "initial_ph_p_definition": "actual phase wavevector divided by vacuum k0, not group direction",
        "rx_center_ecef_km": ray["rx_center"].tolist(),
        "ray_input": str((output_dir / _ray_name(background)).resolve()), "grid_definition": str(GRID_SOURCE.resolve()),
    }
    (out / "input_metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("S5C_PH_INPUT", json.dumps(metadata), flush=True)
    return metadata


def _verify_saved_input(out, background, ray, case, model):
    keys = ("ne_cm3", "collision_Hz", "iono_grid_parms", "geomag_grid_parms", "Bx_T", "By_T", "Bz_T", "tol",
            "initial_position_km", "initial_p", "rx_center_ecef_km", "frequency_mhz", "earth_radius_km", "ox_mode", "background_key")
    data = loadmat(out / "pharlap_input.mat", variable_names=keys)
    reference = loadmat(GRID_SOURCE, variable_names=("iono_grid_parms", "geomag_grid_parms", "tol"))
    for key in ("iono_grid_parms", "geomag_grid_parms", "tol"):
        np.testing.assert_array_equal(data[key], reference[key])
    input_background = str(data["background_key"].item()) if "background_key" in data else "smooth"
    if input_background != background or float(data["ox_mode"].item()) != -1.:
        raise ValueError("saved PH input has the wrong background or O/X mode")
    if float(data["frequency_mhz"].item()) != case.frequency_mhz or float(data["earth_radius_km"].item()) != case.earth_radius_km:
        raise ValueError("saved PH frequency or Earth radius differs from the X ray")
    np.testing.assert_array_equal(data["initial_position_km"].ravel(), ray["launch_position"])
    np.testing.assert_array_equal(data["initial_p"].ravel(), ray["launch_k"] / K0_RAD_KM)
    np.testing.assert_array_equal(data["rx_center_ecef_km"].ravel(), ray["rx_center"])
    if not np.all(data["collision_Hz"] == model.collision_s):
        raise ValueError("saved PH collisions differ from the X ray")
    magnetic = model.geomagnetic_provider.get_B_ecef_T(ray["launch_position"], t=case.medium_time_s)
    for key, component in zip(("Bx_T", "By_T", "Bz_T"), magnetic):
        np.testing.assert_allclose(data[key], component, rtol=0, atol=1.e-16)
    _, _, _, expected_ne = _ne_grid(case, model, data["iono_grid_parms"].ravel())
    if data["ne_cm3"].shape != expected_ne.shape or not np.isfinite(data["ne_cm3"]).all():
        raise ValueError("saved PH electron-density grid is invalid")
    error = float(np.max(np.abs(data["ne_cm3"] - expected_ne)) / max(np.max(expected_ne), 1.))
    if error > 1.e-12:
        raise ValueError("saved PH Ne grid differs from the actual X-ray Provider")
    return {"full_grid_max_abs_over_peak": error, "grid_nodes_checked": int(expected_ne.size),
            "source_X_wavevector_rx_frequency_earth_B_collision": "matched"}


def compare(output_dir=ROOT_OUT, background="smooth"):
    output_dir = Path(output_dir)
    out = output_dir / "pharlap"
    ray = _load_x_ray(output_dir, background)
    metadata = json.loads((out / "input_metadata.json").read_text(encoding="utf-8"))
    if metadata.get("background_key", "smooth") != background:
        raise ValueError("PH input background does not match the requested X ray")
    case, model, _, _, _ = _background_model(background)
    contract_status = _verify_ray_contract(background, ray, case, model)
    input_check = _verify_saved_input(out, background, ray, case, model)
    input_check["ray_physical_contract_status"] = contract_status
    ah = {"s_km": ray["path_km"], "pos_km": ray["trajectory_ecef_km"],
          "k_rad_km": ray["wavevector_ecef_rad_km"], "group_time_s": ray["group_time_s"]}
    ph = pharlap.read_ph(out / f"ph_x_{background}_native.mat")
    metrics, arrays = compare_paths(ah, ph, ray["rx_center"])
    result = {"background": f"{background} Provider sampled on full PH grid", "background_key": background, "mode": "X",
              "comparison": "same physical source position, X initial wavevector and RX plane; full medium",
              "ph_label": ph["label"], "input_consistency": input_check, "metrics": metrics,
              "path_max_below_5m": bool(metrics["path_max_m"] < 5.)}
    np.savez_compressed(out / "comparison.npz", **arrays)
    (out / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("S5C_PH_COMPARISON", json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("input", "compare"))
    parser.add_argument("--output-dir", type=Path, default=ROOT_OUT)
    parser.add_argument("--background", choices=BACKGROUNDS, default="smooth")
    args = parser.parse_args()
    if args.stage == "input":
        build_input(args.output_dir, args.background)
        return 0
    return 0 if compare(args.output_dir, args.background)["path_max_below_5m"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
