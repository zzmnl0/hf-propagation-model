"""PHaRLAP validation of the actual S4y source-to-fixed-RX paths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.constants import c
from scipy.interpolate import CubicSpline
from scipy.io import loadmat, savemat

from . import pharlap_validation as pharlap
from .full_path_validation import PH_C, PH_G, _plane_state


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "output2/ray_wave_oneway/s4/s4y_fullpath"
OUT = SOURCE / "pharlap"
GRID_SOURCE = ROOT / "output2/ray_wave_oneway/full_path_validation_20261109/pharlap_input.mat"
NAMES = ("smooth", "tid01", "tid05")
K0_RAD_KM = 2 * np.pi * 8e6 / c * 1000


def read_ah(name):
    with np.load(SOURCE / f"rays_projected_o_{name}_part0.npz", allow_pickle=False) as file:
        data = {key: file[key].copy() for key in file.files}
    ray = {"s_km": data["path_km"], "pos_km": data["trajectory_ecef_km"],
           "k_rad_km": data["wavevector_ecef_rad_km"], "group_time_s": data["group_time_s"]}
    np.testing.assert_allclose(ray["pos_km"][0], data["launch_position"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(ray["k_rad_km"][0], data["launch_k"], rtol=0, atol=1e-10)
    assert np.all(np.diff(ray["s_km"]) > 0)
    return ray, data["rx_center"]


def run_pharlap():
    inputs = {key: value for key, value in loadmat(GRID_SOURCE).items() if not key.startswith("__")}
    rays = [read_ah(name)[0] for name in NAMES]
    inputs["initial_position_km"] = np.array([ray["pos_km"][0] for ray in rays])
    inputs["initial_p"] = np.array([ray["k_rad_km"][0] / K0_RAD_KM for ray in rays])
    OUT.mkdir(parents=True, exist_ok=True)
    savemat(OUT / "pharlap_input.mat", inputs, do_compression=True)
    previous_out = pharlap.OUT
    try:
        pharlap.OUT = OUT
        pharlap.run_matlab()
    finally:
        pharlap.OUT = previous_out


def compare_paths(ah, ph, rx_center):
    """Align native geometric lengths and intersect the same fixed RX plane."""
    np.testing.assert_allclose(ah["pos_km"][0], ph["pos"][0], rtol=0, atol=1e-8)
    np.testing.assert_allclose(ah["k_rad_km"][0] / K0_RAD_KM, ph["p"][0], rtol=0, atol=1e-12)
    if ph["label"] != 1:
        raise ValueError(f"PHaRLAP failed to return to ground, label={ph['label']}")
    ph_s = ph["geometric_km"] - ph["geometric_km"][0]
    assert np.all(np.diff(ph_s) > 0)
    ph_ray = {"s_km": ph_s, "pos_km": ph["pos"], "k_rad_km": ph["p"] * K0_RAD_KM,
              "group_time_s": ph["group_s"]}
    normal = -rx_center / np.linalg.norm(rx_center)
    ah_rx = _plane_state(ah, rx_center, normal)
    ph_rx = _plane_state(ph_ray, rx_center, normal)
    common = np.linspace(0, min(ah_rx["s_km"], ph_rx["s_km"]), 1501)
    ah_aligned = CubicSpline(ah["s_km"], ah["pos_km"], axis=0)(common)
    ph_aligned = pharlap.interp_vec(ph_s, ph["pos"], common)
    error = np.linalg.norm(1000 * (ah_aligned - ph_aligned), axis=1)
    ah_az, ah_el = pharlap.arrival(ah_rx["pos_km"], ah_rx["k_rad_km"])
    ph_az, ph_el = pharlap.arrival(ph_rx["pos_km"], ph_rx["k_rad_km"])
    ah_mask = ah["s_km"] <= ah_rx["s_km"] + 1e-9
    ph_mask = ph_s <= ph_rx["s_km"] + 1e-9
    metrics = {
        "path_rms_m": float(np.sqrt(np.mean(error ** 2))),
        "path_max_m": float(error.max()),
        "rx_plane_position_difference_m": float(np.linalg.norm(ah_rx["pos_km"] - ph_rx["pos_km"]) * 1000),
        "rx_plane_group_delay_difference_us": float((ah_rx["time_s"] - ph_rx["time_s"]) * 1e6),
        "rx_plane_geometric_length_difference_m": float((ah_rx["s_km"] - ph_rx["s_km"]) * 1000),
        "apex_height_error_m": 1000 * (pharlap.apex(ah["pos_km"][ah_mask], 6371.)
                                          - pharlap.apex(ph["pos"][ph_mask], 6371.)),
        "arrival_phase_az_difference_deg": float((ah_az - ph_az + 180) % 360 - 180),
        "arrival_phase_el_difference_deg": float(ah_el - ph_el),
        "ah_group_time_s": ah_rx["time_s"], "ph_group_time_s": ph_rx["time_s"],
        "ah_geometric_length_km": ah_rx["s_km"], "ph_geometric_length_km": ph_rx["s_km"],
    }
    before_rx = ph_s < ph_rx["s_km"]
    arrays = {"common_s_km": common, "ah_aligned_ecef_km": ah_aligned,
              "ph_aligned_ecef_km": ph_aligned, "error_norm_m": error,
              "ah_path_ecef_km": ah["pos_km"], "ah_path_s_km": ah["s_km"],
              "ph_path_ecef_km": np.vstack((ph["pos"][before_rx], ph_rx["pos_km"])),
              "ph_path_s_km": np.r_[ph_s[before_rx], ph_rx["s_km"]],
              "ah_rx_ecef_km": ah_rx["pos_km"], "ph_rx_ecef_km": ph_rx["pos_km"]}
    return metrics, arrays


def analyze():
    records, arrays = {}, {}
    for name in NAMES:
        ah, rx_center = read_ah(name)
        ph = pharlap.read_ph(OUT / f"ph_{name}_native.mat")
        metrics, case_arrays = compare_paths(ah, ph, rx_center)
        launch_az, launch_el = pharlap.arrival(ah["pos_km"][0], -ah["k_rad_km"][0])
        records[name] = {"metrics": metrics, "launch_position_ecef_km": ah["pos_km"][0].tolist(),
                         "launch_k_ecef_rad_km": ah["k_rad_km"][0].tolist(),
                         "launch_phase_azimuth_deg": launch_az, "launch_phase_elevation_deg": launch_el,
                         "rx_center_ecef_km": rx_center.tolist(), "ph_label": ph["label"]}
        arrays.update({name + "_" + key: value for key, value in case_arrays.items()})
        print("S4Y_PH_COMPARE", name, "RMS_m", metrics["path_rms_m"], flush=True)
    summary = {
        "task": "AH3D-ONEWAY-HYBRID-20261105", "stage": "S4y",
        "path_scope": "actual projected-O source aperture to the same fixed RX plane",
        "earth_radius_km": 6371., "frequency_mhz": 8., "mode": "O", "collision_hz": 0.,
        "plasma_coefficient_si": PH_C, "gyro_mhz_per_t": PH_G,
        "medium_grid_source": str(GRID_SOURCE.relative_to(ROOT)),
        "ne_grid_km": [0., 300., .75], "ph_tolerance": [1e-8, .01, 1.],
        "alignment": "native integrated geometric length, AH cubic and PH linear position interpolation",
        "error_scope": "combined medium-grid, integration and trajectory representation differences",
        "delay_conversion_c_m_s": c, "cases": records,
    }
    np.savez_compressed(OUT / "results.npz", **arrays)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("ph", "analyze", "all"))
    args = parser.parse_args()
    if args.stage in ("ph", "all"):
        run_pharlap()
    if args.stage in ("analyze", "all"):
        analyze()


if __name__ == "__main__":
    main()
