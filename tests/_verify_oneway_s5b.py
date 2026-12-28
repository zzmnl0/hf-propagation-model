"""Recheck S5b saved full-path, density, window and coherent results."""
import argparse
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.io import loadmat
from ray_wave_oneway.s5b_background import OUT, S4Y_OUT, bubble_model
from ray_wave_oneway.s4y_fullpath import _case_model
from ray_wave_oneway.ecef_tid05_corrected import _batch_ne
from ray_wave_oneway.s4y_pharlap import K0_RAD_KM


def main(output_dir=OUT):
    output_dir = Path(output_dir)
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["density_checks"]["pass"]
    assert all(item["pass"] for item in summary["acceptance_checks"].values())
    rows = summary["rays"]["rays"]
    assert len(rows) == 9 and all(row["peak_normalized_density_change"] > 1e-6 for row in rows)
    zero = summary["rays"]["zero_depletion_vs_smooth"]
    assert max(abs(value) for value in zero.values()) < 1e-10
    checks = summary["operator_verification"]
    assert checks["incident_reconstruction_max_abs"] < 1e-12
    assert checks["delta_field_reconstruction_max_abs"] < 1e-12
    assert checks["rx_integral_reconstruction_abs"] < 1e-12
    assert checks["zero_scatter_delta_abs"] < 1e-12
    assert checks["zero_scatter_operator_max_abs"] < 1e-12
    assert checks["zero_scatter_background_abs_difference"] < 1e-12
    assert max(checks["common_source_max_abs_difference"].values()) == 0.
    power = summary["coherent_budget"]
    np.testing.assert_allclose(power["power_total_W"], power["power_bg_W"] + power["power_delta_W"] +
                               power["power_cross_W"], rtol=1e-12, atol=1e-14)
    assert abs(power["loss_closure_residual_dB"]) < 1e-12
    for i in range(9):
        with np.load(output_dir / f"rays_projected_o_bubble_part{i}.npz", allow_pickle=False) as ray, np.load(
                S4Y_OUT / f"rays_projected_o_smooth_part{i}.npz", allow_pickle=False) as reference:
            np.testing.assert_allclose(ray["launch_position"], reference["launch_position"], rtol=0, atol=1e-11)
            np.testing.assert_allclose(ray["launch_k"], reference["launch_k"], rtol=0, atol=1e-8)
            np.testing.assert_allclose(ray["rx_center"], reference["rx_center"], rtol=0, atol=1e-11)
            normal = -ray["rx_center"]/np.linalg.norm(ray["rx_center"])
            assert abs(float((ray["endpoint_ecef_km"]-ray["rx_center"]) @ normal)) < 1e-7
            assert float(ray["max_step_km"]) == .5

    # Verify that the PH input really contains this bubble Provider at new,
    # independently selected grid nodes and the identical launch state.
    data = loadmat(output_dir / "pharlap/pharlap_input.mat")
    gp = data["iono_grid_parms"].ravel()
    case, model, _, _ = bubble_model()
    rng = np.random.default_rng(119)
    errors = []
    for index in rng.integers([0, 0, 0], data["ne_cm3"].shape, size=(24, 3)):
        i, j, k = index
        lat, lon, h = gp[0]+gp[1]*i, gp[3]+gp[4]*j, gp[6]+gp[7]*k
        expected = model.provider.get_Ne_geocentric(lat, lon, h, t=case.medium_time_s)/1e6
        errors.append(abs(data["ne_cm3"][i, j, k]-expected))
    assert max(errors)/np.max(data["ne_cm3"]) < 1e-10
    assert case.earth_radius_km == 6371. and np.max(np.abs(data["collision_Hz"])) == 0.
    magnetic_field = model.geomagnetic_provider.get_B_ecef_T(np.array([case.earth_radius_km, 0., 0.]),
                                                             t=case.medium_time_s)
    for field_name, expected in zip(("Bx_T", "By_T", "Bz_T"), magnetic_field):
        np.testing.assert_allclose(data[field_name], expected, rtol=0, atol=1e-16)
    with np.load(output_dir / "rays_projected_o_bubble_part0.npz", allow_pickle=False) as ray:
        np.testing.assert_allclose(data["initial_position_km"].ravel(), ray["launch_position"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(data["initial_p"].ravel(), ray["launch_k"]/K0_RAD_KM, rtol=0, atol=1e-15)
    tid_case, tid, _ = _case_model("tid05")
    with np.load(S4Y_OUT / "rays_projected_o_smooth_part0.npz", allow_pickle=False) as ray:
        points = ray["trajectory_ecef_km"][::25]
    tid_scalar = np.array([tid.provider.get_Ne_ecef(p, tid_case.earth_radius_km, t=tid_case.medium_time_s)
                           for p in points])
    tid_batch = _batch_ne(tid_case, tid.provider, points)
    assert np.max(np.abs(tid_scalar-tid_batch))/np.max(tid_scalar) < 1e-10
    ph_path = output_dir / "pharlap/comparison.json"
    if ph_path.exists():
        ph = json.loads(ph_path.read_text(encoding="utf-8"))
        assert ph["ph_label"] == 1 and ph["path_max_below_5m"]
        ph_status = "PASS"
    else:
        ph_status = "NOT_RUN"
    print("S5B_CHECKS PASS; PHARLAP", ph_status, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    main(parser.parse_args().output_dir)
