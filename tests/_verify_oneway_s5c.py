"""Recheck X branch, fixed-port window and matched PHaRLAP evidence."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.io import loadmat

from ray_wave_oneway.s4y_fullpath import OUT as S4Y_OUT, _case_model, frozen_fullpath_contract, ground_source
from ray_wave_oneway.s4y_pharlap import K0_RAD_KM
from ray_wave_oneway.s5c_modes import OUT, x_context


def main(output_dir=OUT):
    output_dir = Path(output_dir)
    read = lambda name: json.loads((output_dir / name).read_text(encoding="utf-8"))
    result, src, diag = read("summary.json"), read("x_source.json"), read("branch_diagnostics.json")
    assert result["branch"] == result["receive_branch"] == "X"
    assert all(item["pass"] for item in result["acceptance_checks"].values())
    assert src["branch"] == "X" and abs(src["source_power_W"]-1.) < 1e-10
    assert src["X_spectral_power_W"] > .99 and src["O_spectral_power_W"] < 1e-10
    assert abs(src["X_spectral_power_W"]+src["O_spectral_power_W"]-src["source_power_W"]) < 1e-10
    assert max(x["normalized_X_residual"] for x in diag["native_dispersion"]) < 1e-10
    assert min(x["normalized_O_residual"] for x in diag["native_dispersion"]) > 1e-5
    assert min(x["X_E_overlap"] for x in diag["beam_maxwell"]) > .99
    assert max(x["maxwell_relative_residual"] for x in diag["beam_maxwell"]) < 1e-6
    assert abs(result["beam"]["rx_template"]["flux_W"]-1.) < 1e-10
    assert result["beam"]["rx_template"]["reference_X_overlap"] > .99
    assert result["beam"]["rx_template"]["reference_O_overlap"] < .05
    for val in result["operator_verification"].values():
        assert abs(val) < 1e-12
    p = result["coherent_budget"]
    np.testing.assert_allclose(p["power_total_W"], p["power_bg_W"]+p["power_delta_W"]+p["power_cross_W"],
                               rtol=1e-12, atol=1e-14)
    assert abs(p["loss_closure_residual_dB"]) < 1e-12
    pr = result["power_change_resolution"]
    assert pr["sign_resolved_by_budget"] == (abs(pr["estimated_change_W"]) > pr["absolute_error_bound_W"])
    case, model, frozen, source, _, _ = x_context()
    _, smooth, _ = _case_model("smooth")
    old_source = ground_source(case, frozen_fullpath_contract(), smooth)
    np.testing.assert_allclose(source.origin_ecef_km, old_source.origin_ecef_km, rtol=0, atol=1e-12)
    np.testing.assert_allclose(source.basis_ecef, old_source.basis_ecef, rtol=0, atol=1e-12)
    np.testing.assert_allclose(source.initial_complex_hessian_rad_m2, old_source.initial_complex_hessian_rad_m2,
                               rtol=0, atol=1e-14)
    np.testing.assert_allclose(source.initial_linear_rad_m, old_source.initial_linear_rad_m, rtol=0, atol=1e-14)
    assert len(result["rays"]["rays"]) == 9
    for i in range(9):
        with np.load(output_dir / f"rays_projected_x_smooth_part{i}.npz", allow_pickle=False) as ray:
            assert str(ray["branch"]) == "X" and float(ray["max_step_km"]) == .5
            np.testing.assert_allclose(ray["rx_center"], frozen["rx"]["center_ecef_km"], rtol=0, atol=1e-11)
            normal = frozen["rx"]["basis_ecef"][:,0]
            assert abs(float((ray["endpoint_ecef_km"]-ray["rx_center"])@normal)) < 1e-7
    ph = result["pharlap"]
    assert ph["mode"] == "X" and ph["ph_label"] == 1 and ph["metrics"]["path_max_m"] < 5.
    meta = read("pharlap/input_metadata.json")
    assert meta["mode"] == "X" and meta["ph_ox_mode"] == -1
    assert meta["earth_radius_km"] == 6371. and meta["frequency_mhz"] == 8. and meta["collision_Hz"] == 0.
    ph_input = loadmat(output_dir / "pharlap/pharlap_input.mat", variable_names=("initial_position_km","initial_p"))
    with np.load(output_dir / "rays_projected_x_smooth_part0.npz", allow_pickle=False) as ray:
        np.testing.assert_allclose(ph_input["initial_position_km"].ravel(), ray["launch_position"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(ph_input["initial_p"].ravel(), ray["launch_k"]/K0_RAD_KM, rtol=0, atol=1e-15)
    old = S4Y_OUT / "case_smooth_g31_s40_src51.npz"
    regression = output_dir / "o_regression/case_smooth_g31_s40_src51.npz"
    with np.load(old, allow_pickle=False) as a, np.load(regression, allow_pickle=False) as b:
        for key in ("H_bg", "delta_H", "H_total", "window_S", "window_S0", "window_incident", "window_delta_field"):
            np.testing.assert_array_equal(a[key], b[key])
    print("S5C_CHECKS PASS; X_PHARLAP PASS; O_REGRESSION PASS; POWER_CHANGE_SIGN",
          "RESOLVED" if pr["sign_resolved_by_budget"] else "UNRESOLVED", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    main(parser.parse_args().output_dir)
