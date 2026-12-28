"""Check the matched AH/PH comparison artifacts and observable identities."""
from pathlib import Path
import sys
import json
import numpy as np
from scipy.constants import c
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway import pharlap_validation as pv


def main():
    root = Path(__file__).resolve().parents[1] / "output2/ray_wave_oneway/pharlap_validation_20261109/matched_primary"
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    arrays = np.load(root / "results.npz", allow_pickle=False)
    assert summary["medium"]["earth_radius_km"] == 6371.
    assert summary["medium"]["frequency_mhz"] == 8.
    assert summary["medium"]["tol"] == [1e-8, .01, 1.]
    for name, record in summary["cases"].items():
        metrics = record["metrics"]
        ah = arrays[f"{name}_ah_ecef_km"]
        ph = arrays[f"{name}_ph_segment_ecef_km"]
        err = arrays[f"{name}_position_error_norm_m"]
        aligned = (arrays[f"{name}_ah_aligned_ecef_km"]
                   - arrays[f"{name}_ph_aligned_ecef_km"]) * 1000.
        np.testing.assert_allclose(err, np.linalg.norm(aligned, axis=1), rtol=1e-11, atol=1e-10)
        np.testing.assert_allclose(metrics["path_rms_m"], np.sqrt(np.mean(err ** 2)), rtol=1e-13)
        np.testing.assert_allclose(metrics["path_max_m"], np.max(err), rtol=1e-13)
        np.testing.assert_allclose(metrics["end_plane_error_m"], np.linalg.norm(ah[-1]-ph[-1])*1000., rtol=1e-9)
        np.testing.assert_allclose(metrics["rx_intersection_error_m"],
            np.linalg.norm(arrays[f"{name}_ah_rx_intersection_ecef_km"]
                           - arrays[f"{name}_ph_rx_intersection_ecef_km"])*1000., rtol=1e-9)
        segment_delay = (arrays[f"{name}_ah_group_time_s"][-1]
                         - arrays[f"{name}_ph_segment_group_time_s"][-1]) * 1e6
        np.testing.assert_allclose(metrics["group_delay_segment_error_us"], segment_delay, atol=1e-10)
        plane = record["plane_contract"]
        ah_total = (arrays[f"{name}_ah_group_time_s"][-1]
                    + (plane["low_layer_tx_km"] + plane["low_layer_rx_ah_km"]) * 1000. / c)
        ph_total = (arrays[f"{name}_ph_segment_group_time_s"][-1]
                    + (plane["low_layer_tx_km"] + plane["low_layer_rx_ph_km"]) * 1000. / c)
        np.testing.assert_allclose([metrics["group_delay_total_ah_ms"], metrics["group_delay_total_ph_ms"]],
                                   [ah_total * 1000., ph_total * 1000.], atol=1e-10)
        np.testing.assert_allclose(metrics["group_delay_total_error_us"], (ah_total-ph_total)*1e6,
                                   atol=1e-10)
        raw = loadmat(root / f"ph_{name}_native.mat", simplify_cells=True)
        initial = raw["initial"]
        initial_pos = np.array([initial[k] for k in ("pos_x", "pos_y", "pos_z")]) / 1000.
        initial_p = np.array([initial[k] for k in ("dir_x", "dir_y", "dir_z")])
        np.testing.assert_allclose(initial_pos, ah[0], rtol=0, atol=1e-9)
        np.testing.assert_allclose(initial_p, record["start_state"]["ph_dir_k_over_k0"], rtol=0, atol=1e-15)
        ah_az, ah_el = pv.arrival(arrays[f"{name}_ah_rx_intersection_ecef_km"], arrays[f"{name}_ah_phase_k_rad_m"][-1])
        ph_az, ph_el = pv.arrival(arrays[f"{name}_ph_rx_intersection_ecef_km"], arrays[f"{name}_ph_segment_p"][-1])
        np.testing.assert_allclose([ah_az, ph_az, ah_el, ph_el],
            [metrics["arrival_az_ah_deg"], metrics["arrival_az_ph_deg"],
             metrics["arrival_el_ah_deg"], metrics["arrival_el_ph_deg"]], atol=1e-10)
        assert record["ph_stop"]["ray_label"] == 1
        print(f"PASS {name}: metrics, entrance state, exit/RX and delay agree")
    print("PASS S4W comparison artifact identities")


if __name__ == "__main__":
    main()
