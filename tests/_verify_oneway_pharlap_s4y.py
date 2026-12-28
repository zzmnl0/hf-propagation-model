"""Check actual-source and medium contracts of the complete S4y PH comparison."""

from pathlib import Path
import json
import sys

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway import s4y_pharlap as study


def main():
    summary = json.loads((study.OUT / "summary.json").read_text(encoding="utf-8"))
    old_input = loadmat(study.GRID_SOURCE)
    current = loadmat(study.OUT / "pharlap_input.mat")
    for key in ("ne_cm3", "collision_Hz", "Bx_T", "By_T", "Bz_T", "iono_grid_parms", "geomag_grid_parms", "tol"):
        np.testing.assert_array_equal(current[key], old_input[key])
    assert summary["earth_radius_km"] == 6371.
    assert summary["frequency_mhz"] == 8.
    assert summary["plasma_coefficient_si"] == study.PH_C
    assert summary["gyro_mhz_per_t"] == study.PH_G
    with np.load(study.OUT / "results.npz", allow_pickle=False) as data:
        for i, name in enumerate(study.NAMES):
            ah, rx = study.read_ah(name)
            np.testing.assert_array_equal(current["initial_position_km"][i], ah["pos_km"][0])
            np.testing.assert_allclose(current["initial_p"][i], ah["k_rad_km"][0] / study.K0_RAD_KM, rtol=0, atol=1e-15)
            ph = study.pharlap.read_ph(study.OUT / f"ph_{name}_native.mat")
            metrics, arrays = study.compare_paths(ah, ph, rx)
            for key, value in metrics.items():
                np.testing.assert_allclose(value, summary["cases"][name]["metrics"][key], rtol=1e-12, atol=1e-12)
            for key, value in arrays.items():
                np.testing.assert_allclose(value, data[name + "_" + key], rtol=1e-12, atol=1e-12)
            error = np.linalg.norm(1000 * (data[name + "_ah_aligned_ecef_km"]
                                          - data[name + "_ph_aligned_ecef_km"]), axis=1)
            np.testing.assert_allclose(np.sqrt(np.mean(error ** 2)), metrics["path_rms_m"])
            np.testing.assert_allclose(error.max(), metrics["path_max_m"])
            assert metrics["path_max_m"] < 5.
            print("PASS", name, "actual O source, common medium and complete fixed-RX path")
    print("PASS S4Y PH artifact and contract checks")


if __name__ == "__main__":
    main()
