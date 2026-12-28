"""Rebuild saved full-path window responses and check the published budget."""
from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.s4y_fullpath import CASES, OUT, _load_full_path
from ray_wave_oneway.s4y_receiver import fixed_receiver, forward_receiver_kernel
from ray_wave_oneway.ecef_receiver_integral import grid_integral


def main():
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    with np.load(OUT / "source_smooth.npz", allow_pickle=False) as saved:
        common_source = {key: saved[key].copy() for key in
                         ("coordinates_m", "electric_ecef_V_m", "magnetic_ecef_A_m")}
    for name in CASES:
        with np.load(OUT / f"source_{name}.npz", allow_pickle=False) as source:
            for key, reference in common_source.items():
                np.testing.assert_allclose(source[key], reference, rtol=0, atol=0)

        case = summary["cases"][name]
        path = _load_full_path(name)
        beam, arrays = path["beam"], path["arrays"]
        rx = fixed_receiver(beam, arrays, path["rx_geometry"])
        kernel = forward_receiver_kernel(beam, arrays, path["window_index"], rx)
        with np.load(case["results_file"], allow_pickle=False) as data:
            incident = data["window_incident"]
            incoming = data["window_incident_left"]
            middle = np.einsum("...ij,...j->...i", data["window_left_to_mid"], incoming)
            np.testing.assert_allclose(middle[..., 0], incident, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(middle[..., 1], 0., rtol=0, atol=1e-12)
            transfer = data["window_S"] - data["window_S0"]
            right = np.einsum("...ij,...j->...i", transfer[..., 2:, :2], incoming)
            recovered = np.linalg.solve(data["window_right_to_mid"], right[..., None])[..., 0]
            np.testing.assert_allclose(recovered[..., 0], data["window_delta_field"], rtol=1e-9, atol=1e-12)
            q = data["window_q_m"]
            dq = float(q[1, 0, 0]-q[0, 0, 0])
            delta = grid_integral(kernel, recovered[..., 0], q, dq)
            np.testing.assert_allclose(delta, data["delta_H"], rtol=1e-9, atol=1e-12)
            bg = complex(data["H_bg"])
            total = complex(data["H_total"])
            np.testing.assert_allclose(total, bg+delta, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose([bg.real, bg.imag], case["H_bg"], rtol=1e-12, atol=1e-12)
            power = case["power_components_W"]
            np.testing.assert_allclose(power["total"], abs(total)**2, rtol=1e-10, atol=1e-16)
            np.testing.assert_allclose(power["total"], power["bg"]+power["delta"]+power["cross"],
                                       rtol=1e-10, atol=1e-16)

        error = case["error_estimate"]
        np.testing.assert_allclose(error["background_estimate_abs"],
                                   sum(error["background_terms_abs"].values()), rtol=1e-12, atol=0)
        np.testing.assert_allclose(error["delta_estimate_abs"],
                                   sum(error["delta_terms_abs"].values()), rtol=1e-12, atol=0)
        assert case["acceptance_checks"]["H_bg"]["pass"]
        assert case["acceptance_checks"]["delta_H"]["pass"]
        assert case["acceptance_checks"]["H_total"]["pass"]
    print("PASS S4Y common source, saved-window reconstruction, RX response, coherent power and sampled budgets")
    print("SUMMARY STATUS", summary["status"])


if __name__ == "__main__":
    main()
