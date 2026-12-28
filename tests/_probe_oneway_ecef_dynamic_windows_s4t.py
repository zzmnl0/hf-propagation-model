"""Save and independently check three physical drifting S/S0 window snapshots."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.ecef_dynamic_ground import OUT, moving_body  # noqa: E402
from ray_wave_oneway.ecef_receiver_integral import grid_integral  # noqa: E402
from ray_wave_oneway.ecef_wideband_ground import run_frequency  # noqa: E402


def main():
    rows = []
    for time_s in (-20., 0., 20.):
        path = OUT/"raw_windows"/f"actual_8mhz_t{int(time_s):+03d}.npz"
        record = run_frequency(8., grid=101, slices=9, fixed_body=moving_body(time_s),
                               write_result=False, capture_path=path)
        with np.load(path, allow_pickle=False) as d:
            delta = d["S"]-d["S0"]
            reconstructed_field = d["incident"]*delta[..., 2, 0]/d["S0"][..., 2, 0]
            field_error = np.linalg.norm(reconstructed_field-d["delta_field"])/np.linalg.norm(d["delta_field"])
            kernel = {"factor": d["receiver_kernel_factor"], "matrix": d["receiver_kernel_matrix"],
                      "linear": d["receiver_kernel_linear"]}
            dh = grid_integral(kernel, reconstructed_field, d["coordinates_m"], float(d["grid_spacing_m"]))
            hb = grid_integral(kernel, d["incident"], d["coordinates_m"], float(d["grid_spacing_m"]))
            pos = d["window_center_ecef_km"]+d["coordinates_m"]@d["window_basis_ecef"][:, 1:].T/1000.
            offset = 1000.*(pos-d["body_center_ecef_km"])
            body = np.exp(-((offset@d["body_parallel_ecef"])/float(d["parallel_radius_m"]))**2
                          -((offset@d["body_perpendicular_ecef"])/float(d["perpendicular_radius_m"]))**2
                          -((offset@d["body_longitudinal_ecef"])/float(d["sigma_s_m"]))**2)
            body_error = float(np.max(abs(body-d["body_mid_fraction"])))
            delta_error = abs(dh-complex(d["DeltaH"]))/abs(complex(d["DeltaH"]))
            bg_error = abs(hb-complex(d["H_bg"]))/abs(complex(d["H_bg"]))
            density_perturbation = float(np.max(d["strength"]*body*d["background_ne_mid_m3"]))
            rows.append({"slow_time_s": time_s, "snapshot": str(path),
                         "body_relative_shape_max_error": body_error,
                         "S_difference_field_relative_error": float(field_error),
                         "receiver_delta_relative_error": float(delta_error),
                         "receiver_background_relative_error": float(bg_error),
                         "midplane_max_abs_DeltaNe_m3": density_perturbation,
                         "window_grid": record["window_grid"]})
    result = {"scope": "three actual 8 MHz 101x9 windows; fixed ECEF axes and translated body center", "snapshots": rows}
    (OUT/"raw_window_audit.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if any(max(row["body_relative_shape_max_error"], row["S_difference_field_relative_error"],
               row["receiver_delta_relative_error"], row["receiver_background_relative_error"]) > 1.e-10
           for row in rows):
        raise ValueError("moving-window audit reconstruction failed")
    print("PASS: representative physical S/S0 snapshots")


if __name__ == "__main__":
    main()
