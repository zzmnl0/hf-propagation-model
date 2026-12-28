"""Check per-k O source and pointwise O source at the common window and RX."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.ecef_actual_field_integral import propagate_to_section  # noqa: E402
from ray_wave_oneway.ecef_actual_source import (  # noqa: E402
    project_sampled_source_spectrum, sample_actual_source,
)
from ray_wave_oneway.ecef_ground_scatter_screen import _context  # noqa: E402
from ray_wave_oneway.ecef_ground_source_link import OUT, controlled_model, load_ground_rays  # noqa: E402
from ray_wave_oneway.ecef_receiver_integral import grid_integral, receiver_kernel  # noqa: E402


def main():
    case, model = controlled_model()
    arrays, _ = load_ground_rays()
    with np.load(OUT/"background_fine.npz") as saved:
        beam = {name: saved[name] for name in saved.files}
    with np.load(OUT/"scatter_fields.npz") as saved:
        q = saved["coordinates_m"]
        delta = saved["S"]-saved["S0"]
        response = delta[..., 2, 0]/saved["S0"][..., 2, 0]
    context = _context(beam, arrays)
    j = context["index"]
    kernel = receiver_kernel(beam, arrays, j)
    dx = float(q[1, 0, 0]-q[0, 0, 0])
    results = {}
    # Generate the refinement against the current saved source/ray contract.
    sample_actual_source(n=41)
    for n in (21, 31, 41):
        path = OUT/f"source_actual_{n}.npz"
        with np.load(path) as saved:
            source = {name: saved[name] for name in saved.files}
        projection = project_sampled_source_spectrum(source, arrays, case, model)
        spectral = propagate_to_section(beam, arrays, j, source["coordinates_m"],
                                        projection["O_envelope"], q)["field"]
        local = propagate_to_section(beam, arrays, j, source["coordinates_m"],
                                     source["O_envelope"], q)["field"]
        dh = grid_integral(kernel, spectral*response, q, dx)
        dh_local = grid_integral(kernel, local*response, q, dx)
        results[n] = {"delta": dh, "local_delta": dh_local,
                      "non_o": projection["non_O_positive_power_W"],
                      "source_difference": projection["relative_to_local_O_l2"],
                      "window_difference": float(np.linalg.norm(spectral-local)*dx)}
        assert projection["spectrum_state_reconstruction_relative"] < 1.e-10
        assert abs(projection["sampled_normal_flux_W"]-projection["net_port_power_W"]) < 1.e-8
        assert abs(projection["sampled_normal_flux_W"]-1.) < 1.e-4
        assert projection["non_O_positive_power_W"] < 1.e-10
        assert abs(dh-dh_local)/abs(dh) < .01
        print(f"n={n}: non-O={results[n]['non_o']:.6g} W, "
              f"source difference={results[n]['source_difference']:.6g}, "
              f"window difference={results[n]['window_difference']:.6g}, "
              f"RX delta difference={abs(dh-dh_local)/abs(dh):.6g}", flush=True)
    for n in (21, 31):
        error = abs(results[n]["delta"]-results[41]["delta"])/abs(results[41]["delta"])
        assert error < .01
        print(f"RX delta grid {n}/41 relative={error:.6g}")
    assert results[41]["non_o"] <= 2.*max(results[21]["non_o"], results[31]["non_o"])
    print("PASS: spectral source and actual window/RX convergence")


if __name__ == "__main__":
    main()
