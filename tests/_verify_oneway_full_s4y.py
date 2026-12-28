"""Check full-path aperture, forward RX functional and coherent zero-body case."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.s4y_fullpath import (OUT, _case_model, _load_full_path, _window_context, acceptance,
    frozen_fullpath_contract, ground_source, physical_aperture)
from ray_wave_oneway.s4y_receiver import fixed_receiver, forward_receiver_kernel
from ray_wave_oneway.ecef_receiver_integral import grid_integral, receiver_kernel
from ray_wave_oneway.ecef_tid05_corrected import corrected_screen


def main():
    contract = frozen_fullpath_contract()
    case, model, _ = _case_model("smooth")
    source = ground_source(case, contract, model)
    aperture = physical_aperture(case, model, source, contract["beam"]["fields_ecef"][0, 0])
    e, h = aperture["electric_ecef_V_m"], aperture["magnetic_ecef_A_m"]
    flux = .5*np.real(np.cross(e, h.conj()))@source.basis_ecef[:, 0]
    np.testing.assert_allclose(np.sum(flux*aperture["weights_m2"]), 1., atol=2e-10, rtol=0)
    np.testing.assert_allclose(aperture["O_full_spectral_power_W"]+aperture["X_full_spectral_power_W"],
                               1., atol=2e-12, rtol=0)
    path = _load_full_path("smooth")
    beam, arrays, ray = path["beam"], path["arrays"], path["rays9"][0]
    np.testing.assert_allclose(ray["trajectory_ecef_km"][0], source.origin_ecef_km, atol=1e-10, rtol=0)
    np.testing.assert_allclose(source.basis_ecef[:, 1:].T@ray["wavevector_ecef_rad_km"][0]/1000.,
                               aperture["source_tangent_rad_m"], atol=1e-12, rtol=0)
    assert len(ray["path_km"]) > 100
    assert np.all(np.diff(ray["group_time_s"]) > 0.)
    rx = fixed_receiver(beam, arrays, path["rx_geometry"])
    assert abs(rx["plane_residual_m"]) < .01
    kernel = forward_receiver_kernel(beam, arrays, 0, rx)
    # A zero-length vacuum term in the older algebra is an independent
    # formula cross-check only; the S4y implementation does not use that term.
    historical = receiver_kernel(beam, arrays, 0, rx={**rx, "vacuum_distance_m": 0.})
    for key in ("factor", "matrix", "linear", "map"):
        np.testing.assert_allclose(kernel[key], historical[key], atol=1e-13, rtol=1e-12)
    original = grid_integral(kernel, path["source_grid"]["O_envelope"],
                             path["source_grid"]["coordinates_m"], path["source_grid"]["grid_spacing_m"])
    phase = np.exp(.713j)
    rotated_beam = dict(beam)
    rotated_beam["fields_ecef"] = beam["fields_ecef"]*phase
    rotated_arrays = dict(arrays)
    rotated_arrays["source_coefficient_O"] = arrays["source_coefficient_O"]/phase
    rotated_rx = fixed_receiver(rotated_beam, rotated_arrays, path["rx_geometry"])
    rotated_kernel = forward_receiver_kernel(rotated_beam, rotated_arrays, 0, rotated_rx)
    rotated = grid_integral(rotated_kernel, path["source_grid"]["O_envelope"]/phase,
                            path["source_grid"]["coordinates_m"], path["source_grid"]["grid_spacing_m"])
    np.testing.assert_allclose(rotated, original, atol=1e-12, rtol=1e-12)
    with np.load(OUT/"case_smooth_g31_s40_src51.npz", allow_pickle=False) as sampled:
        window_kernel = forward_receiver_kernel(beam, arrays, path["window_index"], rx)
        q = sampled["window_q_m"]
        spacing = q[1, 0, 0]-q[0, 0, 0]
        delta = grid_integral(window_kernel, sampled["window_delta_field"], q, spacing)
        np.testing.assert_allclose(delta, sampled["delta_H"], atol=1e-12, rtol=1e-12)
        alpha = .3+.2j
        scaled_h = grid_integral(kernel, alpha*path["source_grid"]["O_envelope"],
                                 path["source_grid"]["coordinates_m"], path["source_grid"]["grid_spacing_m"])
        scaled_delta = grid_integral(window_kernel, alpha*sampled["window_delta_field"], q, spacing)
        np.testing.assert_allclose(scaled_h, alpha*original, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(scaled_delta, alpha*delta, atol=1e-12, rtol=1e-12)
        context = _window_context(path["case"], path["model"], arrays, beam, path["window_index"])
        scaled_screen = corrected_screen(beam, arrays, context, q, alpha*sampled["window_incident"],
                         window_kernel, path["reference"]["body"], model.provider,
                         slices=40, span_sigma=6., strength=.05)
        np.testing.assert_allclose(scaled_screen["delta_H"], alpha*delta, atol=2e-12, rtol=1e-9)
    assert acceptance(1.+0j, .049)["pass"]
    assert not acceptance(1.+0j, .051)["pass"]
    assert acceptance(1.e-5+0j, 4.9e-6)["low_power"]
    assert acceptance(1.e-5+0j, 4.9e-6)["pass"]
    assert not acceptance(1.e-5+0j, 5.1e-6)["pass"]
    zero_path = OUT/"case_smooth_g31_s40_src51_strength0.npz"
    with np.load(zero_path, allow_pickle=False) as zero:
        assert abs(complex(zero["delta_H"])) < 1e-12
        np.testing.assert_allclose(zero["H_total"], zero["H_bg"]+zero["delta_H"], atol=1e-14, rtol=0)
    print("PASS S4Y aperture, full ray, forward RX, gauge, common scaling, zero body and error contract")


if __name__ == "__main__":
    main()
