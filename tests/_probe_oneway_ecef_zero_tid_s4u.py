"""Zero-TID recovery: actual provider, central ray and common-beam RX response."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.ah_adapter import trace_to_plane
from ray_wave_oneway.ecef_actual_field_integral import propagate_to_section
from ray_wave_oneway.ecef_actual_source import project_sampled_source_spectrum
from ray_wave_oneway.ecef_ground_scatter_screen import _context, _sample_ne, _screen
from ray_wave_oneway.ecef_receiver_integral import grid_integral, receiver_kernel
from ray_wave_oneway.ecef_selected_mode import selected_forward_mode
from ray_wave_oneway.ecef_tid_ground import OUT, _models, _physical_source, _window_index
from ray_wave_oneway.ecef_wideband_ground import _fixed_receiver, fixed_contract
from ray_wave_oneway.local_wave import MediumSnapshot


def main():
    ref = fixed_contract()
    case, smooth, zero_tid, _ = _models(0.)
    arrays, beam, body = ref["arrays"], ref["beam"], ref["body"]
    points = arrays["start_ecef_km"]+beam["samples_relative_m"][0, ::10, :3]/1000.
    n0, nz = _sample_ne(case, smooth.provider, points), _sample_ne(case, zero_tid.provider, points)
    ne_path_abs = float(np.max(abs(n0-nz)))
    ne_path_rel = float(np.max(abs(n0-nz)/np.maximum(abs(n0), 1.)))
    source = _physical_source()
    a = project_sampled_source_spectrum(source, arrays, case, smooth)
    b = project_sampled_source_spectrum(source, arrays, case, zero_tid)
    source_difference = float(np.linalg.norm(a["O_envelope"]-b["O_envelope"])/
                              max(np.linalg.norm(a["O_envelope"]), 1.e-300))
    rx = _fixed_receiver(beam, arrays, case, ref["rx"])
    j = _window_index(case, arrays, beam, body)
    c0 = _context(beam, arrays, case=case, model=smooth, index_override=j)
    cz = _context(beam, arrays, case=case, model=zero_tid, index_override=j)
    q0 = source["coordinates_m"]
    dx0 = float(q0[1, 0, 0]-q0[0, 0, 0])
    k0 = receiver_kernel(beam, arrays, 0, rx=rx, frequency_mhz=case.frequency_mhz)
    h0 = grid_integral(k0, a["O_envelope"], q0, dx0)
    hz = grid_integral(k0, b["O_envelope"], q0, dx0)
    radius = np.sqrt(2./np.min(np.linalg.eigvalsh(beam["Z_rad_m2"][j].imag)))
    axis = np.linspace(-4.5*radius, 4.5*radius, 21)
    u, v = np.meshgrid(axis, axis, indexing="ij")
    q = np.stack((u, v), axis=-1)
    ia = propagate_to_section(beam, arrays, j, q0, a["O_envelope"], q)["field"]
    ib = propagate_to_section(beam, arrays, j, q0, b["O_envelope"], q)["field"]
    kernel = receiver_kernel(beam, arrays, j, rx=rx, frequency_mhz=case.frequency_mhz)
    options = dict(fixed_body=body, receiver_kernel_override=kernel,
                   perturbation_reference_provider=smooth.provider, capture_density=True)
    sa = _screen(beam, arrays, c0, 21, 3, incident_override=ia, H_bg_override=h0, **options)
    sb = _screen(beam, arrays, cz, 21, 3, incident_override=ib, H_bg_override=hz, **options)
    ne_window_abs = float(np.max(abs(sa["density_background_m3"]-sb["density_background_m3"])))
    s_error = float(np.max(abs(sa["S"]-sb["S"])))
    s0_error = float(np.max(abs(sa["S0"]-sb["S0"])))
    d_error = float(abs(sa["delta_H"]-sb["delta_H"]))
    h_error = float(abs(h0-hz))
    snapshot = MediumSnapshot.from_ah_model(zero_tid, arrays["start_ecef_km"], case.medium_time_s)
    port, _ = selected_forward_mode(snapshot, arrays["input_basis"], arrays["source_tangent_rad_m"], "O")
    ray = trace_to_plane(zero_tid, arrays["start_ecef_km"], port.k_ecef_rad_km,
                         arrays["target_ecef_km"], arrays["output_normal"], max_path_km=600.,
                         direction=1, max_step_km=.5, medium_time_s=case.medium_time_s)
    if ray["termination_status"] != "receiver_plane_crossed":
        raise AssertionError("zero-TID center ray did not cross the fixed output plane")
    reference = ref["rays"][0]
    path = np.linspace(0., min(reference["path_km"][-1], ray["path_km"][-1]), 201)
    xyz0 = np.column_stack([np.interp(path, reference["path_km"], reference["trajectory_ecef_km"][:, i])
                            for i in range(3)])
    xyzz = np.column_stack([np.interp(path, ray["path_km"], ray["trajectory_ecef_km"][:, i])
                            for i in range(3)])
    ray_max_m = float(1000.*np.max(np.linalg.norm(xyz0-xyzz, axis=1)))
    endpoint_m = float(1000.*np.linalg.norm(reference["trajectory_ecef_km"][-1]-ray["trajectory_ecef_km"][-1]))
    metrics = {"control": "TID amplitude exactly zero", "response_scope": "same smooth nine-ray beam and fixed RX",
               "path_ne_max_abs_m3": ne_path_abs, "path_ne_max_relative": ne_path_rel,
               "window_ne_max_abs_m3": ne_window_abs, "source_O_projection_relative": source_difference,
               "S_max_abs_difference": s_error, "S0_max_abs_difference": s0_error,
               "fixed_rx_background_abs_difference": h_error,
               "fixed_rx_scatter_abs_difference": d_error,
               "actual_center_ray_max_position_difference_m": ray_max_m,
               "actual_center_ray_endpoint_difference_m": endpoint_m,
               "actual_center_ray_termination": ray["termination_status"]}
    (OUT/"zero_tid_control.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    assert ne_path_rel < 1.e-12 and ne_window_abs < 1.e-3
    assert source_difference < 1.e-12 and s_error < 1.e-11 and s0_error < 1.e-11
    assert h_error < 1.e-12 and d_error < 1.e-12
    assert ray_max_m < 1. and endpoint_m < 1.
    print("S4u zero-TID provider, common-beam RX and actual center-ray recovery PASS", flush=True)


if __name__ == "__main__":
    main()
