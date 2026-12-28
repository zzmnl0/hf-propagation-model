"""Independent local Maxwell, batched-provider and matrix fallback controls."""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.linalg import expm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.vector_pe_3d import ETA0_OHM, berreman_matrix_uniform, dielectric_tensor_local
from ray_wave_oneway.ecef_ground_scatter_screen import _context, _operators, _ports, _sample_ne, _scattering
from ray_wave_oneway.ecef_tid05_corrected import (OUT, _batch_ne, _layer_exponential,
                                                  _matched_scattering, corrected_screen)
from ray_wave_oneway.ecef_tid_ground import _beam_for, _models, _window_index
from ray_wave_oneway.ecef_receiver_integral import gaussian_input, receiver_kernel
from ray_wave_oneway.ecef_wideband_ground import _fixed_receiver, fixed_contract
from ray_wave_oneway.local_wave import modal_ports, solve_slab


def main():
    case, smooth, model, _ = _models(.05)
    reference = fixed_contract()
    arrays, beam = _beam_for("tid", reference, .05)
    j = _window_index(case, arrays, beam, reference["body"])
    context = _context(beam, arrays, case=case, model=model, index_override=j)
    rng = np.random.default_rng(591)
    points = context["center"]+rng.normal(size=(1000, 3))*np.array([1., 10., 10.])/1000.
    points[0] = arrays["start_ecef_km"]
    expected_ne = _sample_ne(case, model.provider, points)
    sampled_ne = _batch_ne(case, model.provider, points)
    ne_error = float(np.max(abs(sampled_ne-expected_ne)/np.maximum(abs(expected_ne), 1.)))
    assert ne_error < 1.e-12

    defective = np.array([[0., 1., 0., 0.], [0., 0., 0., 0.],
                          [0., 0., 1., 0.], [0., 0., 0., 2.]], complex)
    op = np.stack((np.diag([.1, .2, -.1, -.2]), defective))
    fast, fallback_count = _layer_exponential(op, 5., return_fallback_count=True)
    exp_error = float(np.max(abs(fast-expm(1j*op*5.))))
    assert fallback_count >= 1 and exp_error < 1.e-12

    snapshot = context["snapshot"]
    left = replace(snapshot, Ne_m3=1.1e9)
    slab = replace(snapshot, Ne_m3=1.7e9)
    right = replace(snapshot, Ne_m3=2.1e9)
    basis = context["basis"]
    ku, kv = context["tangent"]
    scale = np.array([1., 1., ETA0_OHM, ETA0_OHM])

    def port_set(medium):
        port = modal_ports(medium, basis, ku, kv)
        refs = []
        for group in (port.forward, port.backward):
            columns = np.column_stack([scale*mode.state for mode in group])
            refs.append(columns/np.linalg.norm(columns, axis=0))
        operator = _operators(np.asarray(medium.Ne_m3), ku, kv, context["tensor"], snapshot.omega)
        return _ports(operator, refs)

    lp, rp = port_set(left), port_set(right)
    slab_op = _operators(np.asarray(slab.Ne_m3), ku, kv, context["tensor"], snapshot.omega)
    transfer = _layer_exponential(slab_op, 120.)
    actual = _matched_scattering(transfer, lp, rp)
    independent = solve_slab(left, slab, right, left, basis, ku, kv, 120.).S
    max_complex_error = float(np.max(abs(actual-independent)))
    slab2 = replace(snapshot, Ne_m3=1.9e9)
    m1 = berreman_matrix_uniform(dielectric_tensor_local(slab.epsilon(), basis), slab.omega, ku, kv)
    m2 = berreman_matrix_uniform(dielectric_tensor_local(slab2.epsilon(), basis), slab2.omega, ku, kv)
    physical_transfer = expm(1j*m2*70.)@expm(1j*m1*50.)
    lports = modal_ports(left, basis, ku, kv)
    rports = modal_ports(right, basis, ku, kv)
    lf, lb = (np.column_stack([p.state for p in group]) for group in (lports.forward, lports.backward))
    rf, rb = (np.column_stack([p.state for p in group]) for group in (rports.forward, rports.backward))
    independent_two = np.linalg.solve(np.concatenate((physical_transfer@lb, -rf), axis=-1),
                                      np.concatenate((-physical_transfer@lf, rb), axis=-1))
    op2 = _operators(np.asarray(slab2.Ne_m3), ku, kv, context["tensor"], snapshot.omega)
    actual_two = _matched_scattering(_layer_exponential(op2, 70.)@_layer_exponential(slab_op, 50.), lp, rp)
    two_layer_error = float(np.max(abs(actual_two-independent_two)))
    unitarity = float(np.linalg.norm(actual.conj().T@actual-np.eye(4)))
    uniform = _matched_scattering(transfer, lp, lp)
    legacy = _scattering(transfer, *lp)
    legacy_error = float(np.max(abs(uniform-legacy)))
    with np.load(OUT/"tid_15x60_span6_extent6_src31_strength0.npz", allow_pickle=False) as zero:
        zero_S = float(np.max(abs(zero["window_S"]-zero["window_S0"])))
        zero_h = float(abs(zero["DeltaH"]))
    smooth_context = _context(beam, arrays, case=case, model=smooth, index_override=j)
    axis = np.linspace(-5000., 5000., 9)
    u, v = np.meshgrid(axis, axis, indexing="ij")
    q = np.stack((u, v), axis=-1)
    rx = _fixed_receiver(beam, arrays, case, reference["rx"])
    kernel = receiver_kernel(beam, arrays, j, rx=rx, frequency_mhz=case.frequency_mhz)
    incident = gaussian_input(kernel, q)
    kwargs = dict(slices=6, capture_density=True)
    c0 = corrected_screen(beam, arrays, smooth_context, q, incident, kernel, reference["body"],
                          smooth.provider, **kwargs)
    c1 = corrected_screen(beam, arrays, context, q, incident, kernel, reference["body"],
                          smooth.provider, **kwargs)
    assert np.array_equal(c0["density_points_ecef_km"], c1["density_points_ecef_km"])
    delta0 = c0["density_total_m3"]-c0["density_background_m3"]
    delta1 = c1["density_total_m3"]-c1["density_background_m3"]
    body_error = float(np.max(abs(delta0-delta1))/max(np.max(abs(delta0)), 1.))
    assert body_error < 1.e-12
    assert np.max(abs(c0["density_background_m3"]-c1["density_background_m3"])) > 1.
    with np.load(OUT/"results.npz", allow_pickle=False) as result:
        h00, h01 = complex(result["H00"]), complex(result["H01"])
        h10, h11 = complex(result["H10"]), complex(result["H11"])
        coherent_error = max(abs(h01-h00-complex(result["delta_H_smooth"])),
                             abs(h11-h10-complex(result["delta_H_tid"])))
        for key in ("power_smooth_W", "power_tid_W"):
            power = result[key]
            assert abs(sum(power[:3])-power[3]) < 1.e-14
        assert coherent_error < 1.e-14
        assert np.array_equal(result["rx_ecef_km"], reference["rx"]["center_ecef_km"])
        assert np.array_equal(result["body_center_ecef_km"], reference["body"]["center_ecef_km"])
    summary = json.loads((OUT/"summary.json").read_text(encoding="utf-8"))
    assert all(item["pass"] for item in summary["acceptance_checks"].values())
    assert all(summary["source_sampling"][name]["source_window_cone_valid"] for name in ("smooth", "tid"))
    assert max_complex_error < 1.e-9 and two_layer_error < 1.e-9 and unitarity < 1.e-8 and legacy_error < 1.e-12
    assert zero_S < 1.e-11 and zero_h < 1.e-12
    metrics = {"batch_provider_max_relative": ne_error, "expm_max_abs_error": exp_error,
               "expm_fallback_count": fallback_count,
               "different_media_S_max_complex_error_vs_independent_Maxwell": max_complex_error,
               "two_layer_S_max_complex_error_vs_independent_Maxwell": two_layer_error,
               "different_media_unitarity_frobenius": unitarity,
               "same_ports_max_error_vs_legacy": legacy_error,
               "zero_body_S_max_difference": zero_S, "zero_body_fixed_rx_DeltaH_abs": zero_h,
               "fixed_absolute_body_max_relative_difference": body_error,
               "four_response_complex_closure_max_abs": float(coherent_error)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"matched_ports_control.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    print("S4v batched Ne, expm fallback and complex matched-port Maxwell controls PASS", flush=True)


if __name__ == "__main__":
    main()
