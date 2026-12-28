"""Fixed ground RX responses driven by the actual finite source field."""
from __future__ import annotations

import json
import numpy as np
from scipy.constants import c

from .ecef_actual_field_integral import propagate_to_section
from .ecef_actual_source import project_sampled_source_spectrum
from .ecef_ground_scatter_screen import _complex, _context, _operators, _ports, _screen
from .ecef_ground_source_link import OUT, controlled_model, load_ground_rays
from .ecef_receiver_integral import _blocks, grid_integral, receiver_kernel


def _window_grid(beam, index, n):
    radius = np.sqrt(2./np.min(np.linalg.eigvalsh(beam["Z_rad_m2"][index].imag)))
    axis = np.linspace(-4.5*radius, 4.5*radius, n)
    u, v = np.meshgrid(axis, axis, indexing="ij")
    return np.stack((u, v), axis=-1)


def _source_response(kernel, source):
    q = source["coordinates_m"]
    dx = q[1, 0, 0]-q[0, 0, 0]
    return grid_integral(kernel, source["O_envelope"], q, dx)


def run_actual_ground_scatter():
    arrays, _ = load_ground_rays()
    with np.load(OUT/"background_fine.npz") as f:
        beam = {name: f[name] for name in f.files}
    sources = {}
    for n in (21, 31):
        with np.load(OUT/f"source_actual_{n}.npz") as f:
            sources[n] = {name: f[name] for name in f.files}
    case, model = controlled_model()
    spectral_sources = {n: project_sampled_source_spectrum(sources[n], arrays, case, model)
                        for n in (21, 31)}
    local_o_envelopes = {n: sources[n]["O_envelope"].copy() for n in (21, 31)}
    for n in (21, 31):
        sources[n]["O_envelope"] = spectral_sources[n]["O_envelope"]
    source = sources[31]
    context = _context(beam, arrays)
    j = context["index"]
    rx_kernel = receiver_kernel(beam, arrays, 0)
    h_bg_direct = _source_response(rx_kernel, source)
    h_bg_direct21 = _source_response(rx_kernel, sources[21])
    input_dx = source["coordinates_m"][1, 0, 0]-source["coordinates_m"][0, 0, 0]
    input_x_power = float(np.sum(abs(source["X_envelope"])**2)*input_dx**2)

    screens, transports = [], []
    for n, slices in ((61, 5), (101, 9)):
        q = _window_grid(beam, j, n)
        print(f"S4r-b actual source to {n}x{n} Maxwell window", flush=True)
        transported = propagate_to_section(beam, arrays, j, source["coordinates_m"],
                                            source["O_envelope"], q)
        screen = _screen(beam, arrays, context, n, slices,
                         incident_override=transported["field"], H_bg_override=h_bg_direct)
        screens.append(screen)
        transports.append(transported)
    coarse, fine = screens
    q = fine["coordinates_m"]
    source21 = propagate_to_section(beam, arrays, j, sources[21]["coordinates_m"],
                                    sources[21]["O_envelope"], q)
    local_source = propagate_to_section(beam, arrays, j, source["coordinates_m"],
                                        local_o_envelopes[31], q)
    gaussian = propagate_to_section(beam, arrays, j, source["coordinates_m"],
                                   source["gaussian_envelope"], q)
    source_phase = arrays["source_coefficient_O"]/abs(arrays["source_coefficient_O"])
    center = (beam["amplitude_sqrtW_m"][j]*source_phase
              *np.exp(1j*beam["samples_relative_m"][0, j, 7]))
    expected = center*np.exp(.5j*np.einsum("...i,ij,...j->...", q, beam["Z_rad_m2"][j], q))
    gaussian_error = float(np.linalg.norm(gaussian["field"]-expected)/np.linalg.norm(expected))
    kernel = receiver_kernel(beam, arrays, j)
    delta = fine["S"]-fine["S0"]
    ratio = delta[..., 2, 0]/fine["S0"][..., 2, 0]
    dh21 = grid_integral(kernel, source21["field"]*ratio, q, fine["grid_spacing_m"])
    dh = fine["delta_H"]
    local_dh = grid_integral(kernel, local_source["field"]*ratio, q, fine["grid_spacing_m"])
    local_hb = grid_integral(kernel, local_source["field"], q, fine["grid_spacing_m"])
    hb = grid_integral(kernel, fine["incident"], q, fine["grid_spacing_m"])
    ht = grid_integral(kernel, fine["incident"]+fine["delta_field"],
                       q, fine["grid_spacing_m"])
    hb21 = grid_integral(kernel, source21["field"], q, fine["grid_spacing_m"])
    factor = 2.*np.exp(.731j)  # 4 W and a common source phase rotation
    hbg_scaled = grid_integral(kernel, factor*fine["incident"], q, fine["grid_spacing_m"])
    dh_scaled = grid_integral(kernel, factor*fine["delta_field"], q, fine["grid_spacing_m"])
    q_zero = _window_grid(beam, j, 15)
    zero_incident = propagate_to_section(beam, arrays, j, source["coordinates_m"],
                                         source["O_envelope"], q_zero)["field"]
    zero = _screen(beam, arrays, context, 15, 3, strength=0.,
                   incident_override=zero_incident, H_bg_override=hb)
    source_x_delta_operator = float(np.max(np.linalg.norm(delta[..., :, 1], axis=-1)))
    delta_operator = float(np.linalg.svd(delta, compute_uv=False)[..., 0].max())
    source_x_delta_bound = float(np.sqrt(input_x_power)*source_x_delta_operator/
                                 (1.-fine["feedback_norm_bound"]))
    # Compare two independent representations of the SAME sampled source:
    # per-k O projection versus pointwise local-O projection. Both traverse
    # the existing O canonical integral and use the same window E/H symbol.
    # The E/H difference is evaluated AT the window, in a fixed positive
    # center-port metric; no source non-O field is transported as an O ray.
    tangent = fine["tangents_rad_m"]
    window_op = _operators(fine["mid_ne_m3"], tangent[..., 0], tangent[..., 1],
                           context["tensor"], context["snapshot"].omega)
    forward, backward = _ports(window_op, context["references"])
    difference_eh = forward[..., :, 0]*(fine["incident"]-local_source["field"])[..., None]
    mid = tangent.shape[0]//2
    window_center_ports = np.concatenate((forward[mid, mid], backward[mid, mid]), axis=-1)
    residual = np.linalg.solve(window_center_ports, difference_eh[..., None])[..., 0]
    window_dx = fine["grid_spacing_m"]
    residual_power = float(np.sum(abs(residual)**2)*window_dx**2)
    residual_spectrum = np.fft.fft2(residual, axes=(0, 1))
    spectral_weight = np.sum(abs(residual_spectrum)**2, axis=-1)
    k = 2.*np.pi*np.fft.fftfreq(residual.shape[0], d=window_dx)
    ku, kv = np.meshgrid(k, k, indexing="ij")
    k0 = context["snapshot"].omega/c
    source_cone_sin = .04
    window_cone_sin = .042
    canonical = _blocks(beam, j)@np.linalg.inv(_blocks(beam, 0))
    source_extent = float(np.max(np.linalg.norm(source["coordinates_m"], axis=-1)))
    mapped_cone_sin = float(np.linalg.norm(canonical[2:, :2], 2)*source_extent/k0
                            +np.linalg.norm(canonical[2:, 2:], 2)*source_cone_sin)
    extent = q[-1, mid, 0]-q[mid, mid, 0]
    tangent_gradient = np.column_stack(((tangent[-1, mid]-tangent[mid, mid])/extent,
                                        (tangent[mid, -1]-tangent[mid, mid])/extent))
    sampled_tangent_inscribed_sin = float(extent*np.linalg.svd(tangent_gradient, compute_uv=False)[-1]/k0)
    if sampled_tangent_inscribed_sin < window_cone_sin or mapped_cone_sin > window_cone_sin:
        raise ValueError("sampled local tangent domain is narrower than the residual cone")
    tail_fraction = float(np.sum(spectral_weight[np.hypot(ku, kv) > window_cone_sin*k0])/
                          max(np.sum(spectral_weight), 1.e-300))
    residual_inner = np.sqrt(residual_power*max(0., 1.-tail_fraction))
    residual_tail = np.sqrt(residual_power*tail_fraction)
    # For the sampled cone use the full 4x4 DeltaS norm with a numerical
    # margin; independent q/angle samples support this particular case.
    # This margin is an estimate, not a continuous-domain proof. The exterior uses
    # ||S-S0|| <= 2 for lossless, power-normalized local ports.  The cone
    # comparison remains a controlled paraxial/sampled-model estimate.
    operator_margin = 1.25
    budget_delta_operator = operator_margin*delta_operator
    eh_residual_delta_bound = float((budget_delta_operator*residual_inner+2.*residual_tail)/
                                    (1.-fine["feedback_norm_bound"]))
    # The input's independently projected non-O components are bounded using
    # the full lossless-port difference norm 2, not an O propagation map.
    non_o_power = max(spectral_sources[n]["non_O_positive_power_W"] for n in (21, 31))
    non_o_power_margin = 2.
    non_o_input_bound = float(2.*np.sqrt(non_o_power_margin*non_o_power)/
                              (1.-fine["feedback_norm_bound"]))
    background_return_bound = float(np.sqrt(fine["background_up_power_W"])/
                                    (1.-fine["feedback_norm_bound"]))
    delta_background_cross_bound = float(budget_delta_operator*background_return_bound/
                                          (1.-fine["feedback_norm_bound"]))
    modeled_omission_delta = (fine["omitted_rx_amplitude_bound"]+eh_residual_delta_bound
                              +non_o_input_bound+delta_background_cross_bound)
    background_omission = (np.sqrt(residual_power)+np.sqrt(non_o_power_margin*non_o_power)
                           +np.sqrt(fine["background_X_power_W"])
                           +background_return_bound)
    with (OUT/"source_summary.json").open(encoding="utf-8") as file:
        tx_summary = json.load(file)
    with (OUT/"background_summary.json").open(encoding="utf-8") as file:
        rx_summary = json.load(file)
    tx_phase = float(np.max(tx_summary["phase_bound_O_X_rad_at_center_and_two_radii"]))
    rx_phase = float(np.max(rx_summary["low_layer_rx_phase_bounds_O_X_rad"]))
    # Sampled low-layer phase diagnostics mapped to an amplitude sensitivity;
    # they do not establish an arbitrary-background or polarization bound.
    delta_field_norm = float(np.linalg.norm(fine["delta_field"])*fine["grid_spacing_m"])
    tx_phase_effect = float(2.*np.sin(tx_phase/2.)*budget_delta_operator/
                            (1.-fine["feedback_norm_bound"]))
    rx_phase_effect = float(2.*np.sin(rx_phase/2.)*delta_field_norm/
                            (1.-fine["feedback_norm_bound"]))
    fields = {name: fine[name] for name in ("coordinates_m", "S", "S0", "incident",
              "delta_field", "split_delta_field", "body", "mid_ne_m3", "tangents_rad_m")}
    fields.update(H_bg=hb, H_total=ht, DeltaH=dh,
        input_O_gaussian_reference=expected, input_O_gaussian_integral=gaussian["field"],
        input_O_actual_source21=source21["field"],
                  input_O_spectral_source=source["O_envelope"],
                  input_O_pointwise_source=local_o_envelopes[31],
                  input_O_pointwise_at_window=local_source["field"],
                  window_O_difference_scaled_EH=difference_eh,
                  window_O_difference_center_port=residual,
        background_out_O=fine["incident"], total_out_O=fine["incident"]+fine["delta_field"],
        center_ecef_km=context["center"], basis_suv_ecef=context["basis"],
        B_ecef_T=context["snapshot"].B_ecef_T, parallel_uv=context["parallel"],
        perpendicular_uv=context["perpendicular"])
    np.savez_compressed(OUT/"scatter_fields.npz", **fields)
    result = {"scope": "controlled Chapman ECEF ground source, per-k O input, adiabatic O ray, thin Maxwell window and fixed RX",
        "H_bg": _complex(hb), "H_total": _complex(ht), "DeltaH": _complex(dh),
        "H_bg_direct_comparison": _complex(h_bg_direct),
        "received_power_bg_W": float(abs(hb)**2), "received_power_total_W": float(abs(ht)**2),
        "delta_identity_error": float(abs(ht-hb-dh)),
        "window_center_ecef_km": context["center"].tolist(), "window_height_km": context["height_km"],
        "B_ecef_T": context["snapshot"].B_ecef_T.tolist(),
        "parallel_uv": context["parallel"].tolist(), "perpendicular_uv": context["perpendicular"].tolist(),
        "coarse_grid": [coarse["n"], coarse["slices"]], "fine_grid": [fine["n"], fine["slices"]],
        "grid_spacing_m": fine["grid_spacing_m"], "Ne_center_m3": fine["center_ne_m3"],
        "body_fraction_peak": fine["strength"], "body_sigma_s_m": fine["sigma_s_m"],
        "window_thickness_m": fine["thickness_m"], "parallel_radius_m": fine["parallel_radius_m"],
        "perpendicular_radius_m": fine["perpendicular_radius_m"],
        "complex_delta_grid_layer_refinement_relative": float(abs(dh-coarse["delta_H"])/max(abs(dh), 1.e-30)),
        "source_grid_Hbg_relative": float(abs(hb-hb21)/abs(hb)),
        "source_grid_direct_Hbg_relative": float(abs(h_bg_direct-h_bg_direct21)/abs(h_bg_direct)),
        "source_grid_DeltaH_relative": float(abs(dh-dh21)/max(abs(dh), 1.e-30)),
        "background_window_reprojection_relative": float(abs(hb-h_bg_direct)/abs(hb)),
        "direct_vs_window_background_error_abs": float(abs(hb-h_bg_direct)),
        "direct_vs_window_background_error_relative_to_DeltaH": float(abs(hb-h_bg_direct)/abs(dh)),
        "total_window_reprojection_relative": float(abs(ht-hb-dh)/abs(ht)),
        "zero_delta_H_abs": float(abs(zero["delta_H"])),
        "zero_max_S_minus_S0": float(np.max(abs(zero["S"]-zero["S0"]))),
        "source_4W_phase_scale_background_relative": float(abs(hbg_scaled-factor*hb)/abs(factor*hb)),
        "source_4W_phase_scale_delta_relative": float(abs(dh_scaled-factor*dh)/abs(factor*dh)),
        "window_incident_power_W": float(np.sum(abs(fine["incident"])**2)*fine["grid_spacing_m"]**2),
        "source_to_window_gaussian_L2_relative": gaussian_error,
        "source_to_window_maslov_index": transports[-1]["maslov_index"],
        "source_to_window_center_complex_residual": transports[-1]["center_complex_residual"],
        "split_step_delta_H": _complex(fine["split_delta_H"]),
        "split_step_vs_screen_delta_relative": fine["split_relative_error"],
        "source_X_power_W": input_x_power,
        "source_X_power_scope": "pointwise local projection diagnostic, not a physical independent X input power",
        "source_spectral_port_powers_W": spectral_sources[31]["port_power_W"].tolist(),
        "source_spectral_sampled_flux_W": spectral_sources[31]["sampled_normal_flux_W"],
        "source_spectral_net_port_power_W": spectral_sources[31]["net_port_power_W"],
        "source_spectral_EH_reconstruction_relative": spectral_sources[31]["spectrum_state_reconstruction_relative"],
        "source_spectral_non_O_positive_power_W": spectral_sources[31]["non_O_positive_power_W"],
        "source_spectral_non_O_21_power_W": spectral_sources[21]["non_O_positive_power_W"],
        "source_spectral_non_O_power_margin": non_o_power_margin,
        "source_spectral_non_O_to_DeltaH_bound_abs": non_o_input_bound,
        "source_spectral_vs_pointwise_O_relative_l2": spectral_sources[31]["relative_to_local_O_l2"],
        "source_spectral_frozen_Ne_m3": spectral_sources[31]["frozen_source_Ne_m3"],
        "source_sampled_Ne_range_m3": spectral_sources[31]["sampled_source_Ne_range_m3"],
        "pointwise_O_H_bg": _complex(local_hb), "pointwise_O_DeltaH": _complex(local_dh),
        "spectral_vs_pointwise_DeltaH_relative": float(abs(dh-local_dh)/max(abs(dh), 1.e-30)),
        "S0_X_power_W": fine["background_X_power_W"],
        "S0_upgoing_power_W": fine["background_up_power_W"],
        "DeltaS_X_scattered_power_W": fine["X_power_W"],
        "DeltaS_upgoing_scattered_power_W": fine["up_power_W"],
        "local_feedback_norm_bound": fine["feedback_norm_bound"],
        "DeltaS_generated_mode_rx_bound_abs": fine["omitted_rx_amplitude_bound"],
        "pointwise_X_column_legacy_diagnostic_abs": source_x_delta_bound,
        "window_O_projection_difference_center_port_norm_W": residual_power,
        "source_residual_cone_sin_theta": source_cone_sin,
        "window_scan_cone_sin_theta": window_cone_sin,
        "source_cone_mapped_to_window_O_ray_sin_theta": mapped_cone_sin,
        "sampled_window_tangent_inscribed_sin_theta": sampled_tangent_inscribed_sin,
        "window_O_difference_outside_cone_fraction": tail_fraction,
        "window_O_difference_outside_cone_amplitude": float(residual_tail),
        "sampled_full_DeltaS_operator_norm": delta_operator,
        "sampled_full_DeltaS_budget_margin": operator_margin,
        "full_DeltaS_operator_budget_estimate": budget_delta_operator,
        "window_O_difference_to_DeltaH_bound_abs": eh_residual_delta_bound,
        "source_eh_difference_budget_scope": "per-k O and pointwise O use the same adiabatic O canonical map; positive E/H difference at the window; finite-sample DeltaS and outside-cone norm 2",
        "S0_return_to_DeltaH_cross_bound_abs": delta_background_cross_bound,
        "modeled_total_DeltaH_omission_bound_abs": float(modeled_omission_delta),
        "modeled_total_DeltaH_omission_bound_relative": float(modeled_omission_delta/max(abs(dh), 1.e-30)),
        "low_layer_sampled_tx_phase_indicator_rad": tx_phase,
        "low_layer_sampled_rx_phase_indicator_rad": rx_phase,
        "low_layer_phase_to_DeltaH_tx_relative_estimate": float(tx_phase_effect/max(abs(dh), 1.e-30)),
        "low_layer_phase_to_DeltaH_rx_relative_estimate": float(rx_phase_effect/max(abs(dh), 1.e-30)),
        "background_mode_omission_bound_abs": float(background_omission),
        "background_mode_omission_bound_relative": float(background_omission/abs(hb)),
        "angular_spectrum_999_sin_theta": fine["angular_spectrum_999_sin_theta"],
        "receiver_kernel_center_complex_residual": fine["canonical_center_complex_residual"],
        "receiver_kernel_maslov_index": fine["canonical_maslov_index"],
        "method": "actual E/H to continuous O port, 2D AH canonical integral, 4x4 Maxwell S/S0 layers, fixed RX integral",
        "limitations": "controlled frozen-source O ports and adiabatic paraxial O path; full-background O-to-X conversion and actual independent non-O ray paths are not validated; finite angular samples are not a continuous-domain proof"}
    result["combined_DeltaH_model_numerical_phase_relative_estimate"] = (
        result["modeled_total_DeltaH_omission_bound_relative"]
        +result["complex_delta_grid_layer_refinement_relative"]
        +result["source_grid_DeltaH_relative"]
        +result["split_step_vs_screen_delta_relative"]
        +result["low_layer_phase_to_DeltaH_tx_relative_estimate"]
        +result["low_layer_phase_to_DeltaH_rx_relative_estimate"])
    (OUT/"scatter_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(f"S4r-b actual-source H_bg={hb}; H_total={ht}; DeltaH={dh}", flush=True)
    print(f"source grid DeltaH={result['source_grid_DeltaH_relative']:.3g}; window={result['complex_delta_grid_layer_refinement_relative']:.3g}; omissions={result['modeled_total_DeltaH_omission_bound_relative']:.3g}", flush=True)
    return result
