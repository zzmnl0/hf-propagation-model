"""Controlled one-way O/X Jones response with two transverse Ne variations.

The exterior is a planar, lossless linear-Ne layer with B along v.  A source
is imposed just above the finite scattering window; the fixed receiver is
below it.  This is a controlled wave/ray interface, not a ground antenna or
an implementation for a general three-dimensional ionosphere.
"""

from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
from scipy.constants import c
from scipy.integrate import quad

from .layered_reflection import layered_reflection_operator
from .periodic import solve_periodic_slab
from .propagation import _power_inner
from .reflection import ReflectionCase, _context, _model, _pack_rays, _port, _project, _trace_lower
from .reflection_transport import transport_to_match


MATCH_GAP_KM = 3.0
BUFFER_KM = 0.75
MAXWELL_STEP_M = 5.0
OVERLAP_SAMPLES = 101
AH_MAX_STEP_KM = 1.0


def _physical_templates(window):
    """Freeze two source and two RX E/H fields at the central frequency.

    All templates have the same 2-D spectral support and asymmetric phases;
    the subsequent grids use these physical fields, not new local eigenfields.
    """
    support = {(0, 0): 1.0, (1, 0): 0.04, (-1, 0): 0.04,
               (0, 1): 0.04, (0, -1): 0.04}
    norm = np.sqrt(sum(value**2 for value in support.values()))
    templates = {"source": [], "receiver": []}
    for name in templates:
        for branch in ("O", "X"):
            electric = np.zeros((len(window["indices"]), 3), dtype=complex)
            magnetic = np.zeros_like(electric)
            for i, (u, v) in enumerate(window["indices"]):
                amplitude = support.get((int(u), int(v)), 0.0) / norm
                if not amplitude:
                    continue
                phase = .39*u + .27*v if name == "source" else -.23*u + .41*v
                group = (window["slabs"][i].right_ports.forward if name == "source"
                         else window["slabs"][i].left_ports.backward)
                port = _port(group, branch)[1]
                weight = amplitude * np.exp(1j*phase)
                electric[i] = weight * port.electric_suv
                magnetic[i] = weight * port.magnetic_suv
            templates[name].append({
                "indices": window["indices"].copy(), "electric": electric, "magnetic": magnetic,
                "periods": window["periods_m"].copy(),
                "carrier": window["carrier_kuv_rad_m"].copy(), "basis": window["basis"].copy(),
            })
    return templates


def _port_overlap(new, old, direction):
    return np.array([[direction * _power_inner(a.electric_suv, a.magnetic_suv,
                                               b.electric_suv, b.magnetic_suv)
                      for b in old] for a in new])


def _block_reflection(case, frequency, slab, ku, kv, overlap_samples=OVERLAP_SAMPLES):
    gradient = case.upper_n2_slope_per_km * case.frequency_hz**2 / case.plasma_coefficient
    args = (frequency, ku, kv, case.background_Ne_m3, gradient,
            case.magnetic_field_v_T, case.plasma_coefficient)
    turn = layered_reflection_operator(*args, match_gap_km=MATCH_GAP_KM,
                                       evanescent_buffer_km=BUFFER_KM, step_m=MAXWELL_STEP_M)
    full = layered_reflection_operator(*args, start_height_km=0.0,
                                       evanescent_buffer_km=BUFFER_KM, step_m=MAXWELL_STEP_M)
    start = slab.right_ports
    transport = transport_to_match(case, frequency, ku, kv, turn["match_height_km"],
                                   start, turn["ports"], overlap_samples=overlap_samples,
                                   max_step_km=AH_MAX_STEP_KM)
    # Explicitly relate the full-wave reference's port gauge to the actual
    # scattering-window ports, even if they currently coincide numerically.
    to_full = _port_overlap(full["ports"].forward, start.forward, 1)
    from_full = _port_overlap(start.backward, full["ports"].backward, -1)
    reference = from_full @ full["R"] @ to_full
    hybrid = transport["T_down"] @ turn["R"] @ transport["T_up"]
    return {"R": hybrid, "R_full": reference, "R_turn": turn["R"],
            "T_up": transport["T_up"], "T_down": transport["T_down"],
            "turn": turn, "transport": transport,
            "window_forward_state": np.column_stack([p.state for p in start.forward]),
            "window_backward_state": np.column_stack([p.state for p in start.backward]),
            "window_forward_k": np.stack([p.k_suv_rad_m for p in start.forward]),
            "window_backward_k": np.stack([p.k_suv_rad_m for p in start.backward]),
            "reference_port_gauge_error": float(max(
                np.linalg.norm(to_full.conj().T @ to_full - np.eye(2)),
                np.linalg.norm(from_full.conj().T @ from_full - np.eye(2))))}


def _blocks_matrix(blocks, key):
    n = len(blocks)
    result = np.zeros((2*n, 2*n), dtype=complex)
    for i, block in enumerate(blocks):
        result[2*i:2*i+2, 2*i:2*i+2] = block[key]
    return result


def _solve(S, R, U, V, lower_phase):
    m = R.shape[0]
    rr, lr = S[m:, m:], S[:m, m:]
    operator = np.eye(m) - R @ rr
    rhs = R @ U
    A = np.linalg.solve(operator, rhs)
    B = rr @ A
    L = lr @ A
    J = V.conj().T @ (np.exp(1j*lower_phase)[:, None] * L)
    p_src = U.conj().T @ U + U.conj().T @ B + B.conj().T @ U
    p_tx = L.conj().T @ L
    residual = np.linalg.norm(operator @ A - rhs) / max(np.linalg.norm(rhs), 1e-30)
    budget = np.linalg.norm(p_src - p_tx, 2) / max(np.linalg.norm(p_src, 2), 1e-30)
    return {"A": A, "B": B, "L": L, "J": J, "P_source": p_src, "P_transmitted": p_tx,
            "feedback_residual": float(residual), "power_matrix_residual": float(budget)}


def _rephase_error(S, R, U, V, phase, expected):
    """Independently rephase each upper/lower physical port and re-solve."""
    m = len(phase)
    k = np.arange(m)
    d_f = np.exp(1j * (.19 + .137*k))
    d_b = np.exp(1j * (-.31 + .093*k))
    d_l = np.exp(1j * (.47 - .071*k))
    # Only the used right-input columns are needed; make the unused columns
    # explicit zeros so _solve uses exactly the same block convention.
    transformed = np.zeros_like(S)
    transformed[m:, m:] = d_f.conj()[:, None] * S[m:, m:] * d_b[None, :]
    transformed[:m, m:] = d_l.conj()[:, None] * S[:m, m:] * d_b[None, :]
    r_new = d_b.conj()[:, None] * R * d_f[None, :]
    u_new, v_new = d_f.conj()[:, None]*U, d_l.conj()[:, None]*V
    J = _solve(transformed, r_new, u_new, v_new, phase)["J"]
    return float(np.linalg.norm(J - expected, 2) / max(np.linalg.norm(U, 2), 1e-30))


def _x_geometric_phase(case, frequency, ku, height_km):
    """Independent truncated qv=0 X C/K integral in the linear background."""
    k0 = 2*np.pi*frequency/c
    y = 27_992_489_872.333 * case.magnetic_field_v_T / frequency
    x0 = case.plasma_coefficient * case.background_Ne_m3 / frequency**2
    dx = case.upper_n2_slope_per_km * (case.frequency_hz/frequency)**2 / 1000
    def integrand(z):
        x = x0 + dx*z
        S, D = 1 - x/(1-y*y), -x*y/(1-y*y)
        dS, dD = -dx/(1-y*y), -dx*y/(1-y*y)
        F = S-D*D/S
        dF = dS-2*D*dD/S + D*D*dS/(S*S)
        g = ku*D/S
        dg = ku*(dD*S-D*dS)/(S*S)
        return (-dg + dF*g/F) / np.sqrt(k0*k0*F-ku*ku)
    return float(quad(integrand, 0., 1000*height_km, epsabs=1e-11, epsrel=1e-11)[0])


def _build_sample(case, size, frequency, templates, cache, context=None):
    lower, _, window, u_only, density_u = context or _context(case, size, frequency)
    del lower
    n = len(window["indices"])
    v = np.arange(size) * case.period_v_m / size
    density = density_u + window["left_medium"].Ne_m3 * .03 * np.cos(2*np.pi*v/case.period_v_m)[None, :]
    periodic = solve_periodic_slab(window, window["left_medium"], density)
    U = np.column_stack([_project(window, t, "source") for t in templates["source"]])
    V = np.column_stack([_project(window, t, "receiver") for t in templates["receiver"]])
    blocks, lower_rays, lower_phases = [], [], []
    lower_models = {branch: _model(replace(case, branch=branch), frequency, 0.)
                    for branch in ("O", "X")}
    for i, (pair, slab, kt) in enumerate(zip(window["indices"], window["slabs"], window["tangent_k_rad_m"])):
        if tuple(p.label for p in slab.right_ports.forward) != ("O", "X") or tuple(
                p.label for p in slab.right_ports.backward) != ("O", "X"):
            raise ValueError("unexpected upper O/X port ordering")
        key = (float(frequency), int(pair[0]), int(pair[1]))
        if key not in cache:
            print(f"  f={frequency:.0f} Hz grid={size} bin=({pair[0]},{pair[1]}) {i+1}/{n}", flush=True)
            cache[key] = _block_reflection(case, frequency, slab, *kt)
        block = cache[key]
        # Cache reuse across 3/5 grids is safe only for the same physical port gauges.
        for direction in ("forward", "backward"):
            group = getattr(slab.right_ports, direction)
            state = np.column_stack([p.state for p in group])
            k = np.stack([p.k_suv_rad_m for p in group])
            if (not np.allclose(state, block["window_"+direction+"_state"], rtol=0, atol=1e-10)
                    or not np.allclose(k, block["window_"+direction+"_k"], rtol=0, atol=1e-12)):
                raise ValueError("cached angular bin has a different port gauge or wavevector")
        blocks.append(block)
        for branch in ("O", "X"):
            port = _port(slab.left_ports.backward, branch)[1]
            ray, phase = _trace_lower(case, lower_models[branch], port)
            lower_rays.append(ray)
            lower_phases.append(phase)
    R, R_full = _blocks_matrix(blocks, "R"), _blocks_matrix(blocks, "R_full")
    phase = np.asarray(lower_phases)
    actual = _solve(periodic.S, R, U, V, phase)
    background = _solve(periodic.S0, R, U, V, phase)
    u_control = _solve(u_only.S, R, U, V, phase)
    full_reference = _solve(periodic.S, R_full, U, V, phase)
    return {"frequency_hz": frequency, "window": window, "density": density,
            "density_u": density_u, "S": periodic.S, "S0": periodic.S0, "S_u": u_only.S,
            "matching_condition": periodic.matching_condition,
            "indices": window["indices"], "U": U, "V": V, "R": R, "R_full": R_full,
            "lower_phase": phase, "lower_rays": lower_rays,
            "up_rays": [r for b in blocks for r in b["transport"]["upward_rays"]],
            "down_rays": [r for b in blocks for r in b["transport"]["downward_rays"]],
            "blocks": blocks, "actual": actual, "background": background,
            "u_control": u_control, "full_reference": full_reference,
            "rephase_error": _rephase_error(periodic.S, R, U, V, phase, actual["J"])}


def _save_samples(data, prefix, samples, collapse=False):
    """Save everything needed to replay the feedback and actual AH paths."""
    def save(name, values):
        value = np.asarray(values)
        data[prefix+name] = value[0] if collapse else value
    for key in ("frequency_hz", "indices", "density", "density_u", "S", "S0", "S_u",
                "R", "R_full", "U", "V", "lower_phase", "matching_condition", "rephase_error"):
        save(key, [s[key] for s in samples])
    for name in ("actual", "background", "u_control", "full_reference"):
        for key in ("A", "B", "L", "J", "P_source", "P_transmitted",
                    "feedback_residual", "power_matrix_residual"):
            save(name+"_"+key, [s[name][key] for s in samples])
    for name in ("R_turn", "T_up", "T_down"):
        save(name, [[b[name] for b in s["blocks"]] for s in samples])
    for name in ("match_height_km", "turn_heights_km", "step_m", "step_count", "unitarity_residual"):
        save(name, [[b["turn"][name] for b in s["blocks"]] for s in samples])
    for name in ("upward_action_samples_rad", "downward_action_samples_rad", "sample_heights_km",
                 "max_endpoint_k_relative_error", "max_overlap_polar_deviation",
                 "max_step_overlap_offdiagonal", "max_dispersion_residual"):
        save(name, [[b["transport"][name] for b in s["blocks"]] for s in samples])
    save("reference_port_gauge_error", [[b["reference_port_gauge_error"] for b in s["blocks"]]
                                        for s in samples])
    for group in ("up_rays", "down_rays", "lower_rays"):
        for key, value in _pack_rays(samples, group).items():
            data[prefix+group+"_"+key] = value[0] if collapse else value


def run_two_transverse_case():
    case = ReflectionCase(magnetic_field_v_T=45e-6, branch="O")
    center_context = _context(case, 3, case.frequency_hz)
    templates = _physical_templates(center_context[2])
    cache = {}
    frequencies = case.frequency_hz + np.array([-10., 0., 10.])
    samples = []
    for frequency in frequencies:
        context = center_context if frequency == case.frequency_hz else None
        samples.append(_build_sample(case, 3, frequency, templates, cache, context))
    print("  assembling 5x5 angular spectrum", flush=True)
    grid5 = _build_sample(case, 5, case.frequency_hz, templates, cache)
    center = samples[1]
    all_samples = samples + [grid5]
    values = {}
    values["reflection_block_error"] = max(float(np.linalg.norm(b["R"]-b["R_full"], 2))
                                            for s in all_samples for b in s["blocks"])
    values["fixed_rx_reference_error_per_source_amplitude"] = max(
        float(np.linalg.norm(s["actual"]["J"]-s["full_reference"]["J"], 2)
              / np.linalg.norm(s["U"], 2)) for s in all_samples)
    values["angular_spectrum_3_to_5_jones_relative"] = float(
        np.linalg.norm(center["actual"]["J"]-grid5["actual"]["J"])
        / np.linalg.norm(grid5["actual"]["J"]))
    values["feedback_residual"] = max(s[name]["feedback_residual"] for s in all_samples
                                      for name in ("actual", "background", "u_control", "full_reference"))
    values["power_matrix_budget_residual"] = max(s[name]["power_matrix_residual"] for s in all_samples
                                                  for name in ("actual", "background", "u_control", "full_reference"))
    values["port_rephasing_rx_error_per_source"] = max(s["rephase_error"] for s in all_samples)
    values["AH_dispersion_residual"] = max(b["transport"]["max_dispersion_residual"]
                                           for s in all_samples for b in s["blocks"])
    values["max_endpoint_k_relative_error"] = max(b["transport"]["max_endpoint_k_relative_error"]
                                                 for s in all_samples for b in s["blocks"])

    # Recompute one actual 101-sample transfer with 201 samples, keeping the
    # identical physical match plane, local block and rays/numerical settings.
    i = int(np.flatnonzero(np.all(center["indices"] == [0, 1], axis=1))[0])
    selected = center["blocks"][i]
    ku, kv = center["window"]["tangent_k_rad_m"][i]
    refined = transport_to_match(case, case.frequency_hz, ku, kv, selected["turn"]["match_height_km"],
                                 center["window"]["slabs"][i].right_ports, selected["turn"]["ports"],
                                 overlap_samples=201, max_step_km=AH_MAX_STEP_KM)
    refined_R = refined["T_down"] @ selected["R_turn"] @ refined["T_up"]
    values["overlap_101_to_201_reflection_change"] = float(np.linalg.norm(refined_R-selected["R"], 2))

    # Independent qv=0 X geometric-phase control using the C/K integral.
    ci = int(np.flatnonzero(np.all(center["indices"] == [0, 0], axis=1))[0])
    block = center["blocks"][ci]
    start = center["window"]["slabs"][ci].right_ports
    match = block["turn"]["ports"]
    upward = block["transport"]["upward_action_samples_rad"][1]
    downward = block["transport"]["downward_action_samples_rad"][1]
    up_gauge = (_port(match.forward, "X")[1].magnetic_suv[2]
                / _port(start.forward, "X")[1].magnetic_suv[2])
    down_gauge = (_port(start.backward, "X")[1].magnetic_suv[2]
                  / _port(match.backward, "X")[1].magnetic_suv[2])
    # The S4d C/K correction is the complete up-and-down exterior phase;
    # each one-way port overlap contributes one half in the qv=0 limit.
    geometric = np.angle(block["T_up"][1, 1] * block["T_down"][1, 1] * up_gauge * down_gauge
                         * np.exp(-1j*((upward[-1]-upward[0])+(downward[-1]-downward[0]))))
    expected_geometric = _x_geometric_phase(case, case.frequency_hz, float(case.carrier[0]),
                                            block["turn"]["match_height_km"])
    values["qv0_x_geometric_phase_error_rad"] = float(abs(np.angle(np.exp(1j*(geometric-expected_geometric)))))

    # The same operator solver at exactly zero perturbation must recover S0.
    zero = solve_periodic_slab(center["window"], center["window"]["left_medium"],
                               np.full_like(center["density"], case.background_Ne_m3)).S
    values["zero_perturbation_S_error"] = float(np.linalg.norm(zero-center["S0"], 2))
    zero_response = _solve(zero, center["R"], center["U"], center["V"], center["lower_phase"])
    values["zero_perturbation_rx_error"] = float(np.linalg.norm(zero_response["J"]-center["background"]["J"], 2))

    # Center-bin, down-going O/X incidence and cross-O/X transmission to qv != 0.
    n = len(center["indices"])
    center_bin = ci
    cross_v, cross_v_control = [], []
    for incoming, outgoing in ((0, 1), (1, 0)):
        rows = [2*j+outgoing for j, pair in enumerate(center["indices"]) if pair[1] != 0]
        col = 2*n + 2*center_bin + incoming
        cross_v.append(float(np.linalg.norm(center["S"][rows, col])**2))
        cross_v_control.append(float(np.linalg.norm(center["S_u"][rows, col])**2))

    limits = {"reflection_block_error": 2e-3, "fixed_rx_reference_error_per_source_amplitude": 2e-3,
              "angular_spectrum_3_to_5_jones_relative": 2e-3, "feedback_residual": 1e-10,
              "power_matrix_budget_residual": 1e-8, "port_rephasing_rx_error_per_source": 1e-9,
              "AH_dispersion_residual": 1e-8, "overlap_101_to_201_reflection_change": 2e-3,
              "qv0_x_geometric_phase_error_rad": 1e-5,
              "zero_perturbation_S_error": 1e-10, "zero_perturbation_rx_error": 1e-10}
    metrics = {key: {"value": float(values[key]), "limit": limit,
                     "pass": bool(np.isfinite(values[key]) and values[key] <= limit)}
               for key, limit in limits.items()}
    metrics["cross_v_cross_OX_present"] = {"values": cross_v, "minimum": 1e-12,
                                            "pass": bool(min(cross_v) > 1e-12)}
    metrics["cross_v_cross_OX_u_only_control"] = {"values": cross_v_control, "limit": 1e-12,
                                                  "pass": bool(max(cross_v_control) <= 1e-12)}
    status = "PASS" if all(item["pass"] for item in metrics.values()) else "FAIL"
    data = {"frequencies_hz": frequencies, "background_Ne_m3": np.array(case.background_Ne_m3),
            "carrier_kuv_rad_m": case.carrier, "upper_origin_ecef_km": case.upper_origin,
            "receiver_origin_ecef_km": case.receiver_origin, "refined_R": refined_R,
            "refined_T_up": refined["T_up"], "refined_T_down": refined["T_down"],
            "geometric_phase_x_rad": np.array(geometric),
            "geometric_phase_x_reference_rad": np.array(expected_geometric),
            "zero_S": zero, "zero_J": zero_response["J"],
            "cross_v_cross_OX_power": np.asarray(cross_v),
            "cross_v_cross_OX_u_only_power": np.asarray(cross_v_control)}
    for side in ("source", "receiver"):
        for branch, template in zip(("O", "X"), templates[side]):
            for field in ("indices", "electric", "magnetic"):
                data[f"template_{side}_{branch}_{field}"] = template[field]
    _save_samples(data, "frequency_", samples)
    _save_samples(data, "grid5_", [grid5], collapse=True)
    source_mix = np.array([1., 1j])/np.sqrt(2)
    data["coherent_source_mix"] = source_mix
    data["coherent_mix_source_power"] = np.array(np.vdot(source_mix, center["actual"]["P_source"] @ source_mix).real)
    data["coherent_mix_transmitted_power"] = np.array(np.vdot(source_mix, center["actual"]["P_transmitted"] @ source_mix).real)
    out = Path(__file__).resolve().parents[1] / "output2" / "ray_wave_oneway" / "s4" / "two_transverse_reflection"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "observables.npz", **data)
    summary = {"status": status, "scope": "controlled planar magnetic one-way source-window-reflection-fixed RX",
               "geometry": "B along v; linear Ne outside; 0.05 cos(u)+0.03 cos(v) inside window",
               "source_location": "imposed upward field at upper window face", "receiver_location": "fixed plane below window",
               "O_X_order": ["O", "X"], "physical_Ne_fixed_across_frequency": True,
               "frequency_offsets_hz": [-10., 0., 10.], "grid_sizes": [3, 5],
               "cross_v_cross_OX_power_O_to_X_X_to_O": cross_v,
               "cross_v_cross_OX_u_only_control_power": cross_v_control,
               "center_actual_J_real": center["actual"]["J"].real.tolist(),
               "center_actual_J_imag": center["actual"]["J"].imag.tolist(),
               "center_delta_J_vs_u_only_real": (center["actual"]["J"]-center["u_control"]["J"]).real.tolist(),
               "center_delta_J_vs_u_only_imag": (center["actual"]["J"]-center["u_control"]["J"]).imag.tolist(),
               "max_endpoint_k_relative_error_diagnostic": values["max_endpoint_k_relative_error"]}
    manifest = {"command": "python -B -m ray_wave_oneway --case two-transverse-reflection",
                "parameters": asdict(case), "transverse_v_fraction": .03,
                "physical_template_support": [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]],
                "physical_template_side_amplitude": .04,
                "numerics": {"match_gap_km": MATCH_GAP_KM, "evanescent_buffer_km": BUFFER_KM,
                             "maxwell_max_step_m": MAXWELL_STEP_M, "overlap_samples": OVERLAP_SAMPLES,
                             "AH_max_step_km": AH_MAX_STEP_KM, "refined_overlap_samples": 201},
                "field_convention": "exp(+i*k.r-i*omega*t)",
                "S_convention": "inputs [left forward,right backward], outputs [left backward,right forward]",
                "feedback": "A=(I-R*S_RR)^-1*R*U; B=S_RR*A; L=S_LR*A; J=V^H*T_lower*L",
                "source_power_matrix": "U^H*U+U^H*B+B^H*U", "arrays": sorted(data)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    (out / "validation.json").write_text(json.dumps({"status": status, "metrics": metrics}, indent=2,
                                                     allow_nan=False), encoding="utf-8")
    print(f"two-transverse reflection: {status}; results {out}", flush=True)
    return status == "PASS"
