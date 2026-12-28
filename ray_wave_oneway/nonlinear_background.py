"""Controlled planar Chapman-background AH/Maxwell one-way Jones case.

One frozen fixed-latitude/longitude Chapman profile supplies every AH ray,
local port and upper-layer Maxwell calculation.  The irregularity is a
periodic two-transverse modulation in a finite window; the imposed source and
receiver plane are local test ports, not ground antennas.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from models.geomagnetic_field_3d import ConstantGeomagneticField3D
from models.ne_provider_geocentric import ChapmanGeocentricNeProvider3D
from models.ray_tracer_ah_3d_ecef import RefractiveIndexAH3DECEF
from .background_profile import PlaneNeProfile
from .config import ONEWAY_AH_FD_SETTINGS, ONEWAY_L2_SETTINGS
from .layered_reflection import layered_reflection_operator
from .local_wave import MediumSnapshot, modal_ports
from .observables import phase_delay_s
from .periodic import solve_periodic_slab
from .propagation import _power_inner, prepare_windows
from .reflection import ReflectionCase, _pack_rays, _port
from .reflection_transport import transport_to_match
from .two_transverse import (AH_MAX_STEP_KM, BUFFER_KM, MATCH_GAP_KM,
                             MAXWELL_STEP_M, OVERLAP_SAMPLES, _blocks_matrix,
                             _port_overlap)


def _profile(case):
    source = ChapmanGeocentricNeProvider3D(case.earth_radius_km, foF2_MHz=9.5,
                                           hmF2_km=300., ymF2_km=30.)
    reference_height = float(case.upper_origin[0]-case.earth_radius_km)
    return PlaneNeProfile(source, reference_ecef_km=case.upper_origin,
                          normal_ecef=np.array([1., 0., 0.]), source_lat_deg=0., source_lon_deg=0.,
                          reference_height_km=reference_height, min_offset_km=-2.,
                          max_offset_km=300.-reference_height, frozen_time_s=case.medium_time_s)


def _models(case, frequency_hz, profile):
    field = ConstantGeomagneticField3D(np.array([0., 0., case.magnetic_field_v_T]))
    return {branch: RefractiveIndexAH3DECEF(
        profile, earth_radius_km=case.earth_radius_km, freq_MHz=frequency_hz/1e6,
        wave_mode=branch, geomagnetic_provider=field, plasma_coefficient=case.plasma_coefficient,
        integration_profile="L2", **ONEWAY_AH_FD_SETTINGS) for branch in ("O", "X")}


def _window(case, model, size, start, thickness):
    center = np.asarray(start) + np.array([thickness/2000, 0., 0.])
    layer = MediumSnapshot.from_ah_model(model, center, case.medium_time_s)
    modes = np.arange(-(size//2), size//2+1)
    indices = np.array([(u, v) for u in modes for v in modes])
    window = prepare_windows(model, layer, start, np.eye(3), thickness,
                             [case.period_u_m, case.period_v_m], indices, case.medium_time_s,
                             carrier_kuv_rad_m=case.carrier, allow_ne_gradient=True)
    return window, layer


def _redheffer(first, second):
    """Compose two complete scattering matrices with identical internal ports."""
    m = first.shape[0]//2
    a11, a12, a21, a22 = first[:m, :m], first[:m, m:], first[m:, :m], first[m:, m:]
    b11, b12, b21, b22 = second[:m, :m], second[:m, m:], second[m:, :m], second[m:, m:]
    operator = np.eye(m)-a22 @ b11
    y_left = np.linalg.solve(operator, a21)
    y_right = np.linalg.solve(operator, a22 @ b12)
    return np.block([[a11+a12 @ b11 @ y_left, a12 @ (b11 @ y_right+b12)],
                     [b21 @ y_left, b22+b21 @ y_right]])


def _window_matrices(case, model, size, slices):
    matrices = {"S": None, "S0": None, "Su": None}
    windows = []
    for part in range(slices):
        thickness = case.thickness_m/slices
        start = case.entrance + np.array([part*thickness/1000, 0., 0.])
        window, layer = _window(case, model, size, start, thickness)
        u = np.arange(size)*case.period_u_m/size
        v = np.arange(size)*case.period_v_m/size
        density_u = layer.Ne_m3*(1.+case.irregularity_fraction*np.cos(2*np.pi*u/case.period_u_m))[:, None]
        density_u = np.broadcast_to(density_u, (size, size)).copy()
        density = density_u + layer.Ne_m3*.03*np.cos(2*np.pi*v/case.period_v_m)[None, :]
        full = solve_periodic_slab(window, layer, density, background_ne_m3=layer.Ne_m3)
        u_only = solve_periodic_slab(window, layer, density_u, background_ne_m3=layer.Ne_m3)
        current = {"S": full.S, "S0": full.S0, "Su": u_only.S}
        for name in matrices:
            matrices[name] = current[name] if matrices[name] is None else _redheffer(matrices[name], current[name])
        windows.append(window)
    return {**matrices, "windows": windows}


def _receiver_ports(case, model, window):
    medium = MediumSnapshot.from_ah_model(model, case.receiver_origin, case.medium_time_s)
    return [modal_ports(medium, np.eye(3), ku, kv) for ku, kv in window["tangent_k_rad_m"]]


def _physical_templates(window, receiver_ports):
    support = {(0, 0): 1., (1, 0): .04, (-1, 0): .04, (0, 1): .04, (0, -1): .04}
    norm = np.sqrt(sum(value**2 for value in support.values()))
    templates = {"source": [], "receiver": []}
    for name in templates:
        for branch in ("O", "X"):
            electric = np.zeros((len(window["indices"]), 3), dtype=complex)
            magnetic = np.zeros_like(electric)
            for i, (u, v) in enumerate(window["indices"]):
                amp = support.get((int(u), int(v)), 0.)/norm
                if not amp:
                    continue
                phase = .39*u+.27*v if name == "source" else -.23*u+.41*v
                group = (window["slabs"][i].right_ports.forward if name == "source"
                         else receiver_ports[i].backward)
                port = _port(group, branch)[1]
                electric[i] = amp*np.exp(1j*phase)*port.electric_suv
                magnetic[i] = amp*np.exp(1j*phase)*port.magnetic_suv
            templates[name].append({"indices": window["indices"].copy(), "electric": electric,
                                    "magnetic": magnetic, "periods": window["periods_m"].copy(),
                                    "carrier": window["carrier_kuv_rad_m"].copy(), "basis": window["basis"].copy()})
    return templates


def _project(window, receiver_ports, templates, side):
    result = np.zeros((2*len(window["indices"]), 2), dtype=complex)
    for j, template in enumerate(templates[side]):
        if (not np.array_equal(window["periods_m"], template["periods"])
                or not np.array_equal(window["carrier_kuv_rad_m"], template["carrier"])
                or not np.allclose(window["basis"], template["basis"], rtol=0, atol=1e-12)):
            raise ValueError("physical source or receiver basis differs from the current window")
        lookup = {tuple(pair): i for i, pair in enumerate(template["indices"])}
        for i, pair in enumerate(window["indices"]):
            entry = lookup.get(tuple(pair))
            if entry is None:
                continue
            ports = (window["slabs"][i].right_ports.forward if side == "source"
                     else receiver_ports[i].backward)
            sign = 1. if side == "source" else -1.
            for k, port in enumerate(ports):
                result[2*i+k, j] = sign*_power_inner(port.electric_suv, port.magnetic_suv,
                                                    template["electric"][entry], template["magnetic"][entry])
    return result


def _block(case, profile, frequency, slab, ku, kv, models):
    args = (frequency, ku, kv, None, None, case.magnetic_field_v_T, case.plasma_coefficient)
    kwargs = {"ne_profile": profile, "match_gap_km": MATCH_GAP_KM,
              "evanescent_buffer_km": BUFFER_KM, "step_m": MAXWELL_STEP_M}
    turn = layered_reflection_operator(*args, **kwargs)
    full = layered_reflection_operator(*args, start_height_km=0., **kwargs)
    start = slab.right_ports
    transport = transport_to_match(case, frequency, ku, kv, turn["match_height_km"],
                                   start, turn["ports"], overlap_samples=OVERLAP_SAMPLES,
                                   max_step_km=AH_MAX_STEP_KM, models=models)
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
            "window_backward_k": np.stack([p.k_suv_rad_m for p in start.backward])}


def _solve(S, R, U, V, lower):
    m = R.shape[0]
    rr, lr = S[m:, m:], S[:m, m:]
    operator = np.eye(m)-R @ rr
    rhs = R @ U
    A = np.linalg.solve(operator, rhs)
    B, L = rr @ A, lr @ A
    J = V.conj().T @ lower @ L
    source = U.conj().T @ U+U.conj().T @ B+B.conj().T @ U
    transmitted = L.conj().T @ L
    return {"A": A, "B": B, "L": L, "J": J, "P_source": source, "P_transmitted": transmitted,
            "feedback_residual": float(np.linalg.norm(operator @ A-rhs)/max(np.linalg.norm(rhs), 1e-30)),
            "power_matrix_residual": float(np.linalg.norm(source-transmitted, 2)
                                           /max(np.linalg.norm(source, 2), 1e-30))}


def _rephase_error(S, R, U, V, lower, expected):
    m = R.shape[0]
    k = np.arange(m)
    f = np.exp(1j*(.19+.137*k))
    b = np.exp(1j*(-.31+.093*k))
    l = np.exp(1j*(.47-.071*k))
    rx = np.exp(1j*(-.33+.083*k))
    transformed = np.zeros_like(S)
    transformed[m:, m:] = f.conj()[:, None]*S[m:, m:]*b[None, :]
    transformed[:m, m:] = l.conj()[:, None]*S[:m, m:]*b[None, :]
    r_new = b.conj()[:, None]*R*f[None, :]
    t_new = rx.conj()[:, None]*lower*l[None, :]
    result = _solve(transformed, r_new, f.conj()[:, None]*U, rx.conj()[:, None]*V, t_new)
    return float(np.linalg.norm(result["J"]-expected, 2)/max(np.linalg.norm(U, 2), 1e-30))


def _sample(case, profile, size, frequency, templates, cache, slices=1, matrices=None):
    models = _models(case, frequency, profile)
    windows = matrices or _window_matrices(case, models["O"], size, slices)
    # The overall actual ports are the first left and the last right ports.
    first, last = windows["windows"][0], windows["windows"][-1]
    window = dict(first)
    if slices > 1:
        from types import SimpleNamespace
        window["slabs"] = [SimpleNamespace(left_ports=a.left_ports, right_ports=b.right_ports)
                           for a, b in zip(first["slabs"], last["slabs"])]
    receiver_ports = _receiver_ports(case, models["O"], window)
    U, V = (_project(window, receiver_ports, templates, name) for name in ("source", "receiver"))
    blocks, lower, lower_rays, lower_up_rays, lower_info = [], [], [], [], []
    n = len(window["indices"])
    for i, (pair, slab, kt, rx_ports) in enumerate(zip(window["indices"], window["slabs"],
                                                       window["tangent_k_rad_m"], receiver_ports)):
        key = (float(frequency), int(pair[0]), int(pair[1]))
        if key not in cache:
            print(f"  f={frequency:.0f} Hz grid={size} bin=({pair[0]},{pair[1]}) {i+1}/{n}", flush=True)
            cache[key] = _block(case, profile, frequency, slab, *kt, models)
        block = cache[key]
        for direction in ("forward", "backward"):
            group = getattr(slab.right_ports, direction)
            state = np.column_stack([p.state for p in group])
            k = np.stack([p.k_suv_rad_m for p in group])
            if (not np.allclose(state, block["window_"+direction+"_state"], rtol=0, atol=1e-10)
                    or not np.allclose(k, block["window_"+direction+"_k"], rtol=0, atol=1e-12)):
                raise ValueError("cached angular bin has a different window-port gauge")
        blocks.append(block)
        segment = transport_to_match(case, frequency, *kt, case.lower_distance_km,
                                     rx_ports, slab.left_ports, models=models,
                                     start_ecef_km=case.receiver_origin,
                                     overlap_samples=OVERLAP_SAMPLES, max_step_km=AH_MAX_STEP_KM)
        lower.append(segment["T_down"])
        lower_rays.extend(segment["downward_rays"])
        lower_up_rays.extend(segment["upward_rays"])
        lower_info.append(segment)
    R, Rfull = _blocks_matrix(blocks, "R"), _blocks_matrix(blocks, "R_full")
    T = np.zeros((2*n, 2*n), dtype=complex)
    for i, matrix in enumerate(lower):
        T[2*i:2*i+2, 2*i:2*i+2] = matrix
    responses = {name: _solve(windows[which], reflection, U, V, T)
                 for name, which, reflection in (("actual", "S", R), ("background", "S0", R),
                                                  ("u_control", "Su", R), ("full_reference", "S", Rfull))}
    return {"frequency_hz": frequency, "indices": window["indices"], "window": window,
            "S": windows["S"], "S0": windows["S0"], "Su": windows["Su"], "R": R, "R_full": Rfull,
            "T_lower": T, "U": U, "V": V, "blocks": blocks, "lower_info": lower_info,
            "up_rays": [ray for b in blocks for ray in b["transport"]["upward_rays"]],
            "down_rays": [ray for b in blocks for ray in b["transport"]["downward_rays"]],
            "lower_rays": lower_rays, "lower_up_rays": lower_up_rays,
            "rephase_error": _rephase_error(windows["S"], R, U, V, T, responses["actual"]["J"]),
            **responses}


def _save_samples(data, prefix, samples, collapse=False):
    def save(name, values):
        array = np.asarray(values)
        data[prefix+name] = array[0] if collapse else array
    for key in ("frequency_hz", "indices", "S", "S0", "Su", "R", "R_full", "T_lower", "U", "V",
                "rephase_error"):
        save(key, [sample[key] for sample in samples])
    for name in ("actual", "background", "u_control", "full_reference"):
        for key in ("A", "B", "L", "J", "P_source", "P_transmitted", "feedback_residual", "power_matrix_residual"):
            save(name+"_"+key, [sample[name][key] for sample in samples])
    for name in ("R_turn", "T_up", "T_down"):
        save(name, [[b[name] for b in sample["blocks"]] for sample in samples])
    for name in ("match_height_km", "turn_heights_km", "step_m", "step_count", "unitarity_residual"):
        save(name, [[b["turn"][name] for b in sample["blocks"]] for sample in samples])
    for name in ("upward_action_samples_rad", "downward_action_samples_rad", "sample_heights_km",
                 "max_endpoint_k_relative_error", "max_dispersion_residual"):
        save(name, [[b["transport"][name] for b in sample["blocks"]] for sample in samples])
        save("lower_"+name, [[value[name] for value in sample["lower_info"]] for sample in samples])
    for group in ("up_rays", "down_rays", "lower_rays", "lower_up_rays"):
        for key, value in _pack_rays(samples, group).items():
            data[prefix+group+"_"+key] = value[0] if collapse else value


def annotate_profile_identity(out, case, profile):
    """Make the authoritative physical profile explicit in the JSON receipts."""
    manifest_path, summary_path = out / "manifest.json", out / "summary.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    values = np.load(out / "observables.npz", allow_pickle=False)["profile_Ne_m3"]
    profile_ne = dict(zip(("window_bottom", "window_midpoint", "window_top", "receiver"),
                          map(float, values)))
    summary["profile_Ne_m3"] = profile_ne
    summary["profile_peak_Ne_m3"] = float(profile.provider.peak_Ne_m3)
    summary["background_authority"] = "frozen planar profile derived from the Chapman provider"
    manifest["background_authority"] = "profile_metadata and profile_Ne_m3; not legacy linear case values"
    manifest["legacy_case_fields_not_used_for_background"] = ["initial_n2", "upper_n2_slope_per_km"]
    manifest["profile_Ne_m3"] = profile_ne
    manifest["profile_peak_Ne_m3"] = float(profile.provider.peak_Ne_m3)
    manifest["profile_lift"] = "fixed source latitude/longitude; physical height is reference_height_km plus ECEF normal offset"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")


def run_nonlinear_background():
    case = ReflectionCase(magnetic_field_v_T=45e-6, branch="O")
    profile = _profile(case)
    center_models = _models(case, case.frequency_hz, profile)
    mid = _window_matrices(case, center_models["O"], 3, 1)
    receiver = _receiver_ports(case, center_models["O"], mid["windows"][0])
    templates = _physical_templates(mid["windows"][0], receiver)
    cache = {}

    # Evaluate the nonlinear qv != 0 AH/full-wave interface before launching
    # the full spectrum.  This also seeds the center-frequency cache.
    w = mid["windows"][0]
    i = int(np.flatnonzero(np.all(w["indices"] == [0, 1], axis=1))[0])
    probe = _block(case, profile, case.frequency_hz, w["slabs"][i], *w["tangent_k_rad_m"][i], center_models)
    probe_error = float(np.linalg.norm(probe["R"]-probe["R_full"], 2))
    print(f"  nonlinear q=(0,1) reflection error {probe_error:.6g}", flush=True)
    if probe_error > 2e-3:
        raise ValueError("representative nonlinear reflection exceeds the approved 2e-3 limit")
    cache[(case.frequency_hz, 0, 1)] = probe

    center = _sample(case, profile, 3, case.frequency_hz, templates, cache, matrices=mid)
    layers4 = _window_matrices(case, center_models["O"], 3, 4)
    layers8 = _window_matrices(case, center_models["O"], 3, 8)
    J1 = center["actual"]["J"]
    J4 = _solve(layers4["S"], center["R"], center["U"], center["V"], center["T_lower"])["J"]
    J8 = _solve(layers8["S"], center["R"], center["U"], center["V"], center["T_lower"])["J"]
    frozen_difference = float(np.linalg.norm(J1-J8)/np.linalg.norm(J8))
    slice_difference = float(np.linalg.norm(J4-J8)/np.linalg.norm(J8))
    if slice_difference > 1e-3:
        raise ValueError("4-to-8-layer RX convergence exceeds the approved 1e-3 limit")
    chosen_slices = 1 if frozen_difference <= 2e-3 else 8
    if chosen_slices > 1:
        center = _sample(case, profile, 3, case.frequency_hz, templates, cache, slices=8, matrices=layers8)
    print(f"  window slices={chosen_slices}, frozen/8={frozen_difference:.6g}, 4/8={slice_difference:.6g}", flush=True)

    frequencies = case.frequency_hz + np.array([-5., 0., 5.])
    samples = [_sample(case, profile, 3, frequencies[0], templates, cache, slices=chosen_slices), center,
               _sample(case, profile, 3, frequencies[2], templates, cache, slices=chosen_slices)]
    print("  assembling center-frequency 5x5 angular spectrum", flush=True)
    grid5 = _sample(case, profile, 5, case.frequency_hz, templates, cache, slices=chosen_slices)
    all_samples = samples+[grid5]
    values = {"reflection_block_error": max(float(np.linalg.norm(b["R"]-b["R_full"], 2))
                                            for s in all_samples for b in s["blocks"]),
              "fixed_rx_reference_error_per_source_amplitude": max(
                  float(np.linalg.norm(s["actual"]["J"]-s["full_reference"]["J"], 2)/np.linalg.norm(s["U"], 2))
                  for s in all_samples),
              "angular_spectrum_3_to_5_jones_relative": float(
                  np.linalg.norm(center["actual"]["J"]-grid5["actual"]["J"])/np.linalg.norm(grid5["actual"]["J"])),
              "feedback_residual": max(s[name]["feedback_residual"] for s in all_samples
                                       for name in ("actual", "background", "u_control", "full_reference")),
              "power_matrix_budget_residual": max(s[name]["power_matrix_residual"] for s in all_samples
                                                   for name in ("actual", "background", "u_control", "full_reference")),
              "port_rephasing_rx_error_per_source": max(s["rephase_error"] for s in all_samples),
              "AH_dispersion_residual": max(max(b["transport"]["max_dispersion_residual"] for b in s["blocks"])
                                            for s in all_samples),
              "lower_AH_dispersion_residual": max(max(item["max_dispersion_residual"] for item in s["lower_info"])
                                                  for s in all_samples),
              "window_four_to_eight_rx_relative": slice_difference,
              "window_frozen_to_eight_rx_relative": frozen_difference}
    limits = {"reflection_block_error": 2e-3, "fixed_rx_reference_error_per_source_amplitude": 2e-3,
              "angular_spectrum_3_to_5_jones_relative": 2e-3, "feedback_residual": 1e-10,
              "power_matrix_budget_residual": 1e-8, "port_rephasing_rx_error_per_source": 1e-9,
              "AH_dispersion_residual": 1e-8, "lower_AH_dispersion_residual": 1e-8,
              "window_four_to_eight_rx_relative": 1e-3}
    metrics = {name: {"value": float(values[name]), "limit": limit,
                      "pass": bool(np.isfinite(values[name]) and values[name] <= limit)}
               for name, limit in limits.items()}
    n = len(center["indices"])
    ci = int(np.flatnonzero(np.all(center["indices"] == [0, 0], axis=1))[0])
    cross, cross_control = [], []
    for incoming, outgoing in ((0, 1), (1, 0)):
        rows = [2*j+outgoing for j, pair in enumerate(center["indices"]) if pair[1] != 0]
        column = 2*n+2*ci+incoming
        cross.append(float(np.linalg.norm(center["S"][rows, column])**2))
        cross_control.append(float(np.linalg.norm(center["Su"][rows, column])**2))
    metrics["cross_v_cross_OX_present"] = {"values": cross, "minimum": 1e-12, "pass": bool(min(cross)>1e-12)}
    metrics["cross_v_cross_OX_u_only_control"] = {"values": cross_control, "limit": 1e-12,
                                                  "pass": bool(max(cross_control)<=1e-12)}
    status = "PASS" if all(item["pass"] for item in metrics.values()) else "FAIL"
    offsets = np.array([-case.thickness_m/1000, -case.thickness_m/2000, 0.,
                        -case.thickness_m/1000-case.lower_distance_km])
    profile_density = np.array([profile.ne_at_offset(float(offset), t=case.medium_time_s) for offset in offsets])
    data = {"frequencies_hz": frequencies, "profile_offsets_km": offsets, "profile_Ne_m3": profile_density,
            "carrier_kuv_rad_m": case.carrier, "upper_origin_ecef_km": case.upper_origin,
            "receiver_origin_ecef_km": case.receiver_origin,
            "window_S_1": mid["S"], "window_S_4": layers4["S"], "window_S_8": layers8["S"],
            "window_J_1": J1, "window_J_4": J4, "window_J_8": J8,
            "cross_v_cross_OX_power": np.asarray(cross), "cross_v_cross_OX_u_only_power": np.asarray(cross_control)}
    # Three physical frequencies provide a local phase derivative, not a
    # resolved power-delay spectrum.  Use the actual central-bin AH group
    # time as a phase-branch reference for each emitted/received mode.
    reference_delay, diagonal_delay = [], []
    for branch in range(2):
        ray = 2*ci+branch
        ref = sum(float(center[group][ray]["group_time_s"][-1])
                  for group in ("up_rays", "down_rays", "lower_rays"))
        delay = phase_delay_s(samples[2]["actual"]["J"][branch, branch],
                              samples[0]["actual"]["J"][branch, branch], 5.,
                              reference_delay_s=ref)
        reference_delay.append(ref)
        diagonal_delay.append(delay)
    source_power = np.real(np.diag(center["actual"]["P_source"]))
    receiver_power = np.abs(np.diag(center["actual"]["J"]))**2
    data["diagonal_AH_reference_delay_s"] = np.asarray(reference_delay)
    data["diagonal_phase_delay_s"] = np.asarray(diagonal_delay)
    data["diagonal_source_power_W"] = source_power
    data["diagonal_receiver_power_W"] = receiver_power
    data["diagonal_receiver_to_source_power"] = receiver_power/source_power
    for side in ("source", "receiver"):
        for branch, template in zip(("O", "X"), templates[side]):
            for field in ("indices", "electric", "magnetic"):
                data[f"template_{side}_{branch}_{field}"] = template[field]
    _save_samples(data, "frequency_", samples)
    _save_samples(data, "grid5_", [grid5], collapse=True)
    mix = np.array([1., 1j])/np.sqrt(2)
    data["coherent_source_mix"] = mix
    data["coherent_mix_source_power"] = np.array(np.vdot(mix, center["actual"]["P_source"] @ mix).real)
    data["coherent_mix_transmitted_power"] = np.array(np.vdot(mix, center["actual"]["P_transmitted"] @ mix).real)
    out = Path(__file__).resolve().parents[1] / "output2" / "ray_wave_oneway" / "s4" / "nonlinear_background"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "observables.npz", **data)
    summary = {"status": status, "scope": "planar Chapman background, periodic 2-D window, local fixed source/RX",
               "source_location": "imposed upward field at upper window face", "receiver_location": "fixed plane below window",
               "physical_Ne_fixed_across_frequency": True, "frequency_offsets_hz": [-5., 0., 5.],
               "grid_sizes": [3, 5], "formal_window_slices": chosen_slices,
               "window_frozen_to_eight_rx_relative": frozen_difference,
               "window_four_to_eight_rx_relative": slice_difference,
               "profile_Ne_bottom_mid_top_rx_m3": profile_density.tolist(),
               "cross_v_cross_OX_power_O_to_X_X_to_O": cross,
               "cross_v_cross_OX_u_only_control_power": cross_control,
               "diagonal_phase_delay_s_O_X": diagonal_delay,
               "diagonal_AH_reference_delay_s_O_X": reference_delay,
               "diagonal_source_power_W_O_X": source_power.tolist(),
               "diagonal_receiver_power_W_O_X": receiver_power.tolist(),
               "diagonal_receiver_to_source_power_O_X": (receiver_power/source_power).tolist(),
               "delay_status": "LOCAL_PHASE_DERIVATIVE_ONLY; POWER_DELAY_UNRESOLVED_AT_10_HZ_SPAN",
               "center_actual_J_real": center["actual"]["J"].real.tolist(),
               "center_actual_J_imag": center["actual"]["J"].imag.tolist(),
               "center_delta_J_vs_u_only_real": (center["actual"]["J"]-center["u_control"]["J"]).real.tolist(),
               "center_delta_J_vs_u_only_imag": (center["actual"]["J"]-center["u_control"]["J"]).imag.tolist()}
    manifest = {"command": "python -B -m ray_wave_oneway --case nonlinear-background",
                "parameters": asdict(case), "profile_metadata": profile.get_metadata(),
                "transverse_v_fraction": .03, "physical_template_support": [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]],
                "physical_template_side_amplitude": .04,
                "numerics": {"match_gap_km": MATCH_GAP_KM, "evanescent_buffer_km": BUFFER_KM,
                             "maxwell_max_step_m": MAXWELL_STEP_M, "overlap_samples": OVERLAP_SAMPLES,
                             "AH_max_step_km": AH_MAX_STEP_KM, "window_slices": chosen_slices,
                             "integration_L2": ONEWAY_L2_SETTINGS, "ah_spatial_derivative": ONEWAY_AH_FD_SETTINGS},
                "field_convention": "exp(+i*k.r-i*omega*t)",
                "S_convention": "inputs [left forward,right backward], outputs [left backward,right forward]",
                "feedback": "A=(I-R*S_RR)^-1*R*U; B=S_RR*A; L=S_LR*A; J=V^H*T_lower*L",
                "source_power_matrix": "U^H*U+U^H*B+B^H*U", "arrays": sorted(data)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    (out / "validation.json").write_text(json.dumps({"status": status, "metrics": metrics}, indent=2,
                                                     allow_nan=False), encoding="utf-8")
    annotate_profile_identity(out, case, profile)
    print(f"nonlinear-background reflection: {status}; results {out}", flush=True)
    return status == "PASS"
