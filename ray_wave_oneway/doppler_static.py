"""S4g static Chapman O/X ray/reflector assets for 5x5 and 7x7 spectra."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .nonlinear_background import (_block, _models, _physical_templates, _profile,
                                   _project, _receiver_ports, _window, _window_matrices)
from .layered_reflection import layered_reflection_operator
from .periodic import solve_periodic_slab
from .reflection import ReflectionCase, _pack_rays
from .reflection_transport import transport_to_match
from .two_transverse import AH_MAX_STEP_KM, OVERLAP_SAMPLES


ROOT = Path(__file__).resolve().parents[1] / "output2" / "ray_wave_oneway" / "s4"
S4F = ROOT / "nonlinear_background"
OUT = ROOT / "slow_time_doppler"


def case_profile():
    case = ReflectionCase(magnetic_field_v_T=45e-6, branch="O")
    return case, _profile(case)


def _ordered_state(group):
    if tuple(port.label for port in group) != ("O", "X"):
        raise ValueError("unexpected modal port order")
    return np.column_stack([port.state for port in group]), np.stack([port.k_suv_rad_m for port in group])


def _check_same_port_group(first, second):
    a, ka = _ordered_state(first)
    b, kb = _ordered_state(second)
    if not np.allclose(a, b, rtol=0, atol=1e-10) or not np.allclose(ka, kb, rtol=0, atol=1e-12):
        raise ValueError("S4f and current angular-bin physical port gauges differ")


def _check_s4f(case, profile):
    validation = json.loads((S4F / "validation.json").read_text(encoding="utf-8"))
    manifest = json.loads((S4F / "manifest.json").read_text(encoding="utf-8"))
    if validation["status"] != "PASS" or manifest["numerics"]["window_slices"] != 1:
        raise ValueError("S4f static reference is not an accepted midpoint-window case")
    with np.load(S4F / "observables.npz", allow_pickle=False) as asset:
        source = {key: asset[key].copy() for key in asset.files}
    if (not np.array_equal(source["upper_origin_ecef_km"], case.upper_origin)
            or not np.array_equal(source["receiver_origin_ecef_km"], case.receiver_origin)
            or not np.array_equal(source["carrier_kuv_rad_m"], case.carrier)
            or source["frequencies_hz"][1] != case.frequency_hz):
        raise ValueError("S4f and S4g physical reference planes or carrier differ")
    expected = np.array([profile.ne_at_offset(float(offset), t=case.medium_time_s)
                         for offset in source["profile_offsets_km"]])
    if not np.allclose(expected, source["profile_Ne_m3"], rtol=1e-12, atol=0):
        raise ValueError("S4f and S4g physical density profiles differ")
    return source, manifest


def _validate_static_5(case, profile, source):
    """Check a physical 5x5 cache against the current problem and port gauges."""
    frequencies = np.atleast_1d(source["frequencies_hz"])
    if np.count_nonzero(frequencies == case.frequency_hz) != 1:
        raise ValueError("5x5 cache must contain the actual center frequency")
    for key, expected in (("upper_origin_ecef_km", case.upper_origin),
                          ("receiver_origin_ecef_km", case.receiver_origin),
                          ("carrier_kuv_rad_m", case.carrier)):
        if not np.array_equal(source[key], expected):
            raise ValueError(f"5x5 cache has a different {key}")
    offsets = np.asarray(source["profile_offsets_km"])
    expected = np.array([profile.ne_at_offset(float(x), t=case.medium_time_s) for x in offsets])
    if not np.allclose(expected, source["profile_Ne_m3"], rtol=1e-12, atol=0):
        raise ValueError("5x5 cache has a different density profile")

    models = _models(case, case.frequency_hz, profile)
    window, _ = _window(case, models["O"], 5, case.entrance, case.thickness_m)
    receiver = _receiver_ports(case, models["O"], window)
    if not np.array_equal(source["grid5_indices"], window["indices"]):
        raise ValueError("5x5 cache has different angular bins")
    templates = _templates(case, source)
    for side, key in (("source", "grid5_U"), ("receiver", "grid5_V")):
        np.testing.assert_allclose(_project(window, receiver, templates, side),
                                   source[key], atol=2e-12, rtol=0)
    mid = _window_matrices(case, models["O"], 5, 1)
    np.testing.assert_allclose(mid["S"], source["grid5_S"], atol=3e-11, rtol=0)
    n = len(window["indices"])
    for key in ("grid5_R", "grid5_R_full", "grid5_T_lower"):
        if source[key].shape != (2*n, 2*n) or not np.all(np.isfinite(source[key])):
            raise ValueError(f"5x5 cache has invalid {key}")
    error = max(np.linalg.norm(source["grid5_R"][2*i:2*i+2, 2*i:2*i+2] -
                               source["grid5_R_full"][2*i:2*i+2, 2*i:2*i+2], 2)
                for i in range(n))
    for key in ("grid5_max_dispersion_residual", "grid5_lower_max_dispersion_residual"):
        if not np.all(np.isfinite(source[key])) or np.max(source[key]) > 1e-8:
            raise ValueError(f"5x5 cache fails the AH gate: {key}")
    if not np.isfinite(error) or error > 2e-3:
        raise ValueError("5x5 cache fails the reflection-block gate")


def load_static5(case, profile):
    """Load a verified S4f reference, or rebuild a real single-frequency 5x5 asset."""
    try:
        source, _ = _check_s4f(case, profile)
        _validate_static_5(case, profile, source)
        return source, str(S4F / "observables.npz")
    except Exception as exc:
        print(f"S4g S4f cache unavailable/incompatible: {type(exc).__name__}: {exc}", flush=True)

    path = OUT / "static_5.npz"
    def read_fallback():
        with np.load(path, allow_pickle=False) as asset:
            data = {key: asset[key].copy() for key in asset.files}
        if str(data["status"]) != "PASS":
            raise ValueError("fallback 5x5 static calculation did not pass")
        _validate_static_5(case, profile, data)
        return data

    try:
        source = read_fallback()
        print(f"S4g using verified 5x5 fallback: {path}", flush=True)
        return source, str(path)
    except Exception as exc:
        print(f"S4g rebuilding 5x5 fallback: {type(exc).__name__}: {exc}", flush=True)

    from .doppler_static_fallback import build_static_5
    build_static_5(case, profile)
    return read_fallback(), str(path)


def _templates(case, source):
    values = {"source": [], "receiver": []}
    for side in values:
        for mode in ("O", "X"):
            prefix = f"template_{side}_{mode}_"
            values[side].append({"indices": source[prefix+"indices"],
                                 "electric": source[prefix+"electric"],
                                 "magnetic": source[prefix+"magnetic"],
                                 "periods": np.array([case.period_u_m, case.period_v_m]),
                                 "carrier": case.carrier, "basis": np.eye(3)})
    return values


def build_static_7(case=None, profile=None, source=None):
    """Build the 7x7 center-frequency assets, reusing verified S4f bins."""
    if case is None or profile is None:
        case, profile = case_profile()
    s4f = source if source is not None else load_static5(case, profile)[0]
    models = _models(case, case.frequency_hz, profile)
    window5, layer5 = _window(case, models["O"], 5, case.entrance, case.thickness_m)
    window7, _ = _window(case, models["O"], 7, case.entrance, case.thickness_m)
    rx5, rx7 = _receiver_ports(case, models["O"], window5), _receiver_ports(case, models["O"], window7)
    templates = _templates(case, s4f)
    for side, expected in (("source", "grid5_U"), ("receiver", "grid5_V")):
        np.testing.assert_allclose(_project(window5, rx5, templates, side), s4f[expected], atol=2e-12, rtol=0)
    # The saved S4f window checks both propagation-direction gauges, including
    # bins outside the deliberately compact physical source/RX support.
    mid = _window_matrices(case, models["O"], 5, 1)
    np.testing.assert_allclose(mid["S"], s4f["grid5_S"], atol=3e-11, rtol=0)
    lookup5 = {tuple(pair): i for i, pair in enumerate(window5["indices"])}
    n = len(window7["indices"])
    R = np.zeros((2*n, 2*n), complex)
    R_full = np.zeros_like(R)
    T_lower = np.zeros_like(R)
    blocks = {name: np.zeros((n, 2, 2), complex) for name in ("R_turn", "T_up", "T_down")}
    match = np.zeros(n)
    turns = np.zeros((n, 2))
    residuals = np.zeros((n, 4))
    new_indices, new_rays = [], {"up_rays": [], "down_rays": [], "lower_rays": [], "lower_up_rays": []}
    for i, (pair, slab, kt, receiver) in enumerate(zip(window7["indices"], window7["slabs"],
                                                       window7["tangent_k_rad_m"], rx7)):
        sl = slice(2*i, 2*i+2)
        previous = lookup5.get(tuple(pair))
        if previous is not None:
            old = slice(2*previous, 2*previous+2)
            for side in ("left_ports", "right_ports"):
                for direction in ("forward", "backward"):
                    _check_same_port_group(getattr(getattr(window5["slabs"][previous], side), direction),
                                           getattr(getattr(slab, side), direction))
            for direction in ("forward", "backward"):
                _check_same_port_group(getattr(rx5[previous], direction), getattr(receiver, direction))
            for target, key in ((R, "grid5_R"), (R_full, "grid5_R_full"), (T_lower, "grid5_T_lower")):
                target[sl, sl] = s4f[key][old, old]
            for name in blocks:
                blocks[name][i] = s4f["grid5_"+name][previous]
            match[i] = s4f["grid5_match_height_km"][previous]
            turns[i] = s4f["grid5_turn_heights_km"][previous]
            residuals[i] = [s4f["grid5_max_dispersion_residual"][previous],
                            s4f["grid5_lower_max_dispersion_residual"][previous],
                            s4f["grid5_max_endpoint_k_relative_error"][previous],
                            s4f["grid5_lower_max_endpoint_k_relative_error"][previous]]
        else:
            print(f"  S4g new angular bin ({pair[0]},{pair[1]}) {len(new_indices)+1}/24", flush=True)
            block = _block(case, profile, case.frequency_hz, slab, *kt, models)
            lower = transport_to_match(case, case.frequency_hz, *kt, case.lower_distance_km,
                                       receiver, slab.left_ports, models=models,
                                       start_ecef_km=case.receiver_origin,
                                       overlap_samples=OVERLAP_SAMPLES, max_step_km=AH_MAX_STEP_KM)
            R[sl, sl], R_full[sl, sl], T_lower[sl, sl] = block["R"], block["R_full"], lower["T_down"]
            for name in blocks:
                blocks[name][i] = block[name]
            match[i], turns[i] = block["turn"]["match_height_km"], block["turn"]["turn_heights_km"]
            residuals[i] = [block["transport"]["max_dispersion_residual"], lower["max_dispersion_residual"],
                            block["transport"]["max_endpoint_k_relative_error"], lower["max_endpoint_k_relative_error"]]
            new_indices.append(pair.copy())
            new_rays["up_rays"].extend(block["transport"]["upward_rays"])
            new_rays["down_rays"].extend(block["transport"]["downward_rays"])
            new_rays["lower_rays"].extend(lower["downward_rays"])
            new_rays["lower_up_rays"].extend(lower["upward_rays"])
    errors = np.array([np.linalg.norm(R[2*i:2*i+2, 2*i:2*i+2]
                                      - R_full[2*i:2*i+2, 2*i:2*i+2], 2) for i in range(n)])
    U, V = (_project(window7, rx7, templates, side) for side in ("source", "receiver"))
    data = {"frequency_hz": np.array(case.frequency_hz), "indices": window7["indices"], "R": R,
            "R_full": R_full, "T_lower": T_lower, "U": U, "V": V, "match_height_km": match,
            "turn_heights_km": turns, "diagnostics": residuals, "reflection_block_error": errors,
            "new_indices": np.asarray(new_indices), "profile_offsets_km": s4f["profile_offsets_km"],
            "profile_Ne_m3": s4f["profile_Ne_m3"], "upper_origin_ecef_km": case.upper_origin,
            "receiver_origin_ecef_km": case.receiver_origin, "carrier_kuv_rad_m": case.carrier,
            "initial_gap3_reflection_block_error": errors.copy(), "match_gap_km": turns[:, 0]-match,
            **blocks}
    for group in new_rays:
        packed = _pack_rays([new_rays], group)
        for key, value in packed.items():
            data["new_"+group+"_"+key] = value[0]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "static_7.npz", **data)
    if max(errors) > 2e-3:
        return refine_static_7_gaps()
    print(f"S4g static 7x7 ready; max reflection error {max(errors):.6g}; "
          f"max dispersion {np.max(residuals[:, :2]):.6g}", flush=True)
    return bool(np.max(residuals[:, :2]) <= 1e-8)


def refine_static_7_gaps():
    """Lower only failing added-bin match planes while retaining actual AH rays."""
    case, profile = case_profile()
    with np.load(OUT / "static_7.npz", allow_pickle=False) as existing:
        data = {key: existing[key].copy() for key in existing.files}
    errors = data["reflection_block_error"]
    if "initial_gap3_reflection_block_error" not in data:
        data["initial_gap3_reflection_block_error"] = errors.copy()
    if "match_gap_km" not in data:
        data["match_gap_km"] = data["turn_heights_km"][:, 0]-data["match_height_km"]
    models = _models(case, case.frequency_hz, profile)
    window, _ = _window(case, models["O"], 7, case.entrance, case.thickness_m)
    new_lookup = {tuple(pair): i for i, pair in enumerate(data["new_indices"])}
    names = ("path_km", "group_time_s", "action_rad", "trajectory_ecef_km", "wavevector_ecef_rad_km")
    restored = {}
    for group in ("up_rays", "down_rays"):
        prefix = "new_"+group+"_"
        restored[group] = []
        for k, length in enumerate(data[prefix+"length"]):
            restored[group].append({name: data[prefix+name][k, :int(length)].copy() for name in names})
    for i in np.flatnonzero(errors > 2e-3):
        pair = tuple(data["indices"][i])
        if pair not in new_lookup:
            raise ValueError("a reused S4f angular bin unexpectedly fails its accepted reference")
        ku, kv = window["tangent_k_rad_m"][i]
        args = (case.frequency_hz, ku, kv, None, None, case.magnetic_field_v_T, case.plasma_coefficient)
        turn = layered_reflection_operator(*args, ne_profile=profile, match_gap_km=4.,
                                           evanescent_buffer_km=.75, step_m=5.)
        if turn["match_height_km"] <= 0:
            raise ValueError("4 km match gap would move the match plane into the window")
        transport = transport_to_match(case, case.frequency_hz, ku, kv, turn["match_height_km"],
                                       window["slabs"][i].right_ports, turn["ports"], models=models,
                                       overlap_samples=OVERLAP_SAMPLES, max_step_km=AH_MAX_STEP_KM)
        R = transport["T_down"] @ turn["R"] @ transport["T_up"]
        sl = slice(2*i, 2*i+2)
        error = float(np.linalg.norm(R-data["R_full"][sl, sl], 2))
        print(f"  S4g q={pair} gap 3->4 km: {errors[i]:.6g} -> {error:.6g}", flush=True)
        data["R"][sl, sl], errors[i] = R, error
        data["R_turn"][i] = turn["R"]
        data["T_up"][i], data["T_down"][i] = transport["T_up"], transport["T_down"]
        data["match_height_km"][i], data["turn_heights_km"][i] = turn["match_height_km"], turn["turn_heights_km"]
        data["match_gap_km"][i] = 4.
        data["diagnostics"][i, 0] = transport["max_dispersion_residual"]
        data["diagnostics"][i, 2] = transport["max_endpoint_k_relative_error"]
        start = 2*new_lookup[pair]
        restored["up_rays"][start:start+2] = transport["upward_rays"]
        restored["down_rays"][start:start+2] = transport["downward_rays"]
    for group, rays in restored.items():
        for name, value in _pack_rays([{group: rays}], group).items():
            data["new_"+group+"_"+name] = value[0]
    np.savez_compressed(OUT / "static_7.npz", **data)
    print(f"S4g static 7x7 ready; max reflection error {np.max(errors):.6g}; "
          f"max dispersion {np.max(data['diagnostics'][:, :2]):.6g}", flush=True)
    return bool(np.max(errors) <= 2e-3 and np.max(data["diagnostics"][:, :2]) <= 1e-8)


if __name__ == "__main__":
    raise SystemExit(0 if build_static_7() else 1)
