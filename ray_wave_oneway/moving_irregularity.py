"""Fixed-frequency, one-way Chapman Jones and power-Doppler observables.

The background AH paths and exterior reflection are static.  At every slow
time the translated two-dimensional Ne window is solved directly, retaining
the full coherent feedback and the actual source-power matrix.
"""

from __future__ import annotations

from dataclasses import asdict
import json
import os
import time

import numpy as np

from .doppler_static import OUT, _templates, build_static_7, case_profile, load_static5
from .nonlinear_background import _models, _project, _receiver_ports, _solve, _window
from .observables import power_doppler
from .periodic import solve_periodic_slab


N_TIME = 160
DT_S = .25
VELOCITY_U_M_S = 100.
VELOCITY_V_M_S = 60.
REPORTABLE_POWER = 1e-8


def _validate_static7(case, profile, source, cached):
    if (float(cached["frequency_hz"]) != case.frequency_hz
            or not np.array_equal(cached["upper_origin_ecef_km"], case.upper_origin)
            or not np.array_equal(cached["receiver_origin_ecef_km"], case.receiver_origin)
            or not np.array_equal(cached["carrier_kuv_rad_m"], case.carrier)
            or not np.array_equal(cached["profile_offsets_km"], source["profile_offsets_km"])
            or not np.allclose(cached["profile_Ne_m3"], source["profile_Ne_m3"], rtol=1e-12, atol=0)
            or len(cached["new_indices"]) != 24):
        raise ValueError("cached 7x7 asset has a different physical background or geometry")
    if (not np.all(np.isfinite(cached["reflection_block_error"]))
            or not np.all(np.isfinite(cached["diagnostics"]))
            or np.max(cached["reflection_block_error"]) > 2e-3
            or np.max(cached["diagnostics"][:, :2]) > 1e-8):
        raise ValueError("cached 7x7 asset does not satisfy reflection/AH gates")
    five = {key: source["grid5_"+key] for key in ("indices", "R", "R_full", "T_lower", "U", "V")}
    seven = {key: cached[key] for key in ("indices", "R", "R_full", "T_lower", "U", "V")}
    old = {tuple(q): i for i, q in enumerate(five["indices"])}
    for i, pair in enumerate(seven["indices"]):
        k = old.get(tuple(pair))
        if k is not None:
            for name in ("R", "R_full", "T_lower"):
                np.testing.assert_allclose(seven[name][2*i:2*i+2, 2*i:2*i+2],
                                           five[name][2*k:2*k+2, 2*k:2*k+2], atol=0, rtol=0)
    # Recheck the current 7x7 physical templates against the cached amplitudes.
    models = _models(case, case.frequency_hz, profile)
    window, _ = _window(case, models["O"], 7, case.entrance, case.thickness_m)
    if not np.array_equal(seven["indices"], window["indices"]):
        raise ValueError("cached 7x7 angular bins differ")
    for name in ("R", "R_full", "T_lower"):
        if seven[name].shape != (98, 98) or not np.all(np.isfinite(seven[name])):
            raise ValueError(f"cached 7x7 asset has invalid {name}")
    errors = np.array([np.linalg.norm(seven["R"][2*i:2*i+2, 2*i:2*i+2] -
                                      seven["R_full"][2*i:2*i+2, 2*i:2*i+2], 2)
                       for i in range(49)])
    np.testing.assert_allclose(errors, cached["reflection_block_error"], atol=1e-14, rtol=1e-12)
    # Layered-reflector heights are offsets above the upper window plane.
    if np.min(cached["match_height_km"]) <= 0:
        raise ValueError("cached 7x7 match plane intersects the local window")
    receiver = _receiver_ports(case, models["O"], window)
    templates = _templates(case, source)
    for side, name in (("source", "U"), ("receiver", "V")):
        np.testing.assert_allclose(_project(window, receiver, templates, side), seven[name], atol=2e-12, rtol=0)
    return five, seven


def _statics(case, profile):
    source, source_path = load_static5(case, profile)
    path = OUT / "static_7.npz"

    def read_seven():
        with np.load(path, allow_pickle=False) as asset:
            data = {key: asset[key].copy() for key in asset.files}
        five, seven = _validate_static7(case, profile, source, data)
        return data, five, seven

    try:
        cached, five, seven = read_seven()
        action = "reused_verified"
    except Exception as exc:
        print(f"S4g rebuilding 7x7 static cache: {type(exc).__name__}: {exc}", flush=True)
        if not build_static_7(case, profile, source):
            raise ValueError("7x7 static reflection/AH validation failed")
        cached, five, seven = read_seven()
        action = "rebuilt"
    return source, cached, five, seven, source_path, action


def _spectra(times, values):
    values = np.asarray(values, dtype=complex)
    if values.shape[0] != len(times):
        raise ValueError("slow-time axis must lead the complex response array")
    flat = values.reshape(len(times), -1)
    spectra = []
    frequency = None
    for i in range(flat.shape[1]):
        frequency, power = power_doppler(times, flat[:, i])
        spectra.append(power)
    return frequency, np.stack(spectra, axis=1).reshape(values.shape)


def _series(case, profile, static, size, times, velocity, *, perturb=True, cross_bins=False):
    model = _models(case, case.frequency_hz, profile)["O"]
    window, layer = _window(case, model, size, case.entrance, case.thickness_m)
    if not np.array_equal(window["indices"], static["indices"]):
        raise ValueError("static and moving-window angular indices differ")
    u = np.arange(size)*case.period_u_m/size
    v = np.arange(size)*case.period_v_m/size
    R, T, U, V = (static[name] for name in ("R", "T_lower", "U", "V"))
    n = size*size
    center = int(np.flatnonzero(np.all(window["indices"] == [0, 0], axis=1))[0])
    signed_pairs = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
    selected = [int(np.flatnonzero(np.all(window["indices"] == pair, axis=1))[0]) for pair in signed_pairs]
    incident = 2*n+2*center  # right-incident O port at central angular bin
    J, Psource, Ptransmitted, cross = [], [], [], []
    background, first_S, last_S0 = None, None, None
    for time in times:
        if perturb:
            density = layer.Ne_m3*(1.+case.irregularity_fraction*np.cos(
                2*np.pi*(u[:, None]-velocity[0]*time)/case.period_u_m)
                + .03*np.cos(2*np.pi*(v[None, :]-velocity[1]*time)/case.period_v_m))
        else:
            density = np.full((size, size), layer.Ne_m3)
        window_result = solve_periodic_slab(window, layer, density, background_ne_m3=layer.Ne_m3)
        if background is None:
            background = _solve(window_result.S0, R, U, V, T)
            first_S = window_result.S.copy()
        last_S0 = window_result.S0
        result = _solve(window_result.S, R, U, V, T)
        J.append(result["J"])
        Psource.append(result["P_source"])
        Ptransmitted.append(result["P_transmitted"])
        if cross_bins:
            cross.append(np.array([window_result.S[2*idx, incident] for idx in selected]))
    return {"J": np.asarray(J), "P_source": np.asarray(Psource), "P_transmitted": np.asarray(Ptransmitted),
            "J0": background["J"], "P_source0": background["P_source"],
            "P_transmitted0": background["P_transmitted"], "S_first": first_S,
            "S0_last": last_S0, "cross_bins": np.asarray(cross) if cross_bins else None,
            "cross_pairs": signed_pairs, "density_mid_m3": layer.Ne_m3}


def _products(times, result):
    J, J0 = result["J"], result["J0"]
    delta = J-J0[None, :, :]
    baseline = np.broadcast_to(J0, J.shape)
    frequency, total = _spectra(times, J)
    _, background = _spectra(times, baseline)
    _, scattered = _spectra(times, delta)
    interference = total-background-scattered
    source_mean = np.mean(np.real(np.diagonal(result["P_source"], axis1=1, axis2=2)), axis=0)
    if np.any(source_mean <= 0):
        raise ValueError("mean source power must be positive")
    mixture = np.array([1., 1j])/np.sqrt(2)
    mixed_J = np.einsum("tij,j->ti", J, mixture)
    mixed_J0 = J0 @ mixture
    mixed_delta = mixed_J-mixed_J0[None, :]
    _, mixed_total = _spectra(times, mixed_J)
    _, mixed_background = _spectra(times, np.broadcast_to(mixed_J0, mixed_J.shape))
    _, mixed_scattered = _spectra(times, mixed_delta)
    mixed_source = np.real(np.einsum("i,tij,j->t", mixture.conj(), result["P_source"], mixture))
    mixed_source_mean = float(np.mean(mixed_source))
    if mixed_source_mean <= 0:
        raise ValueError("mean coherent-source power must be positive")
    return {"frequency_hz": frequency, "J": J, "J0": J0, "delta_J": delta,
            "P_source": result["P_source"], "P_transmitted": result["P_transmitted"],
            "P_source0": result["P_source0"], "P_transmitted0": result["P_transmitted0"],
            "P_RX_channel": abs(J)**2,
            "P_RX_matrix": np.einsum("tki,tkj->tij", J.conj(), J),
            "source_mean_W": source_mean, "total_spectrum_W": total,
            "background_spectrum_W": background, "delta_spectrum_W": scattered,
            "interference_spectrum_W": interference,
            "total_spectrum_per_source": total/source_mean[None, None, :],
            "delta_spectrum_per_source": scattered/source_mean[None, None, :],
            "coherent_source_vector": mixture, "coherent_J": mixed_J, "coherent_J0": mixed_J0,
            "coherent_delta_J": mixed_delta, "coherent_P_source": mixed_source,
            "coherent_P_RX_total": np.sum(abs(mixed_J)**2, axis=1),
            "coherent_source_mean_W": np.array(mixed_source_mean),
            "coherent_total_spectrum_W": mixed_total, "coherent_background_spectrum_W": mixed_background,
            "coherent_delta_spectrum_W": mixed_scattered,
            "coherent_interference_spectrum_W": mixed_total-mixed_background-mixed_scattered,
            "coherent_total_spectrum_per_source": mixed_total/mixed_source_mean,
            "coherent_delta_spectrum_per_source": mixed_scattered/mixed_source_mean}


def _max_matrix_relative(first, second):
    return max(float(np.linalg.norm(a-b, 2)/max(np.linalg.norm(b, 2), 1e-30))
               for a, b in zip(first, second))


def _power_budget(result):
    return _max_matrix_relative(result["P_source"], result["P_transmitted"])


def _reportable_error(first, reference, frequency, threshold=REPORTABLE_POWER):
    mask = (np.maximum(first, reference) >= threshold) & (frequency[:, None, None] != 0.)
    difference = abs(first-reference)
    relative = difference/np.maximum(reference, 1e-30)
    return {"mask": mask, "relative": relative, "absolute": difference,
            "max_relative": float(np.max(relative[mask])) if np.any(mask) else 0.,
            "max_absolute": float(np.max(difference[mask])) if np.any(mask) else 0.,
            "count": int(np.count_nonzero(mask))}


def run_moving_irregularity():
    started = time.perf_counter()
    case, profile = case_profile()
    source, cached, five, seven, source_path, static_7_action = _statics(case, profile)
    times = np.arange(N_TIME)*DT_S
    velocity = np.array([VELOCITY_U_M_S, VELOCITY_V_M_S])
    print("  5x5 moving density: 160 direct window solves", flush=True)
    base5 = _series(case, profile, five, 5, times, velocity, cross_bins=True)
    np.testing.assert_allclose(base5["J"][0], source["grid5_actual_J"], atol=5e-11, rtol=0)
    np.testing.assert_allclose(base5["S_first"], source["grid5_S"], atol=3e-11, rtol=0)
    print("  7x7 moving density: 160 direct window solves", flush=True)
    base7 = _series(case, profile, seven, 7, times, velocity, cross_bins=True)
    print("  7x7 reversed velocity, zero velocity and zero perturbation", flush=True)
    reverse = _series(case, profile, seven, 7, times, -velocity, cross_bins=True)
    stationary = _series(case, profile, seven, 7, times, np.zeros(2))
    zero = _series(case, profile, seven, 7, times, velocity, perturb=False)
    fine_times = np.arange(2*N_TIME)*(DT_S/2)
    print("  7x7 half-step control: 320 direct window solves", flush=True)
    fine = _series(case, profile, seven, 7, fine_times, velocity)
    p5, p7, prev, pfine = (_products(t, r) for t, r in
                           ((times, base5), (times, base7), (times, reverse), (fine_times, fine)))
    freq = p7["frequency_hz"]
    j_error = _max_matrix_relative(p5["J"], p7["J"])
    source_error = _max_matrix_relative(p5["P_source"], p7["P_source"])
    rx_error = _max_matrix_relative(p5["P_RX_matrix"], p7["P_RX_matrix"])
    line_error = _reportable_error(p5["total_spectrum_per_source"], p7["total_spectrum_per_source"], freq)
    delta_line_error = _reportable_error(p5["delta_spectrum_per_source"], p7["delta_spectrum_per_source"], freq)
    coherent_line_error = _reportable_error(p5["coherent_total_spectrum_per_source"][:, :, None],
                                            p7["coherent_total_spectrum_per_source"][:, :, None], freq)
    reversal_index = (-np.arange(N_TIME)) % N_TIME
    reversal = _max_matrix_relative(reverse["J"], base7["J"][reversal_index])
    stationary_error = _max_matrix_relative(stationary["J"], np.broadcast_to(stationary["J"][0], stationary["J"].shape))
    zero_error = _max_matrix_relative(zero["J"], np.broadcast_to(base7["J0"], zero["J"].shape))
    step_error = _max_matrix_relative(fine["J"][::2], base7["J"])
    common = np.array([int(np.flatnonzero(np.isclose(pfine["frequency_hz"], f, rtol=0, atol=1e-12))[0])
                       for f in freq])
    half_lines = _reportable_error(p7["total_spectrum_per_source"],
                                   pfine["total_spectrum_per_source"][common], freq)
    nyquist = float(np.sum(pfine["total_spectrum_W"][np.abs(pfine["frequency_hz"]) >= 2.])
                    / max(np.sum(pfine["total_spectrum_W"]), 1e-30))
    parseval = max(float(np.max(np.abs(np.sum(p["total_spectrum_W"], axis=0)-np.mean(abs(p["J"])**2, axis=0))))
                   for p in (p5, p7, prev, pfine))
    coherent_parseval = max(float(np.max(np.abs(np.sum(p["coherent_total_spectrum_W"], axis=0)
                                                    -np.mean(abs(p["coherent_J"])**2, axis=0))))
                            for p in (p5, p7, prev, pfine))
    mix = p7["coherent_source_vector"]
    coherent_rx_matrix = np.real(np.einsum("i,tij,j->t", mix.conj(), p7["P_RX_matrix"], mix))
    coherent_rx_error = float(np.max(abs(coherent_rx_matrix-p7["coherent_P_RX_total"])))
    explicit_source = (abs(mix[0])**2*p7["P_source"][:, 0, 0].real
                       + abs(mix[1])**2*p7["P_source"][:, 1, 1].real
                       + 2*np.real(mix[0].conjugate()*p7["P_source"][:, 0, 1]*mix[1]))
    coherent_source_error = float(np.max(abs(explicit_source-p7["coherent_P_source"])))
    budget = max(_power_budget(r) for r in (base5, base7, reverse, stationary, zero, fine))

    # Signed single-window paths: central right-incident O to left-exit O at
    # q=(+/-1,0),(0,+/-1).  A moving Fourier component with wavevector
    # difference Delta-k produces exp(-i*Delta-k.v*t), hence positive fD.
    _, cross_power = _spectra(times, base7["cross_bins"])
    expected_cross = np.array([velocity[0]/case.period_u_m, -velocity[0]/case.period_u_m,
                               velocity[1]/case.period_v_m, -velocity[1]/case.period_v_m])
    cross_peak = freq[np.argmax(cross_power, axis=0)]
    cross_error = float(np.max(np.abs(cross_peak-expected_cross)))
    spectrum_reversal = 0.
    lookup = {round(float(f), 12): i for i, f in enumerate(freq)}
    for i, f in enumerate(freq):
        j = lookup.get(round(float(-f), 12))
        if j is not None:
            spectrum_reversal = max(spectrum_reversal,
                                    float(np.max(np.abs(prev["total_spectrum_W"][i]-p7["total_spectrum_W"][j]))))
    fundamental = []
    for f in (-.2, -.1, .1, .2):
        idx = int(np.flatnonzero(np.isclose(freq, f, rtol=0, atol=1e-12))[0])
        fundamental.append(p7["total_spectrum_per_source"][idx].tolist())

    metric_values = {"Jones_5_to_7_relative": (j_error, 2e-3),
                     "source_power_matrix_5_to_7_relative": (source_error, 2e-3),
                     "RX_power_matrix_5_to_7_relative": (rx_error, 2e-3),
                     "reportable_total_line_5_to_7_relative": (line_error["max_relative"], .1),
                     "reportable_delta_line_5_to_7_relative": (delta_line_error["max_relative"], .1),
                     "reportable_coherent_line_5_to_7_relative": (coherent_line_error["max_relative"], .1),
                     "reverse_velocity_J_error": (reversal, 1e-9), "stationary_J_error": (stationary_error, 1e-12),
                     "zero_perturbation_J_error": (zero_error, 1e-10), "half_step_J_error": (step_error, 1e-9),
                     "half_step_reportable_line_relative": (half_lines["max_relative"], .1),
                     "half_step_above_original_nyquist_power_fraction": (nyquist, 1e-6),
                     "power_budget_matrix_relative": (budget, 1e-8), "parseval_absolute_W": (parseval, 1e-10),
                     "coherent_parseval_absolute_W": (coherent_parseval, 1e-10),
                     "coherent_RX_matrix_absolute_W": (coherent_rx_error, 1e-10),
                     "coherent_source_cross_term_absolute_W": (coherent_source_error, 1e-10),
                     "cross_bin_signed_frequency_error_hz": (cross_error, 1e-10),
                     "reversal_spectrum_absolute_W": (spectrum_reversal, 1e-10)}
    metrics = {key: {"value": float(value), "limit": float(limit),
                     "pass": bool(np.isfinite(value) and value <= limit)}
               for key, (value, limit) in metric_values.items()}
    status = "PASS" if all(item["pass"] for item in metrics.values()) else "FAIL"
    data = {"times_s": times, "fine_times_s": fine_times, "velocity_m_s": velocity,
            "cross_pairs": base7["cross_pairs"], "cross_expected_hz": expected_cross,
            "cross_peak_hz": cross_peak, "cross_bin_coefficients": base7["cross_bins"],
            "cross_bin_reverse_coefficients": reverse["cross_bins"], "cross_bin_power": cross_power,
            "line_report_mask": line_error["mask"], "line_relative_difference": line_error["relative"],
            "line_absolute_difference": line_error["absolute"],
            "delta_line_report_mask": delta_line_error["mask"],
            "delta_line_relative_difference": delta_line_error["relative"],
            "delta_line_absolute_difference": delta_line_error["absolute"],
            "coherent_line_report_mask": coherent_line_error["mask"],
            "coherent_line_relative_difference": coherent_line_error["relative"],
            "coherent_line_absolute_difference": coherent_line_error["absolute"],
            "reverse_J": reverse["J"], "reverse_P_source": reverse["P_source"],
            "reverse_P_transmitted": reverse["P_transmitted"],
            "stationary_J": stationary["J"], "stationary_P_source": stationary["P_source"],
            "stationary_P_transmitted": stationary["P_transmitted"],
            "zero_perturbation_J": zero["J"], "zero_perturbation_P_source": zero["P_source"],
            "zero_perturbation_P_transmitted": zero["P_transmitted"],
            "fine_J": fine["J"], "fine_P_source": fine["P_source"],
            "fine_P_transmitted": fine["P_transmitted"],
            "frequency_hz": freq, "fine_frequency_hz": pfine["frequency_hz"]}
    for name, product in (("grid5_", p5), ("grid7_", p7)):
        for key, value in product.items():
            data[name+key] = value
    for name, static in (("grid5_", five), ("grid7_", seven)):
        for key in ("indices", "R", "R_full", "T_lower", "U", "V"):
            data[name+"static_"+key] = static[key]
    data["grid7_static_reflection_block_error"] = cached["reflection_block_error"]
    data["grid7_static_diagnostics"] = cached["diagnostics"]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "observables.npz", **data)
    summary = {"status": status, "scope": "fixed-frequency frozen-translation Chapman local source/RX",
               "frequency_hz": case.frequency_hz, "medium_time_s": case.medium_time_s,
               "velocity_u_m_s": velocity[0], "velocity_v_m_s": velocity[1],
               "samples": N_TIME, "time_step_s": DT_S, "record_duration_s": N_TIME*DT_S,
               "spectrum_resolution_hz": 1/(N_TIME*DT_S), "nyquist_interval_hz": [-2., 2.],
               "underlying_translation_period_s": 10., "window": "rectangular",
               "field_convention": "exp(+i*k.r-i*omega*t)",
               "doppler_sign": "exp(-i*2*pi*fD*t) has positive fD",
               "power_normalization": "each source column uses time-mean actual source power at fixed physical drive",
               "cross_bin_expected_hz": expected_cross.tolist(), "cross_bin_measured_hz": cross_peak.tolist(),
               "fundamental_frequencies_hz": [-.2, -.1, .1, .2],
               "fundamental_normalized_power_OX_by_frequency": fundamental,
               "reportable_total_line_count": line_error["count"],
               "reportable_delta_line_count": delta_line_error["count"],
               "reportable_coherent_line_count": coherent_line_error["count"],
               "reportable_total_max_absolute_difference": line_error["max_absolute"],
               "reportable_delta_max_absolute_difference": delta_line_error["max_absolute"],
               "delay_status": "NOT_COMPUTED: fixed carrier only"}
    manifest = {"command": "python -B -m ray_wave_oneway --case moving-irregularity",
                "runtime": {"OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                            "wall_seconds_before_manifest": time.perf_counter()-started},
                "parameters": asdict(case), "profile_metadata": profile.get_metadata(),
                "profile_authority": "frozen planar Chapman profile; linear case fields are not used for background",
                "density": "Ne_mid*(1+0.05*cos(2*pi*(u-vu*t)/500)+0.03*cos(2*pi*(v-vv*t)/600))",
                "static_source_5": source_path, "static_source_7": str(OUT / "static_7.npz"),
                "static_7_action": static_7_action,
                "static_7_reused_bins": 25, "static_7_new_bins": 24,
                "slow_time": {"N": N_TIME, "dt_s": DT_S, "fine_N": 2*N_TIME, "fine_dt_s": DT_S/2,
                              "velocity_u_m_s": velocity[0], "velocity_v_m_s": velocity[1]},
                "background_and_scattering": "J0 uses the same zero-perturbation physical ports; DeltaJ=J-J0",
                "normalization": "total and DeltaJ spectral power divided by time-mean source diagonal under fixed drive",
                "arrays": sorted(data)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    (OUT / "validation.json").write_text(json.dumps({"status": status, "metrics": metrics}, indent=2,
                                                     allow_nan=False), encoding="utf-8")
    print(f"moving irregularity: {status}; results {OUT}", flush=True)
    return status == "PASS"
