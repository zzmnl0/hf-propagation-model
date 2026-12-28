"""Controlled one-way, frequency/slow-time AH reflection-scattering product.

Each unique time uses a fresh two-transverse Ne window and full bidirectional
Maxwell scattering solve.  The ten-second repetition is specific to this
frozen background and its prescribed constant, commensurate velocities.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import maximum_filter

from .doppler_static import case_profile
from .moving_irregularity import DT_S, VELOCITY_U_M_S, VELOCITY_V_M_S
from .nonlinear_background import _models, _solve, _window
from .periodic import solve_periodic_slab
from .wideband import COHERENT_SOURCE, _metric, _pulse
from .wideband_assets import ASSETS, DF_FINE_HZ, N_FINE, WORKERS, _read_valid, _signature
from .wideband_ah import SOLUTIONS as AH_SOLUTIONS
from .wideband_ah import _solution_signature, _solution_valid

OUT = Path(__file__).resolve().parents[1] / "output2" / "ray_wave_oneway" / "s4" / "joint_delay_doppler"
SOLUTIONS = OUT / "frequency_solutions"
UNIQUE_COUNT = 40
REPETITIONS = 4
PERIOD_S = UNIQUE_COUNT * DT_S
N_TIME = UNIQUE_COUNT * REPETITIONS
VELOCITY = np.array([VELOCITY_U_M_S, VELOCITY_V_M_S])
REPORTABLE_POWER = 1e-8
FORMAT = "s4j_actual_window_periodic_v1"


def _relative(first, reference):
    return float(np.linalg.norm(first - reference) / max(np.linalg.norm(reference), 1e-30))


def _load(path):
    with np.load(path, allow_pickle=False) as item:
        return {key: item[key].copy() for key in item.files}


def _context(index, size):
    case, profile = case_profile()
    ap = ASSETS / f"frequency_{index:03d}.npz"
    hp = AH_SOLUTIONS / f"solution_{index:03d}.npz"
    if not _read_valid(ap, index, _signature(case, profile)):
        raise ValueError(f"invalid S4h frequency asset {index}")
    if not _solution_valid(hp, index, _solution_signature(case, profile)):
        raise ValueError(f"invalid S4i solution {index}")
    if size == 3 and index % 2:
        raise ValueError("3x3 assets exist only on the even frequency grid")
    asset, ah = _load(ap), _load(hp)
    frequency = float(asset["frequency_hz"])
    expected = 10e6 + DF_FINE_HZ * (index - N_FINE // 2)
    if frequency != expected or frequency != float(ah["frequency_hz"]):
        raise ValueError("frequency assets are not aligned")
    model = _models(case, frequency, profile)["O"]
    window, layer = _window(case, model, size, case.entrance, case.thickness_m)
    prefix = f"grid{size}_"
    if (not np.array_equal(window["indices"], asset[prefix + "indices"])
            or not np.array_equal(window["tangent_k_rad_m"], asset[prefix + "kt_rad_m"])):
        raise ValueError("window angular spectrum differs from accepted assets")
    return case, window, layer, asset, ah


def _density(case, layer, size, t, velocity=VELOCITY, *, perturb=True):
    if not perturb:
        return np.full((size, size), layer.Ne_m3)
    u = np.arange(size) * case.period_u_m / size
    v = np.arange(size) * case.period_v_m / size
    return layer.Ne_m3 * (
        1.0 + case.irregularity_fraction * np.cos(2 * np.pi * (u[:, None] - velocity[0] * t) / case.period_u_m)
        + .03 * np.cos(2 * np.pi * (v[None, :] - velocity[1] * t) / case.period_v_m))


def _window_solve(case, window, layer, size, t, velocity=VELOCITY, *, perturb=True):
    density = _density(case, layer, size, t, velocity, perturb=perturb)
    return solve_periodic_slab(window, layer, density, background_ne_m3=layer.Ne_m3)


def _coupling(asset, ah, size):
    p = f"grid{size}_"
    return ah[p + "R"], asset[p + "U"], asset[p + "V"], ah[p + "T_lower"]


def _cache_signature(case, profile):
    return _solution_signature(case, profile) + f":{FORMAT}:{UNIQUE_COUNT}:{DT_S}:{VELOCITY.tolist()}"


def _valid(path, index, signature):
    try:
        with np.load(path, allow_pickle=False) as z:
            if str(z["signature"]) != signature or int(z["index"]) != index:
                return False
            for size in ((5, 3) if index % 2 == 0 else (5,)):
                for key in ("J", "P_source", "P_transmitted"):
                    a = z[f"grid{size}_{key}"]
                    if a.shape != (UNIQUE_COUNT, 2, 2) or not np.all(np.isfinite(a)):
                        return False
            return True
    except (OSError, ValueError, KeyError, EOFError):
        return False


def _solve_frequency(index):
    started = time.perf_counter()
    data = {"index": np.array(index), "frequency_hz": np.array(10e6 + DF_FINE_HZ * (index - N_FINE // 2))}
    for size in ((5, 3) if index % 2 == 0 else (5,)):
        case, window, layer, asset, ah = _context(index, size)
        p = f"grid{size}_"
        R, U, V, lower = _coupling(asset, ah, size)
        J, P, Pout, cross = [], [], [], []
        center = int(np.flatnonzero(np.all(window["indices"] == [0, 0], axis=1))[0])
        selected = [int(np.flatnonzero(np.all(window["indices"] == q, axis=1))[0])
                    for q in ([1, 0], [-1, 0], [0, 1], [0, -1])]
        incoming = 2 * size * size + 2 * center
        max_feedback = max_power = 0.0
        minimum_eigenvalue = float("inf")
        background = None
        baseline_error = []
        for j in range(UNIQUE_COUNT):
            wave = _window_solve(case, window, layer, size, j * DT_S)
            result = _solve(wave.S, R, U, V, lower)
            if j == 0:
                background = _solve(wave.S0, R, U, V, lower)
                baseline_error = [_relative(result["J"], ah[p + "J"]),
                                  _relative(background["J"], ah[p + "J0"]),
                                  _relative(result["P_source"], ah[p + "P_source"]),
                                  _relative(wave.S, asset[p + "S"]),
                                  _relative(wave.S0, asset[p + "S0"])]
            J.append(result["J"])
            P.append(result["P_source"])
            Pout.append(result["P_transmitted"])
            cross.append([wave.S[2 * i, incoming] for i in selected])
            max_feedback = max(max_feedback, result["feedback_residual"])
            max_power = max(max_power, result["power_matrix_residual"])
            hermitian = (result["P_source"] + result["P_source"].conj().T) / 2
            minimum_eigenvalue = min(minimum_eigenvalue, float(np.min(np.linalg.eigvalsh(hermitian))))
        data.update({p + "J": np.asarray(J), p + "J0": background["J"],
                     p + "P_source": np.asarray(P), p + "P_source0": background["P_source"],
                     p + "P_transmitted": np.asarray(Pout), p + "cross_bins": np.asarray(cross),
                     p + "baseline_error": np.asarray(baseline_error),
                     p + "max_feedback": np.array(max_feedback), p + "max_power": np.array(max_power),
                     p + "min_source_eigenvalue": np.array(minimum_eigenvalue)})
    case, profile = case_profile()
    data["signature"] = np.array(_cache_signature(case, profile))
    data["elapsed_s"] = np.array(time.perf_counter() - started)
    path = SOLUTIONS / f"joint_{index:03d}.npz"
    temp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(temp, **data)
    os.replace(temp, path)
    return index, float(data["elapsed_s"])


def _build(workers=WORKERS):
    SOLUTIONS.mkdir(parents=True, exist_ok=True)
    case, profile = case_profile()
    signature = _cache_signature(case, profile)
    pending = [i for i in range(N_FINE) if not _valid(SOLUTIONS / f"joint_{i:03d}.npz", i, signature)]
    print(f"S4j: {N_FINE - len(pending)} reused; {len(pending)} frequencies to solve with {workers} workers", flush=True)
    start = time.perf_counter()
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(_solve_frequency, i) for i in pending]
            for count, job in enumerate(as_completed(jobs), 1):
                job.result()
                if count % 16 == 0 or count == len(jobs):
                    print(f"S4j: solved {count}/{len(jobs)} frequencies in {time.perf_counter()-start:.1f} s", flush=True)
    return {"new_count": len(pending), "reused_count": N_FINE - len(pending),
            "workers": workers, "wall_seconds": time.perf_counter() - start}


def _stack(size, indices):
    keys = ("J", "J0", "P_source", "P_source0", "P_transmitted", "cross_bins", "baseline_error",
            "max_feedback", "max_power", "min_source_eigenvalue")
    data = {key: [] for key in keys}
    frequencies = []
    for index in indices:
        item = _load(SOLUTIONS / f"joint_{index:03d}.npz")
        frequencies.append(float(item["frequency_hz"]))
        for key in keys:
            data[key].append(item[f"grid{size}_" + key])
    data = {key: np.asarray(value) for key, value in data.items()}
    data["frequency_hz"] = np.asarray(frequencies)
    data["DeltaJ"] = data["J"] - data["J0"][:, None, :, :]
    return data


def _repeat(values):
    return np.concatenate([values] * REPETITIONS, axis=1)


def _window_weights(n, name):
    if name == "rectangular":
        return np.ones(n)
    if name == "hann":
        return .5 - .5 * np.cos(2 * np.pi * np.arange(n) / n)
    raise ValueError("unknown window")


def _joint_transform(values, frequency, wf, wt):
    delay, pulse = _pulse(values, frequency, wf)
    shape = (1, len(wt)) + (1,) * (pulse.ndim - 2)
    field = np.fft.fftshift(np.fft.ifft(pulse * wt.reshape(shape), axis=1), axes=1)
    doppler = np.fft.fftshift(np.fft.fftfreq(len(wt), d=DT_S))
    return delay, doppler, field


def _products(data, frequency_window, time_window):
    f = data["frequency_hz"]
    J, P = _repeat(data["J"]), _repeat(data["P_source"])
    J0 = np.broadcast_to(data["J0"][:, None, :, :], J.shape)
    c = COHERENT_SOURCE
    total = np.einsum("ftij,j->fti", J, c)
    background = np.einsum("ftij,j->fti", J0, c)
    delta = total - background
    wf, wt = _window_weights(len(f), frequency_window), _window_weights(N_TIME, time_window)
    source = np.einsum("i,ftij,j->ft", c.conj(), P, c)
    if np.max(np.abs(source.imag)) > 1e-10 or np.min(source.real) <= 0:
        raise ValueError("source input power must be real and positive")
    source_mean = float(np.mean(wf[:, None] ** 2 * wt[None, :] ** 2 * source.real))
    delay, doppler, field = _joint_transform(total, f, wf, wt)
    _, _, bg = _joint_transform(background, f, wf, wt)
    _, _, scattered = _joint_transform(delta, f, wf, wt)
    energy = np.sum(abs(field) ** 2, axis=-1)
    power, bg_power, delta_power = (x / source_mean for x in
        (energy, np.sum(abs(bg) ** 2, axis=-1), np.sum(abs(scattered) ** 2, axis=-1)))
    interference = 2 * np.real(np.sum(bg.conj() * scattered, axis=-1)) / source_mean
    expected = float(np.mean(wf[:, None] ** 2 * wt[None, :] ** 2 * np.sum(abs(total) ** 2, axis=-1)))
    parseval = abs(float(np.sum(energy)) - expected) / max(expected, 1e-30)
    decomp = float(np.max(abs(power - bg_power - delta_power - interference)) / max(np.max(power), 1e-30))
    return {"delay_s": delay, "doppler_hz": doppler, "field": field, "background_field": bg,
            "delta_field": scattered, "total_power": power, "background_power": bg_power,
            "delta_power": delta_power, "interference_power": interference,
            "source_power_mean_W": np.array(source_mean), "parseval": np.array(parseval),
            "decomposition": np.array(decomp)}


def _direct_transform_check(data):
    f = data["frequency_hz"][::32]
    values = np.einsum("ftij,j->fti", data["J"][::32, :16], COHERENT_SOURCE)
    wf, wt = np.ones(len(f)), np.ones(values.shape[1])
    delay, doppler, fast = _joint_transform(values, f, wf, wt)
    phase_f = np.exp(-2j * np.pi * np.outer(delay, f - 10e6))
    phase_t = np.exp(2j * np.pi * np.outer(doppler, np.arange(len(wt)) * DT_S))
    direct = np.einsum("af,ftc,bt->abc", phase_f, values, phase_t) / (len(f) * len(wt))
    return _relative(fast, direct)


def _synthetic_check():
    n, df = 16, 100.
    f = 10e6 + df * (np.arange(n) - n // 2)
    t = np.arange(n) * DT_S
    tau = 1 / (2 * df) + 3 / (n * df)
    errors = []
    for nu in (-2 / (n * DT_S), 2 / (n * DT_S)):
        signal = np.exp(2j * np.pi * (f[:, None] - 10e6) * tau - 2j * np.pi * nu * t[None, :])
        delay, doppler, field = _joint_transform(signal[:, :, None], f, np.ones(n), np.ones(n))
        i, j = np.unravel_index(np.argmax(abs(field[:, :, 0])), (n, n))
        errors.extend([abs(delay[i] - tau), abs(doppler[j] - nu), abs(abs(field[i, j, 0]) - 1.)])
    return max(errors)


def _anchors():
    result = {"period_S": [], "period_J": [], "reverse_S": [], "reverse_J": [],
              "stationary_S": [], "zero_delta_J": []}
    for index in (0, N_FINE // 2, N_FINE - 1):
        case, window, layer, asset, ah = _context(index, 5)
        R, U, V, lower = _coupling(asset, ah, 5)
        first = _window_solve(case, window, layer, 5, DT_S)
        period = _window_solve(case, window, layer, 5, PERIOD_S + DT_S)
        reversed_wave = _window_solve(case, window, layer, 5, DT_S, -VELOCITY)
        before_period = _window_solve(case, window, layer, 5, PERIOD_S - DT_S)
        stationary = _window_solve(case, window, layer, 5, 2.0, np.zeros(2))
        zero = _window_solve(case, window, layer, 5, 2.0, perturb=False)
        cached = _load(SOLUTIONS / f"joint_{index:03d}.npz")
        j_period = _solve(period.S, R, U, V, lower)["J"]
        j_reverse = _solve(reversed_wave.S, R, U, V, lower)["J"]
        j_zero = _solve(zero.S, R, U, V, lower)["J"]
        result["period_S"].append(_relative(period.S, first.S))
        result["period_J"].append(_relative(j_period, cached["grid5_J"][1]))
        result["reverse_S"].append(_relative(reversed_wave.S, before_period.S))
        result["reverse_J"].append(_relative(j_reverse, cached["grid5_J"][-1]))
        result["stationary_S"].append(_relative(stationary.S, asset["grid5_S"]))
        result["zero_delta_J"].append(_relative(j_zero, cached["grid5_J0"]))
    return {key: max(value) for key, value in result.items()}


def _frequency_fold(coarse, fine):
    n = len(coarse["delay_s"])
    if not np.allclose(coarse["delay_s"], fine["delay_s"][:n], rtol=0, atol=1e-14):
        raise ValueError("coarse and fine delay coordinates do not align")
    return _relative(coarse["field"], fine["field"][:n] + fine["field"][n:])


def _time_subsample(data):
    times = np.arange(UNIQUE_COUNT) * DT_S
    freq = np.fft.fftfreq(UNIQUE_COUNT // 2, d=2 * DT_S)
    interp = np.exp(2j * np.pi * np.outer(times, freq))
    errors = {}
    estimated_J = None
    for key in ("J", "P_source"):
        full = data[key]
        coeff = np.fft.fft(full[:, ::2], axis=1) / (UNIQUE_COUNT // 2)
        estimated = np.einsum("tj,fjkl->ftkl", interp, coeff)
        errors[key] = _relative(estimated[:, 1::2], full[:, 1::2])
        if key == "J":
            estimated_J = estimated
    power = np.real(np.diagonal(data["P_source"], axis1=-2, axis2=-1))
    if np.min(power) <= 0:
        raise ValueError("nonpositive source power in time subsample")
    actual = data["J"] / np.sqrt(power)[..., None, :]
    estimate = estimated_J / np.sqrt(power)[..., None, :]
    difference = np.linalg.norm((estimate - actual)[:, 1::2], ord=2, axis=(-2, -1))
    scale = np.maximum(np.linalg.norm(actual[:, 1::2], ord=2, axis=(-2, -1)), 1e-30)
    errors["source_normalized_J_max_relative"] = float(np.max(difference / scale))
    dynamic = data["J"] - np.mean(data["J"], axis=1, keepdims=True)
    spectra = np.fft.fft(dynamic, axis=1) / UNIQUE_COUNT
    fine_freq = np.fft.fftfreq(UNIQUE_COUNT, d=DT_S)
    errors["high_harmonic_fraction"] = float(np.sum(abs(spectra[:, abs(fine_freq) >= 1.]) ** 2)
                                                    / max(np.sum(abs(spectra) ** 2), 1e-30))
    return errors


def _drift_channels(data):
    spectra = np.fft.fftshift(np.fft.ifft(_repeat(data["cross_bins"]), axis=1), axes=1)
    doppler = np.fft.fftshift(np.fft.fftfreq(N_TIME, d=DT_S))
    expected = np.array([.2, -.2, .1, -.1])
    peaks = doppler[np.argmax(abs(spectra), axis=1)]
    return {"expected_hz": expected.tolist(), "maximum_peak_error_hz": float(np.max(abs(peaks - expected))),
            "center_frequency_peaks_hz": peaks[len(peaks)//2].tolist(),
            "minimum_peak_amplitude": float(np.min(np.max(abs(spectra), axis=1)))}


def _angular_comparison(three, five, p3, p5):
    def normalized_J(data):
        source = np.real(np.diagonal(data["P_source"], axis1=-2, axis2=-1))
        if np.min(source) <= 0:
            raise ValueError("nonpositive source diagonal")
        return data["J"] / np.sqrt(source)[..., None, :]
    j3, j5 = normalized_J(three), normalized_J(five)
    num = np.linalg.norm(j3 - j5, ord=2, axis=(-2, -1))
    den = np.maximum(np.linalg.norm(j5, ord=2, axis=(-2, -1)), 1e-30)
    a, b = p3["total_power"], p5["total_power"]
    peaks = ((a == maximum_filter(a, size=3, mode="wrap")) |
             (b == maximum_filter(b, size=3, mode="wrap"))) & (np.maximum(a, b) >= REPORTABLE_POWER)
    relative = np.zeros_like(a)
    relative[peaks] = abs(a[peaks] - b[peaks]) / np.maximum(b[peaks], 1e-30)
    k = np.unravel_index(np.argmax(relative), relative.shape)
    nonzero = peaks & (np.abs(p5["doppler_hz"])[None, :] > 1e-14)
    return {"jones_max_relative": float(np.max(num / den)), "peak_threshold": REPORTABLE_POWER,
            "peak_count": int(np.count_nonzero(peaks)), "peak_max_relative": float(relative[k]),
            "worst_peak_delay_s": float(p5["delay_s"][k[0]]),
            "worst_peak_doppler_hz": float(p5["doppler_hz"][k[1]]),
            "worst_peak_grid3": float(a[k]), "worst_peak_grid5": float(b[k]),
            "nonzero_doppler_peak_count": int(np.count_nonzero(nonzero)),
            "nonzero_doppler_peak_max_relative": float(np.max(relative[nonzero])) if np.any(nonzero) else 0.}


def _reverse_check(data, positive):
    reverse = dict(data)
    index = (-np.arange(UNIQUE_COUNT)) % UNIQUE_COUNT
    reverse["J"] = data["J"][:, index]
    reverse["P_source"] = data["P_source"][:, index]
    value = _products(reverse, "rectangular", "rectangular")["total_power"]
    mapping = (-np.arange(N_TIME)) % N_TIME
    return _relative(value, positive["total_power"][:, mapping])


GRID7_GAP4 = frozenset({(-3, -3), (-3, -2), (-3, 2), (-3, 3)})
GRID7_LEGACY_FORMAT = "s4j_grid7_v3_adaptive_fullwave_checked"
GRID7_FORMAT = "s4j_grid7_v4_legal_match_fullwave_checked"
GRID7_MATCH_MARGIN_KM = .001


def _grid7_new_block(case, profile, model, frequency, slab, kt, gap_km):
    """Construct one extra AH block and its independent full-layer reference."""
    from .layered_reflection import layered_reflection_operator
    from .stratified_upper import stratified_upper_transport
    from .two_transverse import _port_overlap
    from .wideband_ah import UPPER_GAUSS_ORDER, UPPER_SAMPLES
    from .wideband_ah_assets import BUFFER_KM, TURN_STEP_M
    args = (frequency, *kt, None, None, case.magnetic_field_v_T, case.plasma_coefficient)
    kwargs = {"match_gap_km": gap_km, "evanescent_buffer_km": BUFFER_KM,
              "step_m": TURN_STEP_M, "ne_profile": profile}
    turn = layered_reflection_operator(*args, **kwargs)
    full = layered_reflection_operator(*args, start_height_km=0., **kwargs)
    upper = stratified_upper_transport(case, frequency, *kt, turn["match_height_km"],
        slab.right_ports, turn["ports"], model=model, overlap_samples=UPPER_SAMPLES,
        quadrature_order=UPPER_GAUSS_ORDER)
    hybrid = upper["T_down"] @ turn["R"] @ upper["T_up"]
    to_full = _port_overlap(full["ports"].forward, slab.right_ports.forward, 1)
    from_full = _port_overlap(slab.right_ports.backward, full["ports"].backward, -1)
    reference = from_full @ full["R"] @ to_full
    error = float(np.linalg.norm(hybrid - reference, 2))
    actual_gap = float(np.min(turn["turn_heights_km"]) - turn["match_height_km"])
    return {"R": hybrid, "R_full": reference, "error": error, "gap_km": actual_gap,
            "turn_heights_offset_km": np.asarray(turn["turn_heights_km"], dtype=float),
            "match_height_offset_km": float(turn["match_height_km"]),
            "turn_unitarity": float(turn["unitarity_residual"]),
            "upper_unitarity": float(upper["meta"]["unitarity_residual"])}


def _grid7_checked_block(case, profile, model, frequency, slab, kt, q):
    """Clip a target match to 1 m outside the window and retry failing 3 km."""
    from .grid7_geometry import turning_heights_offset_km
    turns = turning_heights_offset_km(case, profile, frequency, *kt)
    maximum_legal_gap = float(turns[0] - GRID7_MATCH_MARGIN_KM)
    if maximum_legal_gap <= 0:
        raise ValueError(f"no legal match outside window at frequency {frequency}, q {tuple(q)}")
    initial_target = 4. if tuple(q) in GRID7_GAP4 else 3.
    initial_gap = min(initial_target, maximum_legal_gap)
    first = _grid7_new_block(case, profile, model, frequency, slab, kt, initial_gap)
    np.testing.assert_allclose(first["turn_heights_offset_km"], turns, rtol=0, atol=1e-9)
    selected = first
    final_target = initial_target
    if first["error"] > 2e-3 and initial_target == 3.:
        final_target = 4.
        retry_gap = min(final_target, maximum_legal_gap)
        if retry_gap > initial_gap + 1e-12:
            selected = _grid7_new_block(case, profile, model, frequency, slab, kt, retry_gap)
            np.testing.assert_allclose(selected["turn_heights_offset_km"], turns, rtol=0, atol=1e-9)
    selected["initial_target_gap_km"] = initial_target
    selected["initial_gap_km"] = initial_gap
    selected["target_gap_km"] = final_target
    selected["initial_error"] = first["error"]
    return selected


def probe_grid7_reflection(index, *, output_dir=None):
    """Independently check all 24 new q at one selected physical frequency."""
    if output_dir is None:
        output_dir = OUT / "diagnostics" / "grid7_v3"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    case, window5, _, asset, _ = _context(index, 5)
    _, profile = case_profile()
    frequency = float(asset["frequency_hz"])
    model = _models(case, frequency, profile)["O"]
    window, _ = _window(case, model, 7, case.entrance, case.thickness_m)
    shared = {tuple(q) for q in window5["indices"]}
    rows, hybrid, reference = [], [], []
    for q, slab, kt in zip(window["indices"], window["slabs"], window["tangent_k_rad_m"]):
        q = tuple(int(x) for x in q)
        if q in shared:
            continue
        block = _grid7_checked_block(case, profile, model, frequency, slab, kt, q)
        rows.append({"q": list(q), "initial_target_gap_km": block["initial_target_gap_km"],
                     "initial_gap_km": block["initial_gap_km"], "target_gap_km": block["target_gap_km"],
                     "initial_reflection_block_error": block["initial_error"], "actual_gap_km": block["gap_km"],
                     "reflection_block_error": block["error"],
                     "turn_unitarity": block["turn_unitarity"], "upper_unitarity": block["upper_unitarity"]})
        hybrid.append(block["R"]); reference.append(block["R_full"])
    maximum = max(row["reflection_block_error"] for row in rows)
    summary = {"format": GRID7_FORMAT, "frequency_hz": frequency, "new_q_count": len(rows),
               "status": "PASS" if len(rows) == 24 and maximum <= 2e-3 else "FAIL",
               "limit": 2e-3, "max_reflection_block_error": maximum, "rows": rows,
               "wall_seconds": time.perf_counter() - started}
    np.savez_compressed(output_dir / f"reflection_{index:03d}.npz",
                        q=np.asarray([row["q"] for row in rows]),
                        gap_km=np.asarray([row["actual_gap_km"] for row in rows]),
                        R_hybrid=np.asarray(hybrid), R_full=np.asarray(reference))
    (output_dir / f"reflection_{index:03d}.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"7x7 q-check {frequency/1e6:g} MHz: {summary['status']} max {maximum:.8g} in {summary['wall_seconds']:.1f} s", flush=True)
    return summary


def probe_grid7_same_backend(index=64, *, output_dir=None, quiet=False):
    """Build a single-frequency 7x7 S4i-equivalent background and 40 real windows.

    The 25 shared angular bins retain the accepted S4i blocks after explicit
    physical-port and template checks; the other 24 are computed by the same
    AH upper transport, Maxwell turning block, and WKB lower transport.
    """
    from .doppler_static import _check_same_port_group
    from .grid7_geometry import window_upper_height_km
    from .nonlinear_background import _physical_templates, _project, _receiver_ports
    from .stratified_transport import stratified_lower_transport
    from .wideband_ah import UPPER_GAUSS_ORDER, UPPER_SAMPLES
    from .wideband_ah_assets import MATCH_GAP_KM, TURN_ASSETS, TURN_STEP_M

    started = time.perf_counter()
    case, window5, _, asset, ah = _context(index, 5)
    _, profile = case_profile()
    frequency = float(asset["frequency_hz"])
    model = _models(case, frequency, profile)["O"]
    window, layer = _window(case, model, 7, case.entrance, case.thickness_m)
    receiver = _receiver_ports(case, model, window)
    receiver5 = _receiver_ports(case, model, window5)
    central_model = _models(case, case.frequency_hz, profile)["O"]
    template_window, _ = _window(case, central_model, 3, case.entrance, case.thickness_m)
    templates = _physical_templates(template_window, _receiver_ports(case, central_model, template_window))
    U = _project(window, receiver, templates, "source")
    V = _project(window, receiver, templates, "receiver")
    lookup = {tuple(q): i for i, q in enumerate(window5["indices"])}
    R = np.zeros((98, 98), complex)
    R_full = np.zeros_like(R)
    lower = np.zeros_like(R)
    max_turn = max_upper = max_lower = 0.
    gap_by_q = np.zeros(49)
    fullwave_error_by_q = np.zeros(49)
    initial_gap_by_q = np.zeros(49)
    initial_error_by_q = np.zeros(49)
    initial_target_by_q = np.zeros(49)
    target_by_q = np.zeros(49)
    turns_abs = np.zeros((49, 2))
    matches_abs = np.zeros(49)
    window_height = window_upper_height_km(case)
    shared_turn = _load(TURN_ASSETS / f"turn_{index:03d}.npz")
    if not np.array_equal(shared_turn["indices"], asset["grid5_indices"]):
        raise ValueError("shared S4i turning geometry differs from the 5x5 spectrum")
    extra_count = 0
    for i, (q, slab, kt, rx) in enumerate(zip(window["indices"], window["slabs"],
                                               window["tangent_k_rad_m"], receiver)):
        sl = slice(2*i, 2*i+2)
        old = lookup.get(tuple(q))
        if old is not None:
            oldsl = slice(2*old, 2*old+2)
            oldslab = window5["slabs"][old]
            for side in ("left_ports", "right_ports"):
                for direction in ("forward", "backward"):
                    _check_same_port_group(getattr(getattr(slab, side), direction),
                                           getattr(getattr(oldslab, side), direction))
            for direction in ("forward", "backward"):
                _check_same_port_group(getattr(rx, direction), getattr(receiver5[old], direction))
            np.testing.assert_allclose(U[sl], asset["grid5_U"][oldsl], rtol=0, atol=2e-12)
            np.testing.assert_allclose(V[sl], asset["grid5_V"][oldsl], rtol=0, atol=2e-12)
            R[sl, sl] = ah["grid5_R"][oldsl, oldsl]
            R_full[sl, sl] = asset["grid5_R"][oldsl, oldsl]
            lower[sl, sl] = ah["grid5_T_lower"][oldsl, oldsl]
            gap_by_q[i] = MATCH_GAP_KM
            fullwave_error_by_q[i] = ah["grid5_R_vs_fullwave_block_error"][old]
            initial_gap_by_q[i] = MATCH_GAP_KM
            initial_error_by_q[i] = fullwave_error_by_q[i]
            initial_target_by_q[i] = target_by_q[i] = MATCH_GAP_KM
            turns_abs[i] = window_height + shared_turn["turn_heights_km"][old]
            matches_abs[i] = window_height + shared_turn["match_height_km"][old]
        else:
            block = _grid7_checked_block(case, profile, model, frequency, slab, kt, q)
            down = stratified_lower_transport(case, frequency, *kt, rx, slab.left_ports, model=model)
            R[sl, sl] = block["R"]
            R_full[sl, sl] = block["R_full"]
            lower[sl, sl] = down["T_lower"]
            gap_by_q[i] = block["gap_km"]
            fullwave_error_by_q[i] = block["error"]
            initial_gap_by_q[i] = block["initial_gap_km"]
            initial_error_by_q[i] = block["initial_error"]
            initial_target_by_q[i] = block["initial_target_gap_km"]
            target_by_q[i] = block["target_gap_km"]
            turns_abs[i] = window_height + block["turn_heights_offset_km"]
            matches_abs[i] = window_height + block["match_height_offset_km"]
            if block["error"] > 2e-3:
                raise ValueError(f"7x7 fullwave reflection error at frequency {frequency}, q {tuple(q)}: {block['error']}")
            max_turn = max(max_turn, block["turn_unitarity"])
            max_upper = max(max_upper, block["upper_unitarity"])
            max_lower = max(max_lower, float(down["meta"]["unitarity_residual"]))
            extra_count += 1
    if extra_count != 24 or max(max_turn, max_upper, max_lower) > 1e-8:
        raise ValueError("7x7 extra-bin backgrounds failed power normalization")
    background_seconds = time.perf_counter() - started
    J, P, Pout = [], [], []
    max_power = max_feedback = 0.
    for j in range(UNIQUE_COUNT):
        wave = _window_solve(case, window, layer, 7, j * DT_S)
        value = _solve(wave.S, R, U, V, lower)
        J.append(value["J"]); P.append(value["P_source"]); Pout.append(value["P_transmitted"])
        max_power = max(max_power, value["power_matrix_residual"])
        max_feedback = max(max_feedback, value["feedback_residual"])
        if j == 0:
            J0 = _solve(wave.S0, R, U, V, lower)["J"]
    J, P, Pout = np.asarray(J), np.asarray(P), np.asarray(Pout)
    previous = _load(SOLUTIONS / f"joint_{index:03d}.npz")
    J5, P5 = previous["grid5_J"], previous["grid5_P_source"]
    def normalized(j, p):
        return j / np.sqrt(np.real(np.diagonal(p, axis1=-2, axis2=-1)))[:, None, :]
    j7, j5 = normalized(J, P), normalized(J5, P5)
    rel_jones = float(np.max(np.linalg.norm(j5-j7, ord=2, axis=(-2, -1)) /
                             np.maximum(np.linalg.norm(j7, ord=2, axis=(-2, -1)), 1e-30)))
    axis = np.fft.fftshift(np.fft.fftfreq(N_TIME, DT_S))
    powers = []
    for j, p in ((J5, P5), (J, P)):
        field = np.tile(j @ COHERENT_SOURCE, (REPETITIONS, 1))
        spectrum = np.fft.fftshift(np.fft.ifft(field, axis=0), axes=0)
        source = float(np.mean(np.einsum("i,tij,j->t", COHERENT_SOURCE.conj(), p, COHERENT_SOURCE).real))
        powers.append(np.sum(abs(spectrum)**2, axis=1) / source)
    lines = []
    for hz in (-.2, -.1, .1, .2):
        k = int(np.argmin(abs(axis-hz)))
        p5, p7 = float(powers[0][k]), float(powers[1][k])
        lines.append({"doppler_hz": float(axis[k]), "grid5": p5, "grid7": p7,
                      "relative_5_to_7": abs(p5-p7)/max(p7, 1e-30)})
    result = {"format": GRID7_FORMAT, "frequency_hz": frequency, "indices": window["indices"].tolist(),
              "same_backend": "planar_ah_hamiltonian_local_maxwell / planar_wkb",
              "shared_bins": 25, "new_bins": extra_count, "upper_overlap_samples": UPPER_SAMPLES,
              "upper_gauss_order": UPPER_GAUSS_ORDER, "turn_step_m": TURN_STEP_M,
              "turn_match_gaps_km": [3., 4.], "max_reflection_block_error": float(np.max(fullwave_error_by_q)),
              "gap_by_q_km": gap_by_q.tolist(), "reflection_error_by_q": fullwave_error_by_q.tolist(),
              "initial_gap_by_q_km": initial_gap_by_q.tolist(), "initial_reflection_error_by_q": initial_error_by_q.tolist(),
              "initial_target_gap_by_q_km": initial_target_by_q.tolist(), "target_gap_by_q_km": target_by_q.tolist(),
              "window_upper_height_km": window_height, "turn_heights_km": turns_abs.tolist(),
              "match_height_km": matches_abs.tolist(),
              "max_turn_unitarity": max_turn,
              "max_upper_unitarity": max_upper, "max_lower_unitarity": max_lower,
              "max_power_residual": max_power, "max_feedback_residual": max_feedback,
              "source_normalized_jones_max_relative": rel_jones, "doppler_lines": lines,
              "background_wall_seconds": background_seconds,
              "total_wall_seconds": time.perf_counter() - started}
    output_dir = Path(output_dir) if output_dir is not None else OUT / "diagnostics" / "grid7_v3"
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / f"probe_grid7_{index:03d}.npz", indices=window["indices"],
        tangent_k_rad_m=window["tangent_k_rad_m"], R=R, R_full=R_full, T_lower=lower, U=U, V=V,
        gap_by_q_km=gap_by_q, reflection_error_by_q=fullwave_error_by_q,
        initial_gap_by_q_km=initial_gap_by_q, initial_reflection_error_by_q=initial_error_by_q,
        initial_target_gap_by_q_km=initial_target_by_q, target_gap_by_q_km=target_by_q,
        window_upper_height_km=np.array(window_height), turn_heights_km=turns_abs, match_height_km=matches_abs,
        J=J, J0=J0, P_source=P, P_transmitted=Pout, doppler_hz=axis,
        grid5_power=powers[0], grid7_power=powers[1])
    (output_dir / f"probe_grid7_{index:03d}.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    if not quiet:
        print(f"7x7 probe {frequency/1e6:g} MHz: J error {rel_jones:.6g}, elapsed {result['total_wall_seconds']:.2f} s", flush=True)
    return result


GRID7_OUT = OUT / "grid7_reference"
GRID7_ASSETS = GRID7_OUT / "frequency_solutions"
GRID7_REQUIRED_LIMITS = {
    "new_background_unitarity": 1e-8,
    "all_7grid_reflection_blocks_vs_fullwave": 2e-3,
    "feedback_residual": 1e-8,
    "source_output_power_residual": 1e-8,
    "two_dimensional_parseval": 1e-10,
    "coherent_decomposition": 1e-10,
    "time_20_vs_40_source_normalized_J": 1e-4,
    "angular_5_to_7_source_normalized_jones": 2e-3,
    "angular_5_to_7_reportable_peaks": .05,
}


def _reference_state(directory, five=None):
    """Return reference readiness; distrust missing, stale or failed assets."""
    directory = Path(directory)
    files = [directory / name for name in ("manifest.json", "validation.json", "observables.npz")]
    if not all(path.is_file() for path in files):
        return "PENDING_REFERENCE", {}
    try:
        manifest = json.loads(files[0].read_text(encoding="utf-8"))
        validation = json.loads(files[1].read_text(encoding="utf-8"))
        if (manifest.get("format") != GRID7_FORMAT or
                manifest.get("frequency_count") != N_FINE // 2 or
                manifest.get("unique_time_count") != UNIQUE_COUNT or
                manifest.get("time_count") != N_TIME or
                validation.get("status") != "PASS"):
            return "FAIL", {}
        metrics = {}
        for name, limit in GRID7_REQUIRED_LIMITS.items():
            saved = validation["metrics"][name]
            metric = _metric(saved["value"], limit)
            if saved["limit"] != limit or saved["pass"] is not True or not metric["pass"]:
                return "FAIL", {}
            metrics[name] = metric
        with np.load(files[2], allow_pickle=False) as data:
            frequency = data["frequency_hz"]
            unique_time = data["unique_slow_time_s"]
            slow_time = data["slow_time_s"]
            jones = data["grid7_J"]
            if (frequency.shape != (N_FINE // 2,) or
                    not np.all(np.isfinite(frequency)) or
                    not np.allclose(np.diff(frequency), 2 * DF_FINE_HZ, rtol=0., atol=1e-9) or
                    not np.array_equal(unique_time, np.arange(UNIQUE_COUNT) * DT_S) or
                    not np.array_equal(slow_time, np.arange(N_TIME) * DT_S) or
                    jones.shape != (N_FINE // 2, UNIQUE_COUNT, 2, 2) or
                    not np.all(np.isfinite(jones))):
                return "FAIL", {}
            if five is not None:
                if not np.array_equal(frequency, five["frequency_hz"]):
                    return "FAIL", {}
                for key in ("J", "J0", "DeltaJ", "P_source", "P_transmitted"):
                    ref = data["grid5_" + key]
                    current = five[key]
                    if (ref.shape != current.shape or not np.all(np.isfinite(ref)) or
                            _relative(ref, current) > 1e-13):
                        return "FAIL", {}
        return "PASS", metrics
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return "FAIL", {}


def _stage_status(base_metrics, reference_state):
    if not all(metric["pass"] for metric in base_metrics.values()) or reference_state == "FAIL":
        return "FAIL"
    return "PASS" if reference_state == "PASS" else "PENDING_REFERENCE"


def _valid_grid7(directory, index, *, allow_legacy=False):
    """Check the saved physical settings, array contract, and common 5-grid ports."""
    try:
        directory = Path(directory)
        meta = json.loads((directory / f"probe_grid7_{index:03d}.json").read_text(encoding="utf-8"))
        version = meta["format"]
        if (version != GRID7_FORMAT and not (allow_legacy and version == GRID7_LEGACY_FORMAT)):
            return False
        if (float(meta["frequency_hz"]) != 10e6 + DF_FINE_HZ * (index - N_FINE // 2)
                or meta["same_backend"] != "planar_ah_hamiltonian_local_maxwell / planar_wkb"
                or meta["shared_bins"] != 25 or meta["new_bins"] != 24
                or meta["upper_overlap_samples"] != 201 or meta["upper_gauss_order"] != 4
                or meta["turn_step_m"] != 10. or meta["turn_match_gaps_km"] != [3., 4.]
                or meta["max_reflection_block_error"] > 2e-3
                or max(meta["max_power_residual"], meta["max_feedback_residual"],
                       meta["max_turn_unitarity"], meta["max_upper_unitarity"],
                       meta["max_lower_unitarity"]) > 1e-8):
            return False
        saved = _load(directory / f"probe_grid7_{index:03d}.npz")
        shapes = {"indices": (49, 2), "tangent_k_rad_m": (49, 2), "R": (98, 98), "R_full": (98, 98),
                  "gap_by_q_km": (49,), "reflection_error_by_q": (49,),
                  "initial_gap_by_q_km": (49,), "initial_reflection_error_by_q": (49,),
                  "T_lower": (98, 98), "U": (98, 2), "V": (98, 2),
                  "J": (UNIQUE_COUNT, 2, 2), "J0": (2, 2),
                  "P_source": (UNIQUE_COUNT, 2, 2), "P_transmitted": (UNIQUE_COUNT, 2, 2)}
        if version == GRID7_FORMAT:
            shapes.update({"initial_target_gap_by_q_km": (49,), "target_gap_by_q_km": (49,),
                           "window_upper_height_km": (), "turn_heights_km": (49, 2),
                           "match_height_km": (49,)})
        if any(saved[k].shape != shape or not np.all(np.isfinite(saved[k])) for k, shape in shapes.items()):
            return False
        asset = _load(ASSETS / f"frequency_{index:03d}.npz")
        ah = _load(AH_SOLUTIONS / f"solution_{index:03d}.npz")
        lookup = {tuple(q): i for i, q in enumerate(saved["indices"])}
        if len(lookup) != 49:
            return False
        shared = {tuple(q) for q in asset["grid5_indices"]}
        for q, j in lookup.items():
            initial_gap = 4. if q in GRID7_GAP4 else 3.
            target = 4. if initial_gap == 3. and saved["initial_reflection_error_by_q"][j] > 2e-3 else initial_gap
            if version == GRID7_FORMAT:
                window_height = float(saved["window_upper_height_km"])
                turns = saved["turn_heights_km"][j]
                match = float(saved["match_height_km"][j])
                if q in shared:
                    first_expected, expected_gap = initial_gap, target
                    margin = 0.
                else:
                    maximum = float(np.min(turns) - window_height - GRID7_MATCH_MARGIN_KM)
                    first_expected, expected_gap = min(initial_gap, maximum), min(target, maximum)
                    margin = GRID7_MATCH_MARGIN_KM
                if (not np.isclose(saved["initial_target_gap_by_q_km"][j], initial_gap, rtol=0, atol=1e-8)
                        or not np.isclose(saved["target_gap_by_q_km"][j], target, rtol=0, atol=1e-8)
                        or match < window_height + margin - 1e-9 or np.any(turns <= match)
                        or not np.isclose(np.min(turns) - match, saved["gap_by_q_km"][j], rtol=0, atol=1e-8)):
                    return False
            else:
                first_expected, expected_gap = initial_gap, target
            if (not np.isclose(saved["initial_gap_by_q_km"][j], first_expected, rtol=0, atol=1e-8)
                    or not np.isclose(saved["gap_by_q_km"][j], expected_gap, rtol=0, atol=1e-8)
                    or saved["reflection_error_by_q"][j] > 2e-3):
                return False
            sl = slice(2*j, 2*j+2)
            if not np.isclose(saved["reflection_error_by_q"][j],
                              np.linalg.norm(saved["R"][sl, sl]-saved["R_full"][sl, sl], 2),
                              rtol=1e-9, atol=1e-12):
                return False
        for i, q in enumerate(asset["grid5_indices"]):
            j = lookup[tuple(q)]
            five, seven = slice(2*i, 2*i+2), slice(2*j, 2*j+2)
            if (not np.array_equal(saved["tangent_k_rad_m"][j], asset["grid5_kt_rad_m"][i])
                    or not np.allclose(saved["U"][seven], asset["grid5_U"][five], atol=2e-12, rtol=0)
                    or not np.allclose(saved["V"][seven], asset["grid5_V"][five], atol=2e-12, rtol=0)
                    or not np.array_equal(saved["R"][seven, seven], ah["grid5_R"][five, five])
                    or not np.array_equal(saved["T_lower"][seven, seven], ah["grid5_T_lower"][five, five])):
                return False
        return True
    except (OSError, ValueError, KeyError, EOFError, TypeError, json.JSONDecodeError):
        return False


def _upgrade_grid7_legacy(index):
    """Add exact cutoff geometry to an existing v3 result without wave solves."""
    from .grid7_geometry import turning_heights_offset_km, window_upper_height_km
    from .wideband_ah_assets import TURN_ASSETS

    directory = GRID7_ASSETS
    path = directory / f"probe_grid7_{index:03d}.npz"
    meta_path = directory / f"probe_grid7_{index:03d}.json"
    if not _valid_grid7(directory, index, allow_legacy=True):
        return False
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta["format"] != GRID7_LEGACY_FORMAT:
        return False
    saved = _load(path)
    asset = _load(ASSETS / f"frequency_{index:03d}.npz")
    turns5 = _load(TURN_ASSETS / f"turn_{index:03d}.npz")
    if not np.array_equal(turns5["indices"], asset["grid5_indices"]):
        return False
    case, profile = case_profile()
    frequency = float(asset["frequency_hz"])
    height = window_upper_height_km(case)
    shared = {tuple(q): i for i, q in enumerate(asset["grid5_indices"])}
    turns = np.empty((49, 2)); matches = np.empty(49)
    initial_targets = np.empty(49); targets = np.empty(49)
    for j, (q, kt) in enumerate(zip(saved["indices"], saved["tangent_k_rad_m"])):
        q = tuple(int(v) for v in q)
        initial_target = 4. if q in GRID7_GAP4 else 3.
        target = 4. if initial_target == 3. and saved["initial_reflection_error_by_q"][j] > 2e-3 else initial_target
        old = shared.get(q)
        if old is not None:
            offsets = turns5["turn_heights_km"][old]
            match = float(turns5["match_height_km"][old])
            if not np.isclose(offsets[0]-match, saved["gap_by_q_km"][j], rtol=0, atol=1e-8):
                return False
        else:
            offsets = turning_heights_offset_km(case, profile, frequency, *kt)
            maximum = float(offsets[0]-GRID7_MATCH_MARGIN_KM)
            if (not np.isclose(saved["initial_gap_by_q_km"][j], min(initial_target, maximum), rtol=0, atol=1e-8)
                    or not np.isclose(saved["gap_by_q_km"][j], min(target, maximum), rtol=0, atol=1e-8)):
                return False
            match = float(offsets[0]-saved["gap_by_q_km"][j])
        turns[j] = height + offsets
        matches[j] = height + match
        initial_targets[j], targets[j] = initial_target, target
    saved.update({"window_upper_height_km": np.array(height), "turn_heights_km": turns,
                  "match_height_km": matches, "initial_target_gap_by_q_km": initial_targets,
                  "target_gap_by_q_km": targets})
    meta.update({"format": GRID7_FORMAT, "window_upper_height_km": height,
                 "turn_heights_km": turns.tolist(), "match_height_km": matches.tolist(),
                 "initial_target_gap_by_q_km": initial_targets.tolist(), "target_gap_by_q_km": targets.tolist(),
                 "geometry_provenance": "S4i saved shared turns; equivalent cold-plasma cutoff roots for extra bins"})
    temp_npz = path.with_name(f"{path.stem}.geometry.tmp.npz")
    temp_json = meta_path.with_name(f"{meta_path.stem}.geometry.tmp.json")
    np.savez_compressed(temp_npz, **saved)
    temp_json.write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp_npz, path)
    os.replace(temp_json, meta_path)
    return _valid_grid7(directory, index)


def _grid7_pending():
    case, profile = case_profile()
    signature = _cache_signature(case, profile)
    indices = list(range(0, N_FINE, 2))
    if any(not _valid(SOLUTIONS / f"joint_{i:03d}.npz", i, signature) for i in indices):
        raise ValueError("accepted 5x5 joint-frequency assets are incomplete or inconsistent")
    return [i for i in indices if not _valid_grid7(GRID7_ASSETS, i)]


def _run_grid7_job(index):
    """Report per-frequency errors promptly while other independent jobs run."""
    import traceback
    try:
        probe_grid7_same_backend(index, output_dir=GRID7_ASSETS, quiet=True)
        return {"index": index, "ok": True}
    except Exception as exc:
        report = {"index": index, "frequency_hz": 10e6 + DF_FINE_HZ * (index-N_FINE//2),
                  "ok": False, "error": str(exc), "traceback": traceback.format_exc()}
        directory = GRID7_OUT / "failures"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"failure_{index:03d}_{time.time_ns()}.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        return report


def run_grid7_reference():
    """Complete the 128-frequency, 40-time 7x7 reference and compare with 5x5."""
    import shutil

    started = time.perf_counter()
    GRID7_ASSETS.mkdir(parents=True, exist_ok=True)
    upgraded = sum(_upgrade_grid7_legacy(i) for i in range(0, N_FINE, 2))
    if upgraded:
        print(f"S4j 7x7: added physical geometry to {upgraded} prior frequency assets", flush=True)
    # Only reuse a probe satisfying the current fullwave-checked schema.
    if not _valid_grid7(GRID7_ASSETS, 64) and _valid_grid7(OUT, 64):
        for suffix in ("npz", "json"):
            shutil.copy2(OUT / f"probe_grid7_064.{suffix}", GRID7_ASSETS / f"probe_grid7_064.{suffix}")
    pending = _grid7_pending()
    count_reused = N_FINE // 2 - len(pending)
    print(f"S4j 7x7: {count_reused} reused; {len(pending)} frequencies to solve with {WORKERS} workers", flush=True)
    generation_started = time.perf_counter()
    failures = []
    if pending:
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            jobs = [pool.submit(_run_grid7_job, index) for index in pending]
            for count, future in enumerate(as_completed(jobs), 1):
                result = future.result()
                if not result["ok"]:
                    failures.append(result)
                    print(f"FAIL S4j 7x7 frequency {result['index']}: {result['error']}", flush=True)
                if count % 8 == 0 or count == len(jobs):
                    print(f"S4j 7x7: processed {count}/{len(jobs)} in {time.perf_counter()-generation_started:.1f} s", flush=True)
    generation_wall = time.perf_counter() - generation_started
    if failures:
        (GRID7_OUT / "generation_failures.json").write_text(json.dumps(failures, indent=2, allow_nan=False), encoding="utf-8")
        print(f"S4j 7x7 generation FAIL: {len(failures)} frequencies; completed assets preserved", flush=True)
        return False
    indices = list(range(0, N_FINE, 2))
    if any(not _valid_grid7(GRID7_ASSETS, i) for i in indices):
        raise ValueError("7x7 reference has an incomplete or incompatible frequency asset")
    seven = {key: [] for key in ("J", "J0", "P_source", "P_transmitted")}
    metas = []
    for index in indices:
        item = _load(GRID7_ASSETS / f"probe_grid7_{index:03d}.npz")
        metas.append(json.loads((GRID7_ASSETS / f"probe_grid7_{index:03d}.json").read_text(encoding="utf-8")))
        for key in seven:
            seven[key].append(item[key])
    seven = {key: np.asarray(value) for key, value in seven.items()}
    seven["frequency_hz"] = 10e6 + DF_FINE_HZ * (np.asarray(indices) - N_FINE // 2)
    seven["DeltaJ"] = seven["J"] - seven["J0"][:, None]
    five = _stack(5, indices)
    if not np.array_equal(seven["frequency_hz"], five["frequency_hz"]):
        raise ValueError("5x5 and 7x7 reference frequency axes differ")
    arrays = {"frequency_hz": seven["frequency_hz"],
              "unique_slow_time_s": np.arange(UNIQUE_COUNT) * DT_S,
              "slow_time_s": np.arange(N_TIME) * DT_S, "coherent_source_vector": COHERENT_SOURCE}
    for name, data in (("grid5", five), ("grid7", seven)):
        for key in ("J", "J0", "DeltaJ", "P_source", "P_transmitted"):
            arrays[name + "_" + key] = data[key]
    products = {}
    comparison = {}
    for fw in ("rectangular", "hann"):
        for tw in ("rectangular", "hann"):
            suffix = f"{fw}_{tw}"
            for name, data in (("grid5", five), ("grid7", seven)):
                key = f"{name}_{suffix}"
                products[key] = _products(data, fw, tw)
                for item, value in products[key].items():
                    arrays[key + "_" + item] = value
            comp = _angular_comparison(five, seven, products["grid5_"+suffix], products["grid7_"+suffix])
            # _angular_comparison treats its second argument as the reference.
            comp["worst_peak_grid7"] = comp.pop("worst_peak_grid5")
            comp["worst_peak_grid5"] = comp.pop("worst_peak_grid3")
            comparison[suffix] = comp
    time_check = _time_subsample(seven)
    metrics = {
        "new_background_unitarity": _metric(max(max(m["max_turn_unitarity"], m["max_upper_unitarity"],
            m["max_lower_unitarity"]) for m in metas), 1e-8),
        "all_7grid_reflection_blocks_vs_fullwave": _metric(max(m["max_reflection_block_error"] for m in metas), 2e-3),
        "feedback_residual": _metric(max(m["max_feedback_residual"] for m in metas), 1e-8),
        "source_output_power_residual": _metric(max(m["max_power_residual"] for m in metas), 1e-8),
        "two_dimensional_parseval": _metric(max(float(x["parseval"]) for x in products.values()), 1e-10),
        "coherent_decomposition": _metric(max(float(x["decomposition"]) for x in products.values()), 1e-10),
        "time_20_vs_40_source_normalized_J": _metric(time_check["source_normalized_J_max_relative"], 1e-4),
        "angular_5_to_7_source_normalized_jones": _metric(max(x["jones_max_relative"] for x in comparison.values()), 2e-3),
        "angular_5_to_7_reportable_peaks": _metric(max(x["peak_max_relative"] for x in comparison.values()), .05),
    }
    validation = {"status": "PASS" if all(x["pass"] for x in metrics.values()) else "FAIL", "metrics": metrics}
    summary = {"status": validation["status"], "comparison_5_to_7": comparison,
               "time_subsample_20_vs_40": time_check,
               "scope": "128 common even physical frequencies; 40 direct Ne windows per frequency"}
    np.savez_compressed(GRID7_OUT / "observables.npz", **arrays)
    manifest = {"command": "python -B -m ray_wave_oneway --case joint-delay-doppler-grid7",
        "backend": "planar_ah_hamiltonian_local_maxwell / planar_wkb", "frequency_count": len(indices),
        "frequency_spacing_hz": 2 * DF_FINE_HZ, "unique_time_count": UNIQUE_COUNT,
        "time_step_s": DT_S, "period_s": PERIOD_S, "repetitions": REPETITIONS, "time_count": N_TIME,
        "new_bins_per_frequency": 24, "shared_bins_per_frequency": 25, "upper_overlap_samples": 201,
        "upper_gauss_order": 4, "turn_step_m": 10., "turn_match_gaps_km": [3., 4.],
        "four_km_q": [list(q) for q in sorted(GRID7_GAP4)], "format": GRID7_FORMAT,
        "adaptive_matching": "retry 4 km only when a 3 km new-q reflection block exceeds 2e-3 against fullwave",
        "source_normalization": "mean(wf^2*wt^2*c^H P_source(f,t)c)",
        "array_axes": {"J/DeltaJ/P_source/P_transmitted": ["frequency_hz", "unique_slow_time_s", "mode_out", "mode_in"],
                       "J0": ["frequency_hz", "mode_out", "mode_in"],
                       "joint field/power": "delay_s x doppler_hz, transformed from 160 slow_time_s samples"},
        "runtime": {"workers": WORKERS, "new_count": len(pending), "reused_count": count_reused,
                    "geometry_upgraded_count_this_run": upgraded,
                    "generation_wall_seconds": generation_wall,
                    "worker_wall_seconds_sum": sum(m["total_wall_seconds"] for m in metas),
                    "wall_seconds_before_manifest": time.perf_counter()-started,
                    "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                    "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS")}, "arrays": list(arrays)}
    for name, value in (("manifest.json", manifest), ("summary.json", summary), ("validation.json", validation)):
        (GRID7_OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    print(f"S4j 7x7 {validation['status']}: {sum(x['pass'] for x in metrics.values())}/{len(metrics)} checks", flush=True)
    for name, metric in metrics.items():
        if not metric["pass"]:
            print(f"FAIL {name}: {metric['value']:.8g} > {metric['limit']:.8g}", flush=True)
    return validation["status"] == "PASS"


def run_joint_delay_doppler():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    build = _build()
    five = _stack(5, range(N_FINE))
    coarse5 = {key: value[::2] for key, value in five.items()}
    three = _stack(3, range(0, N_FINE, 2))
    if not np.array_equal(coarse5["frequency_hz"], three["frequency_hz"]):
        raise ValueError("3x3 and 5x5 physical frequencies differ")
    arrays = {"frequency_hz": five["frequency_hz"], "coarse_frequency_hz": three["frequency_hz"],
              "unique_time_s": np.arange(UNIQUE_COUNT) * DT_S,
              "unique_slow_time_s": np.arange(UNIQUE_COUNT) * DT_S,
              "slow_time_s": np.arange(N_TIME) * DT_S, "coherent_source_vector": COHERENT_SOURCE}
    for name, group in (("grid5_fine", five), ("grid5_coarse", coarse5), ("grid3_coarse", three)):
        for key in ("J", "J0", "DeltaJ", "P_source", "P_source0", "P_transmitted", "cross_bins"):
            arrays[name + "_" + key] = group[key]
    products = {}
    for name, group in (("grid5_fine", five), ("grid5_coarse", coarse5), ("grid3_coarse", three)):
        for fw in ("rectangular", "hann"):
            for tw in ("rectangular", "hann"):
                key = f"{name}_{fw}_{tw}"
                products[key] = _products(group, fw, tw)
                for item, value in products[key].items():
                    arrays[key + "_" + item] = value
    anchor = _anchors()
    time_check = _time_subsample(five)
    drift = _drift_channels(five)
    angular = {}
    for fw in ("rectangular", "hann"):
        for tw in ("rectangular", "hann"):
            label = f"{fw}_{tw}"
            angular[label] = _angular_comparison(three, coarse5,
                products[f"grid3_coarse_{label}"], products[f"grid5_coarse_{label}"])
    main = products["grid5_fine_rectangular_rectangular"]
    freq_fold = max(_frequency_fold(products[f"grid5_coarse_{fw}_{tw}"], products[f"grid5_fine_{fw}_{tw}"])
                    for fw in ("rectangular", "hann") for tw in ("rectangular", "hann"))
    static = dict(five)
    static["J"] = np.repeat(five["J"][:, :1], UNIQUE_COUNT, axis=1)
    static["P_source"] = np.repeat(five["P_source"][:, :1], UNIQUE_COUNT, axis=1)
    static_p = _products(static, "rectangular", "rectangular")["total_power"]
    zero_bin = N_TIME // 2
    stationary_leak = float(np.sum(static_p[:, np.arange(N_TIME) != zero_bin]) / max(np.sum(static_p), 1e-30))
    metrics = {
        "t0_against_S4i": _metric(max(np.max(five["baseline_error"]), np.max(three["baseline_error"])), 1e-10),
        "feedback_residual": _metric(max(np.max(five["max_feedback"]), np.max(three["max_feedback"])), 1e-8),
        "source_output_power_residual": _metric(max(np.max(five["max_power"]), np.max(three["max_power"])), 1e-8),
        "negative_source_power_eigenvalue": _metric(max(0., -np.min(five["min_source_eigenvalue"]), -np.min(three["min_source_eigenvalue"])), 1e-10),
        "period_anchor_S": _metric(anchor["period_S"], 1e-9), "period_anchor_J": _metric(anchor["period_J"], 1e-9),
        "reverse_anchor_S": _metric(anchor["reverse_S"], 1e-9), "reverse_anchor_J": _metric(anchor["reverse_J"], 1e-9),
        "stationary_actual_S": _metric(anchor["stationary_S"], 1e-10),
        "zero_irregularity_DeltaJ": _metric(anchor["zero_delta_J"], 1e-10),
        "stationary_nonzero_doppler_power": _metric(stationary_leak, 1e-10),
        "synthetic_delay_signed_doppler": _metric(_synthetic_check(), 1e-10),
        "independent_2d_DFT": _metric(_direct_transform_check(five), 1e-10),
        "two_dimensional_parseval": _metric(max(float(x["parseval"]) for x in products.values()), 1e-10),
        "coherent_decomposition": _metric(max(float(x["decomposition"]) for x in products.values()), 1e-10),
        "reverse_doppler_spectrum": _metric(_reverse_check(five, main), 1e-9),
        "frequency_complex_fold": _metric(freq_fold, 1e-10),
        "time_20_vs_40_source_normalized_J": _metric(time_check["source_normalized_J_max_relative"], 1e-4),
        "actual_drift_channel_peak_hz": _metric(drift["maximum_peak_error_hz"], 1 / (N_TIME * DT_S) + 1e-12),
        "angular_source_normalized_jones": _metric(max(x["jones_max_relative"] for x in angular.values()), 2e-3),
        "angular_reportable_peaks": _metric(max(x["peak_max_relative"] for x in angular.values()), .05),
    }
    diagnostics = {
        "angular_3_to_5_source_normalized_jones": metrics.pop("angular_source_normalized_jones"),
        "angular_3_to_5_reportable_peaks": metrics.pop("angular_reportable_peaks"),
    }
    reference_state, reference_metrics = _reference_state(GRID7_OUT, coarse5)
    for name, metric in reference_metrics.items():
        key = name if name.startswith("angular_5_to_7_") else "grid7_reference_" + name
        metrics[key] = metric
    validation = {"status": _stage_status(metrics, reference_state),
                  "reference_state": reference_state, "metrics": metrics,
                  "diagnostics": diagnostics}
    peak = np.unravel_index(np.argmax(main["total_power"]), main["total_power"].shape)
    summary = {"status": validation["status"], "main_peak": {"delay_s": float(main["delay_s"][peak[0]]),
               "doppler_hz": float(main["doppler_hz"][peak[1]]), "power_per_source": float(main["total_power"][peak])},
               "angular_comparison": angular, "time_subsample_20_vs_40": time_check, "drift_channels": drift,
               "anchor_max_relative": anchor, "frequency_fold_relative": freq_fold,
               "minimum_interference_power": min(float(np.min(x["interference_power"])) for x in products.values())}
    np.savez_compressed(OUT / "observables.npz", **arrays)
    manifest = {"command": "python -B -m ray_wave_oneway --case joint-delay-doppler",
                "backend": "planar_ah_hamiltonian_local_maxwell", "lower_backend": "planar_wkb",
                "physical_frequency_count": N_FINE, "frequency_spacing_hz": DF_FINE_HZ,
                "unique_time_count": UNIQUE_COUNT, "time_step_s": DT_S, "period_s": PERIOD_S,
                "repetitions": REPETITIONS, "time_count": N_TIME, "velocity_m_s": VELOCITY.tolist(),
                "density": "Ne_mid*(1+0.05*cos(2*pi*(u-100*t)/500)+0.03*cos(2*pi*(v-60*t)/600))",
                "source_normalization": "mean(wf^2*wt^2*c^H P_source(f,t)c)",
                "doppler_convention": "ifft slow time, exp(+i 2 pi nu t); response exp(-i 2 pi nu t)",
                "array_axes": {"grid*_J, grid*_DeltaJ, grid*_P_source, grid*_P_transmitted":
                               ["physical_frequency", "unique_slow_time_s", "output_or_source_mode", "input_source_mode"],
                               "grid*_J0, grid*_P_source0": ["physical_frequency", "output_or_source_mode", "input_source_mode"],
                               "grid*_cross_bins": ["physical_frequency", "unique_slow_time_s", "signed_transverse_channel"],
                               "joint field/power": "delay_s x doppler_hz; transformed from all 160 slow_time_s samples"},
                "conditions": "frozen planar background, constant commensurate transverse velocity; local fixed E/H templates",
                "arrays": list(arrays), "runtime": {**build, "wall_seconds_before_manifest": time.perf_counter()-started,
                "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"), "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS")}}
    for name, value in (("manifest.json", manifest), ("summary.json", summary), ("validation.json", validation)):
        (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    print(f"S4j {validation['status']}: {sum(x['pass'] for x in metrics.values())}/{len(metrics)} checks", flush=True)
    for name, metric in metrics.items():
        if not metric["pass"]:
            print(f"FAIL {name}: {metric['value']:.8g} > {metric['limit']:.8g}", flush=True)
    if reference_state == "PENDING_REFERENCE":
        print("PENDING_REFERENCE: run python -B -m ray_wave_oneway --case joint-delay-doppler-grid7", flush=True)
    elif reference_state == "FAIL":
        print("FAIL grid7 reference is invalid, failed, or does not match the main data", flush=True)
    print(f"S4j main peak delay {summary['main_peak']['delay_s']:.8g} s, Doppler {summary['main_peak']['doppler_hz']:.8g} Hz", flush=True)
    return validation["status"] == "PASS"
