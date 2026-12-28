"""Controlled one-way, fixed-snapshot, true-frequency power-delay product."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.signal import find_peaks

from .doppler_static import case_profile, load_static5
from .layered_reflection import layered_reflection_operator
from .nonlinear_background import _models, _receiver_ports, _solve, _window
from .stratified_transport import stratified_lower_transport
from .two_transverse import BUFFER_KM, MATCH_GAP_KM, _port_overlap
from .wideband_assets import (ASSETS, BACKEND, DF_FINE_HZ, FULLWAVE_STEP_M, N_FINE,
                              OUT, WORKERS, _read_valid, _signature, generate_assets)


SOLUTIONS = OUT / "frequency_solutions"
N_TERMS = 4
COHERENT_SOURCE = np.array([1., 1j], complex) / np.sqrt(2.)
# Center each finite interval at half its period, yielding nonnegative delays.
REFERENCE_DELAY_POLICY = "half_delay_period"


def _solution_signature(signature):
    return signature + ":planar_wkb_3x2_neumann4_v1"


def _read_solution_valid(path, index, signature):
    try:
        with np.load(path, allow_pickle=False) as data:
            if str(data["signature"]) != _solution_signature(signature) or int(data["index"]) != index:
                return False
            for key in ("grid5_J", "grid5_J0", "grid5_P_source", "grid5_feedback"):
                if not np.all(np.isfinite(data[key])):
                    return False
            if index % 2 == 0 and not np.all(np.isfinite(data["grid3_J"])):
                return False
            return True
    except (OSError, KeyError, ValueError, EOFError):
        return False


def _neumann(S, R, U, V, lower, exact):
    m = R.shape[0]
    rr, lr = S[m:, m:], S[:m, m:]
    feedback = R @ rr
    receiver = V.conj().T @ lower @ lr
    amplitude = R @ U
    terms = []
    for _ in range(N_TERMS):
        terms.append(receiver @ amplitude)
        amplitude = feedback @ amplitude
    terms = np.asarray(terms)
    # This inequality is valid even if the operator norm exceeds one:
    # ||receiver (I-F)^-1 F^N R U|| <= ||receiver (I-F)^-1|| ||F^N R U||.
    inverse_receiver = np.linalg.solve((np.eye(m)-feedback).T, receiver.T).T
    bound = float(np.linalg.norm(inverse_receiver, 2)*np.linalg.norm(amplitude, 2))
    remainder = exact - np.sum(terms, axis=0)
    return {"feedback": feedback, "terms": terms, "remainder": remainder,
            "remainder_bound": bound, "remainder_actual": float(np.linalg.norm(remainder, 2)),
            "feedback_spectral_radius": float(np.max(np.abs(np.linalg.eigvals(feedback))))}


def _grid_solution(asset, size, lower):
    prefix = f"grid{size}_"
    S, S0, R, U, V = (asset[prefix+key] for key in ("S", "S0", "R", "U", "V"))
    actual = _solve(S, R, U, V, lower)
    background = _solve(S0, R, U, V, lower)
    terms = _neumann(S, R, U, V, lower, actual["J"])
    output = {"J": actual["J"], "J0": background["J"],
              "P_source": actual["P_source"], "P_source0": background["P_source"],
              "P_transmitted": actual["P_transmitted"], "T_lower": lower,
              "feedback_residual": np.array(actual["feedback_residual"]),
              "power_matrix_residual": np.array(actual["power_matrix_residual"]),
              "background_power_matrix_residual": np.array(background["power_matrix_residual"]),
              "source_min_eigenvalue": np.array(np.min(np.linalg.eigvalsh(
                  (actual["P_source"] + actual["P_source"].conj().T)/2))),
              **terms}
    if (not np.all(np.isfinite(output["J"])) or output["power_matrix_residual"] > 1e-8
            or output["background_power_matrix_residual"] > 1e-8
            or output["feedback_residual"] > 1e-8 or output["source_min_eigenvalue"] < -1e-10
            or output["feedback_spectral_radius"] >= 1.
            or output["remainder_actual"] > output["remainder_bound"] + 1e-12):
        raise ValueError(f"grid {size} power, feedback or Neumann condition failed")
    return output


def _solve_frequency(index):
    case, profile = case_profile()
    signature = _signature(case, profile)
    path = ASSETS / f"frequency_{index:03d}.npz"
    if not _read_valid(path, index, signature):
        raise ValueError(f"frequency asset {index} is unavailable or incompatible")
    with np.load(path, allow_pickle=False) as saved:
        asset = {key: saved[key].copy() for key in saved.files}
    frequency = float(asset["frequency_hz"])
    started = time.perf_counter()
    model = _models(case, frequency, profile)["O"]
    window, _ = _window(case, model, 5, case.entrance, case.thickness_m)
    receiver = _receiver_ports(case, model, window)
    if (not np.array_equal(window["indices"], asset["grid5_indices"])
            or not np.array_equal(window["tangent_k_rad_m"], asset["grid5_kt_rad_m"])):
        raise ValueError("lower transport and saved window have different angular bins")
    lower = np.zeros((50, 50), complex)
    lower_unitarity = np.zeros(25)
    for i, (slab, kt, port) in enumerate(zip(window["slabs"], window["tangent_k_rad_m"], receiver)):
        result = stratified_lower_transport(case, frequency, *kt, port, slab.left_ports, model=model)
        lower[2*i:2*i+2, 2*i:2*i+2] = result["T_lower"]
        lower_unitarity[i] = result["meta"]["unitarity_residual"]
    if not np.all(np.isfinite(lower_unitarity)) or np.max(lower_unitarity) > 1e-8:
        raise ValueError("lower transport power normalization failed")
    data = {"signature": np.array(_solution_signature(signature)), "index": np.array(index),
            "frequency_hz": np.array(frequency), "lower_unitarity": lower_unitarity}
    for key, value in _grid_solution(asset, 5, lower).items():
        data["grid5_"+key] = value
    if index % 2 == 0:
        lookup = {tuple(q): i for i, q in enumerate(asset["grid5_indices"])}
        lower3 = np.zeros((18, 18), complex)
        for j, q in enumerate(asset["grid3_indices"]):
            i = lookup[tuple(q)]
            lower3[2*j:2*j+2, 2*j:2*j+2] = lower[2*i:2*i+2, 2*i:2*i+2]
        for key, value in _grid_solution(asset, 3, lower3).items():
            data["grid3_"+key] = value
    data["solve_wall_seconds"] = np.array(time.perf_counter()-started)
    target = SOLUTIONS / f"solution_{index:03d}.npz"
    temp = target.with_name(f"{target.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(temp, **data)
    os.replace(temp, target)
    return index, float(data["solve_wall_seconds"])


def solve_assets(workers=WORKERS, *, only_ready=False):
    SOLUTIONS.mkdir(parents=True, exist_ok=True)
    case, profile = case_profile()
    signature = _signature(case, profile)
    missing = [i for i in range(N_FINE)
               if not _read_solution_valid(SOLUTIONS / f"solution_{i:03d}.npz", i, signature)]
    if only_ready:
        missing = [i for i in missing if _read_valid(ASSETS / f"frequency_{i:03d}.npz", i, signature)]
    print(f"S4h planar-WKB lower and coupled solutions: {len(missing)} available to compute", flush=True)
    started = time.perf_counter()
    if missing:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_solve_frequency, i) for i in missing]
            for done, future in enumerate(as_completed(futures), 1):
                index, elapsed = future.result()
                if done == 1 or done % 16 == 0 or done == len(missing):
                    print(f"  {done}/{len(missing)} lower solutions complete; "
                          f"latest index={index}, worker={elapsed:.2f}s", flush=True)
    return {"new_solution_count": len(missing), "workers": workers,
            "solution_wall_seconds": time.perf_counter()-started}


def _stack_solutions(size, indices):
    keys = ("J", "J0", "P_source", "P_source0", "P_transmitted", "T_lower",
            "feedback", "terms", "remainder", "remainder_bound", "remainder_actual",
            "feedback_spectral_radius", "feedback_residual", "power_matrix_residual",
            "background_power_matrix_residual", "source_min_eigenvalue")
    result = {key: [] for key in keys}
    result["frequency_hz"] = []
    result["lower_unitarity"] = []
    for index in indices:
        with np.load(SOLUTIONS / f"solution_{index:03d}.npz", allow_pickle=False) as item:
            result["frequency_hz"].append(float(item["frequency_hz"]))
            result["lower_unitarity"].append(item["lower_unitarity"].copy())
            for key in keys:
                result[key].append(item[f"grid{size}_"+key].copy())
    return {key: np.asarray(value) for key, value in result.items()}


def _pulse(values, frequency, window, reference_delay_s=None, carrier_frequency_hz=10e6):
    frequency = np.asarray(frequency)
    values = np.asarray(values)
    n = len(frequency)
    step = float(frequency[1]-frequency[0])
    if (n < 2 or not np.allclose(np.diff(frequency), step, rtol=0, atol=1e-9)
            or values.shape[0] != n or np.shape(window) != (n,)):
        raise ValueError("power-delay transform requires uniform physical frequencies")
    if reference_delay_s is None:
        reference_delay_s = 1/(2*step)
    offset = frequency-carrier_frequency_hz
    weight = window*np.exp(-2j*np.pi*offset*reference_delay_s)
    weight = weight.reshape((n,) + (1,)*(values.ndim-1))
    weighted = values*weight
    pulse = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(weighted, axes=0), axis=0), axes=0)/n
    delay = np.fft.fftshift(np.fft.fftfreq(n, d=step))+reference_delay_s
    return delay, pulse


def _products(series, window_name):
    frequency = series["frequency_hz"]
    n = len(frequency)
    window = (np.ones(n) if window_name == "rectangular" else
              .5-.5*np.cos(2*np.pi*np.arange(n)/n))
    c = COHERENT_SOURCE
    actual = np.einsum("fij,j->fi", series["J"], c)
    background = np.einsum("fij,j->fi", series["J0"], c)
    delta = actual-background
    terms = np.einsum("fkij,j->fki", series["terms"], c)
    remainder = np.einsum("fij,j->fi", series["remainder"], c)
    psrc_complex = np.einsum("i,fij,j->f", c.conj(), series["P_source"], c)
    if np.max(np.abs(psrc_complex.imag)) > 1e-10 or np.min(psrc_complex.real) <= 0:
        raise ValueError("coherent source power is not real and positive")
    source_mean = float(np.mean(window**2*psrc_complex.real))
    delay, total_pulse = _pulse(actual, frequency, window)
    _, background_pulse = _pulse(background, frequency, window)
    _, delta_pulse = _pulse(delta, frequency, window)
    _, term_pulse = _pulse(terms, frequency, window)
    _, remainder_pulse = _pulse(remainder, frequency, window)
    total = np.sum(abs(total_pulse)**2, axis=-1)/source_mean
    background_power = np.sum(abs(background_pulse)**2, axis=-1)/source_mean
    delta_power = np.sum(abs(delta_pulse)**2, axis=-1)/source_mean
    term_power = np.sum(abs(term_pulse)**2, axis=-1)/source_mean
    expected = float(np.mean(window**2*np.sum(abs(actual)**2, axis=-1)))
    observed = float(np.sum(abs(total_pulse)**2))
    parseval = abs(expected-observed)/max(expected, 1e-30)
    reconstruction = float(np.max(abs(total_pulse - term_pulse.sum(axis=1) - remainder_pulse)))
    return {"delay_s": delay, "reference_delay_s": np.array(1/(2*(frequency[1]-frequency[0]))),
            "window": window, "P_source_coherent": psrc_complex.real,
            "weighted_source_power_mean_W": np.array(source_mean),
            "total_pulse": total_pulse, "background_pulse": background_pulse,
            "delta_pulse": delta_pulse, "term_pulse": term_pulse,
            "remainder_pulse": remainder_pulse,
            "total_energy_per_source_bin": total,
            "background_energy_per_source_bin": background_power,
            "delta_energy_per_source_bin": delta_power,
            "interference_energy_per_source_bin": total-background_power-delta_power,
            "term_energy_per_source_bin": term_power,
            "feedback_coherent_cross_and_remainder_energy_per_source_bin": total-term_power.sum(axis=1),
            "parseval_relative": np.array(parseval), "pulse_reconstruction_absolute": np.array(reconstruction)}


def _dft_selfcheck():
    n, step = 128, 625.
    offsets = (np.arange(n)-n//2)*step
    frequency = 10e6+offsets
    reference_delay_s = 1/(2*step)
    true_delay = .0004 + 7/(n*step)
    response = np.exp(2j*np.pi*offsets*true_delay)
    delay, result = _pulse(response, frequency, np.ones(n))
    dft = (np.exp(-2j*np.pi*np.outer(delay-reference_delay_s, offsets)) @
           (response*np.exp(-2j*np.pi*offsets*reference_delay_s)))/n
    return {"dft_error": float(np.max(abs(result-dft))),
            "signed_delay_error_s": float(abs(delay[np.argmax(abs(result))]-true_delay)),
            "parseval_relative": float(abs(np.sum(abs(result)**2)-np.mean(abs(response)**2)))}


def _peak_comparison(three, five, threshold=1e-6):
    if not np.array_equal(three["delay_s"], five["delay_s"]):
        raise ValueError("angular-grid pulse comparison requires identical delay bins")
    a, b = three["total_energy_per_source_bin"], five["total_energy_per_source_bin"]
    indices = np.union1d(find_peaks(a)[0], find_peaks(b)[0])
    indices = indices[np.maximum(a[indices], b[indices]) >= threshold]
    peaks = [{"index": int(i), "delay_s": float(five["delay_s"][i]),
              "grid3": float(a[i]), "grid5": float(b[i]),
              "absolute_difference": float(abs(a[i]-b[i])),
              "relative_difference": float(abs(a[i]-b[i])/max(b[i], 1e-30))} for i in indices]
    return {"threshold": threshold, "count": len(peaks),
            "max_relative": max((p["relative_difference"] for p in peaks), default=0.),
            "max_absolute": max((p["absolute_difference"] for p in peaks), default=0.),
            "peaks": peaks}


def _half_step_comparison(coarse, fine):
    n = len(coarse["delay_s"])
    if len(fine["delay_s"]) != 2*n:
        raise ValueError("fine pulse grid must double the delay period")
    central = slice(0, n)
    np.testing.assert_allclose(coarse["delay_s"], fine["delay_s"][central], rtol=0, atol=1e-14)
    a, b = coarse["total_energy_per_source_bin"], fine["total_energy_per_source_bin"]
    outside = b[n:]
    # Frequency decimation folds complex fields, not already-squared powers.
    folded = fine["total_pulse"][:n] + fine["total_pulse"][n:]
    folded_power = np.sum(abs(folded)**2, axis=1)/float(coarse["weighted_source_power_mean_W"])
    return {"outside_coarse_period_fraction": float(np.sum(outside)/max(np.sum(b), 1e-30)),
            "common_axis_max_absolute_difference": float(np.max(abs(a-b[central]))),
            "folded_complex_field_max_absolute_difference": float(np.max(abs(coarse["total_pulse"]-folded))),
            "folded_power_max_absolute_difference": float(np.max(abs(a-folded_power))),
            "coarse_interval_s": [float(coarse["delay_s"][0]),
                                   float(coarse["delay_s"][0]+1/625.)]}


def _refine_frequency(index):
    case, profile = case_profile()
    with np.load(ASSETS / f"frequency_{index:03d}.npz", allow_pickle=False) as item:
        asset = {key: item[key].copy() for key in item.files}
    with np.load(SOLUTIONS / f"solution_{index:03d}.npz", allow_pickle=False) as item:
        base_j, lower = item["grid5_J"].copy(), item["grid5_T_lower"].copy()
    frequency = float(asset["frequency_hz"])
    model = _models(case, frequency, profile)["O"]
    window, _ = _window(case, model, 5, case.entrance, case.thickness_m)
    refined = np.zeros((50, 50), complex)
    for i, (slab, kt) in enumerate(zip(window["slabs"], window["tangent_k_rad_m"])):
        result = layered_reflection_operator(
            frequency, *kt, None, None, case.magnetic_field_v_T, case.plasma_coefficient,
            start_height_km=0., match_gap_km=MATCH_GAP_KM, evanescent_buffer_km=BUFFER_KM,
            step_m=5., ne_profile=profile)
        to_full = _port_overlap(result["ports"].forward, slab.right_ports.forward, 1)
        from_full = _port_overlap(slab.right_ports.backward, result["ports"].backward, -1)
        refined[2*i:2*i+2, 2*i:2*i+2] = from_full @ result["R"] @ to_full
    j = _solve(asset["grid5_S"], refined, asset["grid5_U"], asset["grid5_V"], lower)["J"]
    delta = float(np.linalg.norm(j-base_j, 2)/max(np.linalg.norm(j, 2), 1e-30))
    error = float(max(np.linalg.norm(refined[2*i:2*i+2, 2*i:2*i+2] -
                                     asset["grid5_R"][2*i:2*i+2, 2*i:2*i+2], 2)
                      for i in range(25)))
    target = OUT / f"refinement_{index:03d}.npz"
    np.savez_compressed(target, frequency_hz=frequency, R_5m=refined, J_5m=j,
                        J_10m=base_j, Jones_relative=delta, R_block_max_absolute=error)
    return {"index": index, "frequency_hz": frequency, "Jones_relative": delta,
            "R_block_max_absolute": error, "reference_step_m": 5.}


def refinement_checks():
    indices = (0, N_FINE//2, N_FINE-1)
    print("S4h 5 m full-layer refinement at lower edge, center and upper edge", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(_refine_frequency, indices))
    return rows


def _metric(value, limit):
    value = float(value)
    return {"value": value, "limit": limit, "pass": bool(np.isfinite(value) and value <= limit)}


def _relative_frequency_error(first, reference):
    return max(float(np.linalg.norm(a-b, 2)/max(np.linalg.norm(b, 2), 1e-30))
               for a, b in zip(first, reference))


def _center_ah_comparison():
    case, profile = case_profile()
    ah, path = load_static5(case, profile)
    with np.load(SOLUTIONS / f"solution_{N_FINE//2:03d}.npz", allow_pickle=False) as item:
        lower, jones = item["grid5_T_lower"], item["grid5_J"]
        ah_lower = ah["grid5_T_lower"]
        lower_error = max(float(np.linalg.norm(lower[2*i:2*i+2, 2*i:2*i+2] -
                                               ah_lower[2*i:2*i+2, 2*i:2*i+2], 2))
                          for i in range(25))
        ah_jones = ah["grid5_actual_J"]
        jones_difference = float(np.linalg.norm(jones-ah_jones, 2)/np.linalg.norm(ah_jones, 2))
    return {"source": path, "frequency_hz": case.frequency_hz,
            "source_backend": "AH_ray_plus_local_fullwave_turn",
            "lower_max_block_absolute": lower_error,
            "Jones_fullwave_vs_AH_relative_model_difference": jones_difference}


def run_wideband():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    assets_stats = generate_assets()
    solution_stats = solve_assets()
    refined = refinement_checks()
    fine = _stack_solutions(5, range(N_FINE))
    coarse = {key: value[::2] for key, value in fine.items()}
    three = _stack_solutions(3, range(0, N_FINE, 2))
    expected_fine = 10e6+DF_FINE_HZ*(np.arange(N_FINE)-N_FINE//2)
    np.testing.assert_array_equal(fine["frequency_hz"], expected_fine)
    np.testing.assert_array_equal(three["frequency_hz"], expected_fine[::2])
    products = {(grid, window): _products(series, window)
                for grid, series in (("grid5_fine", fine), ("grid5_coarse", coarse), ("grid3_coarse", three))
                for window in ("rectangular", "hann")}
    dft = _dft_selfcheck()
    angular_freq = _relative_frequency_error(three["J"], coarse["J"])
    peaks = {window: _peak_comparison(products[("grid3_coarse", window)],
                                      products[("grid5_coarse", window)])
             for window in ("rectangular", "hann")}
    half = {window: _half_step_comparison(products[("grid5_coarse", window)],
                                          products[("grid5_fine", window)])
            for window in ("rectangular", "hann")}
    ah = _center_ah_comparison()
    asset_wall, reflect_unitarity = [], []
    for i in range(N_FINE):
        with np.load(ASSETS / f"frequency_{i:03d}.npz", allow_pickle=False) as item:
            asset_wall.append(float(item["build_wall_seconds"]))
            reflect_unitarity.append(float(np.max(item["grid5_reflection_unitarity"])))
    all_products = list(products.values())
    bounds = np.r_[np.maximum(fine["remainder_actual"]-fine["remainder_bound"], 0.),
                   np.maximum(three["remainder_actual"]-three["remainder_bound"], 0.)]
    metrics = {
        "positive_delay_sign_error_s": _metric(dft["signed_delay_error_s"], 1e-14),
        "explicit_dft_complex_error": _metric(dft["dft_error"], 1e-10),
        "parseval_max_relative": _metric(max(float(p["parseval_relative"]) for p in all_products), 1e-10),
        "pulse_feedback_reconstruction_absolute": _metric(max(float(p["pulse_reconstruction_absolute"]) for p in all_products), 1e-10),
        "fullwave_reflection_unitarity": _metric(max(reflect_unitarity), 1e-8),
        "lower_transport_unitarity": _metric(np.max(fine["lower_unitarity"]), 1e-8),
        "feedback_residual": _metric(max(np.max(fine["feedback_residual"]), np.max(three["feedback_residual"])), 1e-8),
        "source_power_matrix_residual": _metric(max(np.max(fine["power_matrix_residual"]), np.max(three["power_matrix_residual"])), 1e-8),
        "background_power_matrix_residual": _metric(max(np.max(fine["background_power_matrix_residual"]), np.max(three["background_power_matrix_residual"])), 1e-8),
        "negative_source_power_eigenvalue": _metric(max(0., -float(min(np.min(fine["source_min_eigenvalue"]), np.min(three["source_min_eigenvalue"])))), 1e-10),
        "lower_vs_actual_AH_max_block": _metric(ah["lower_max_block_absolute"], 1e-5),
        "fullwave_5m_refinement_Jones_relative": _metric(max(row["Jones_relative"] for row in refined), 2e-3),
        "angular_3_to_5_Jones_relative": _metric(angular_freq, 2e-3),
        "rectangular_reportable_peak_3_to_5_relative": _metric(peaks["rectangular"]["max_relative"], .1),
        "hann_reportable_peak_3_to_5_relative": _metric(peaks["hann"]["max_relative"], .1),
        "hann_outside_coarse_period_fraction": _metric(half["hann"]["outside_coarse_period_fraction"], 1e-6),
        "rectangular_complex_folding_error": _metric(half["rectangular"]["folded_complex_field_max_absolute_difference"], 1e-10),
        "hann_complex_folding_error": _metric(half["hann"]["folded_complex_field_max_absolute_difference"], 1e-10),
        "neumann_remainder_bound_violation": _metric(np.max(bounds), 1e-12),
        "neumann_spectral_radius": _metric(max(np.max(fine["feedback_spectral_radius"]), np.max(three["feedback_spectral_radius"])), 1.-1e-12),
    }
    status = "PASS" if all(m["pass"] for m in metrics.values()) else "FAIL"
    data = {"coherent_source_vector": COHERENT_SOURCE,
            "coarse_reference_delay_s": np.array(1/(2*625.)),
            "fine_reference_delay_s": np.array(1/(2*DF_FINE_HZ)),
            "frequency_origin_hz": np.array(10e6)}
    for name, series in (("grid5_fine", fine), ("grid5_coarse", coarse), ("grid3_coarse", three)):
        for key, value in series.items():
            data[name+"_"+key] = value
        data[name+"_DeltaJ"] = series["J"]-series["J0"]
    for (grid, window), product in products.items():
        for key, value in product.items():
            data[grid+"_"+window+"_"+key] = value
    np.savez_compressed(OUT / "observables.npz", **data)
    main_hann = products[("grid5_coarse", "hann")]
    fine_hann = products[("grid5_fine", "hann")]
    peak_index = int(np.argmax(main_hann["total_energy_per_source_bin"]))
    term_peaks = []
    for k in range(N_TERMS):
        power = main_hann["term_energy_per_source_bin"][:, k]
        i = int(np.argmax(power))
        fine_power = fine_hann["term_energy_per_source_bin"][:, k]
        j = int(np.argmax(fine_power))
        fine_delay = float(fine_hann["delay_s"][j])
        term_peaks.append({"term": k, "delay_s": float(main_hann["delay_s"][i]),
                           "energy_per_source_bin": float(power[i]),
                           "fine_delay_s": fine_delay,
                           "fine_energy_per_source_bin": float(fine_power[j]),
                           "fine_peak_outside_coarse_period": bool(fine_delay >= 1/625.)})
    summary = {"status": status, "backend": BACKEND, "lower_backend": "planar_wkb",
               "actual_frequency_count": N_FINE, "frequency_min_hz": float(expected_fine[0]),
               "frequency_max_hz": float(expected_fine[-1]), "coarse_frequency_count": N_FINE//2,
               "delay_bin_s": 1/(128*625.),
               "reference_delay_s": {"coarse": 1/(2*625.), "fine": 1/(2*DF_FINE_HZ)},
               "coherent_source": ["1/sqrt(2)", "i/sqrt(2)"],
               "hann_main_arrival_s": float(main_hann["delay_s"][peak_index]),
               "hann_main_energy_per_source_bin": float(main_hann["total_energy_per_source_bin"][peak_index]),
               "feedback_term_peaks": term_peaks, "angular_peak_comparison": peaks,
               "half_frequency_step_comparison": half, "actual_AH_center_anchor": ah,
               "fullwave_refinement": refined,
               "lower_internal_reflection": "not included; center-case bidirectional comparison is separate",
               "scope": "one-way, static planar Chapman snapshot; no joint time-frequency Doppler or ground antenna"}
    files = list(ASSETS.glob("frequency_???.npz"))
    mtime_span = max(p.stat().st_mtime for p in files)-min(p.stat().st_mtime for p in files)
    manifest = {"command": "python -B -m ray_wave_oneway --case wideband-delay",
                "background_backend": BACKEND, "lower_backend": "planar_wkb",
                "lower_internal_reflection": "omitted; not a full-path bidirectional Maxwell solver",
                "parameters": asdict(case_profile()[0]), "profile_metadata": case_profile()[1].get_metadata(),
                "frequency_origin_hz": 10e6, "frequency_grid": "f0+312.5*[-128,...,127] Hz",
                "coarse_grid": "every second actual fine frequency; f0+625*[-64,...,63] Hz",
                "frequency_interpolation": False, "actual_frequency_count": N_FINE,
                "actual_grid5_count": N_FINE, "actual_grid3_count": N_FINE//2,
                "background_fullwave_step_m": FULLWAVE_STEP_M, "lower_overlap_samples": 3,
                "lower_quadrature_order": 2, "source_and_receiver": "fixed center-frequency physical E/H templates at fixed planes",
                "time_convention": "exp(-i omega t); positive delay response exp(+i 2 pi (f-f0) tau)",
                "pulse_transform": "ifftshift frequency, FFT/N, fftshift delay; complex envelope carrier f0",
                "reference_delay_s": {"coarse": 1/(2*625.), "fine": 1/(2*DF_FINE_HZ)},
                "reference_delay_reason": "half each delay period, to represent nonnegative delays",
                "normalization": "each bin energy divided by mean(window**2 * c^H P_source(f) c)",
                "window_definitions": {"rectangular": "1", "hann": "0.5-0.5*cos(2*pi*n/N), periodic"},
                "frequency_spacing_hz": {"coarse": 625., "fine": 312.5},
                "delay_bin_s": 1/(128*625.), "delay_period_s": {"coarse": 1/625., "fine": 1/312.5},
                "window_first_zero_delay_s": {"rectangular": 1/80000., "hann": 2/80000.},
                "runtime": {"OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                            "asset_generation": assets_stats, "solution_generation": solution_stats,
                            "sum_per_frequency_asset_worker_wall_seconds": sum(asset_wall),
                            "frequency_asset_file_mtime_span_seconds": mtime_span,
                            "current_run_wall_seconds_before_manifest": time.perf_counter()-started},
                "arrays": sorted(data)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    (OUT / "validation.json").write_text(json.dumps({"status": status, "metrics": metrics}, indent=2,
                                                     allow_nan=False), encoding="utf-8")
    print(f"wideband delay: {status}; results {OUT}", flush=True)
    return status == "PASS"
