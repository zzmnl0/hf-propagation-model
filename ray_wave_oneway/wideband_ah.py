"""Controlled planar AH-Hamiltonian / local-Maxwell wideband hybrid."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
import os
import time

import numpy as np

from models.ray_tracer_ah_3d_ecef import COORDINATE_MODEL
from .doppler_static import _ordered_state, case_profile, load_static5
from .local_wave import MediumSnapshot, modal_ports
from .layered_reflection import layered_reflection_operator
from .nonlinear_background import _models, _rephase_error, _window
from .reflection_transport import transport_to_match
from .stratified_upper import stratified_upper_transport
from .wideband import (COHERENT_SOURCE, N_TERMS, _dft_selfcheck, _grid_solution,
                       _half_step_comparison, _metric, _peak_comparison, _products,
                       _read_solution_valid as _reference_solution_valid,
                       _relative_frequency_error)
from .wideband_assets import (ASSETS as REFERENCE_ASSETS, DF_FINE_HZ, N_FINE, WORKERS,
                              _read_valid as reference_valid, _signature)
from .wideband import SOLUTIONS as REFERENCE_SOLUTIONS
from .wideband_ah_assets import (BUFFER_KM, MATCH_GAP_KM, OUT, TURN_ASSETS, TURN_STEP_M,
                                 build_turn_assets, turn_signature, turn_valid)


SOLUTIONS = OUT / "hybrid_solutions"
BACKEND = "planar_ah_hamiltonian_local_maxwell"
UPPER_SAMPLES = 201
UPPER_GAUSS_ORDER = 4


def _solution_signature(case, profile):
    return (turn_signature(case, profile) +
            f":upper_v1_samples{UPPER_SAMPLES}_gauss{UPPER_GAUSS_ORDER}_planar_wkb")


def _solution_valid(path, index, signature):
    try:
        with np.load(path, allow_pickle=False) as item:
            return bool(str(item["signature"]) == signature and int(item["index"]) == index
                        and np.all(np.isfinite(item["grid5_J"]))
                        and np.all(np.isfinite(item["grid5_R"]))
                        and (index % 2 or np.all(np.isfinite(item["grid3_J"]))))
    except (OSError, KeyError, ValueError, EOFError):
        return False


def _matched_ports(case, profile, frequency, height, ku, kv, turn, index):
    snapshot = MediumSnapshot(frequency, 0., np.array([6371., 0., 0.]),
                              profile.ne_at_offset(float(height)),
                              np.array([0., 0., case.magnetic_field_v_T]), 0.,
                              case.plasma_coefficient, 6371., COORDINATE_MODEL, .02)
    ports = modal_ports(snapshot, np.eye(3), ku, kv)
    for direction in ("forward", "backward"):
        state, wavevector = _ordered_state(getattr(ports, direction))
        np.testing.assert_allclose(state, turn[direction+"_state"][index], rtol=0, atol=1e-10)
        np.testing.assert_allclose(wavevector, turn[direction+"_k"][index], rtol=0, atol=1e-12)
    return ports


def _solve_frequency(index):
    case, profile = case_profile()
    if not reference_valid(REFERENCE_ASSETS / f"frequency_{index:03d}.npz", index,
                           _signature(case, profile)):
        raise ValueError(f"S4h frequency asset {index} is invalid")
    if not turn_valid(TURN_ASSETS / f"turn_{index:03d}.npz", index, turn_signature(case, profile)):
        raise ValueError(f"S4i turn asset {index} is invalid")
    if not _reference_solution_valid(REFERENCE_SOLUTIONS / f"solution_{index:03d}.npz", index,
                                     _signature(case, profile)):
        raise ValueError(f"S4h lower/feedback asset {index} is invalid")
    with np.load(REFERENCE_ASSETS / f"frequency_{index:03d}.npz", allow_pickle=False) as item:
        asset = {key: item[key].copy() for key in item.files}
    with np.load(TURN_ASSETS / f"turn_{index:03d}.npz", allow_pickle=False) as item:
        turn = {key: item[key].copy() for key in item.files}
    with np.load(REFERENCE_SOLUTIONS / f"solution_{index:03d}.npz", allow_pickle=False) as item:
        reference = {key: item[key].copy() for key in item.files}
    frequency = float(asset["frequency_hz"])
    if frequency != float(turn["frequency_hz"]) or frequency != float(reference["frequency_hz"]):
        raise ValueError("AH hybrid inputs have different physical frequencies")
    started = time.perf_counter()
    model = _models(case, frequency, profile)["O"]
    window, _ = _window(case, model, 5, case.entrance, case.thickness_m)
    if (not np.array_equal(window["indices"], turn["indices"])
            or not np.array_equal(window["tangent_k_rad_m"], turn["kt_rad_m"])):
        raise ValueError("AH hybrid inputs have different angular bins")
    R = np.zeros((50, 50), complex)
    up, down = np.zeros((25, 2, 2), complex), np.zeros((25, 2, 2), complex)
    error, upper_unitarity, root_gap, assignment_error = (np.zeros(25) for _ in range(4))
    for i, (slab, kt, height) in enumerate(zip(window["slabs"], turn["kt_rad_m"], turn["match_height_km"])):
        match_ports = _matched_ports(case, profile, frequency, height, *kt, turn, i)
        result = stratified_upper_transport(
            case, frequency, *kt, height, slab.right_ports, match_ports,
            model=model, overlap_samples=UPPER_SAMPLES, quadrature_order=UPPER_GAUSS_ORDER)
        up[i], down[i] = result["T_up"], result["T_down"]
        sl = slice(2*i, 2*i+2)
        R[sl, sl] = down[i] @ turn["R_turn"][i] @ up[i]
        error[i] = np.linalg.norm(R[sl, sl]-asset["grid5_R"][sl, sl], 2)
        upper_unitarity[i] = result["meta"]["unitarity_residual"]
        root_gap[i] = result["meta"]["min_quadrature_root_gap_rad_m"]
        assignment_error[i] = result["meta"]["max_quadrature_assignment_error_rad_m"]
    if np.max(upper_unitarity) > 1e-8:
        raise ValueError("AH upper transport power normalization failed")
    data = {"signature": np.array(_solution_signature(case, profile)), "index": np.array(index),
            "frequency_hz": np.array(frequency), "grid5_R": R, "grid5_T_up": up,
            "grid5_T_down": down, "grid5_R_vs_fullwave_block_error": error,
            "grid5_upper_unitarity": upper_unitarity, "grid5_min_root_gap": root_gap,
            "grid5_max_assignment_error": assignment_error}
    asset["grid5_R"] = R
    for key, value in _grid_solution(asset, 5, reference["grid5_T_lower"]).items():
        data["grid5_"+key] = value
    if index % 2 == 0:
        R3 = np.zeros((18, 18), complex)
        lookup = {tuple(q): i for i, q in enumerate(asset["grid5_indices"])}
        for j, q in enumerate(asset["grid3_indices"]):
            i = lookup[tuple(q)]
            R3[2*j:2*j+2, 2*j:2*j+2] = R[2*i:2*i+2, 2*i:2*i+2]
        asset["grid3_R"] = R3
        data["grid3_R"] = R3
        for key, value in _grid_solution(asset, 3, reference["grid3_T_lower"]).items():
            data["grid3_"+key] = value
    data["solve_wall_seconds"] = np.array(time.perf_counter()-started)
    target = SOLUTIONS / f"solution_{index:03d}.npz"
    temp = target.with_name(f"{target.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(temp, **data)
    os.replace(temp, target)
    return index, float(np.max(error)), float(data["solve_wall_seconds"])


def build_hybrid_solutions(workers=WORKERS, *, only_ready=False):
    SOLUTIONS.mkdir(parents=True, exist_ok=True)
    case, profile = case_profile()
    signature = _solution_signature(case, profile)
    pending = [i for i in range(N_FINE)
               if not _solution_valid(SOLUTIONS / f"solution_{i:03d}.npz", i, signature)]
    if only_ready:
        pending = [i for i in pending if turn_valid(TURN_ASSETS / f"turn_{i:03d}.npz", i,
                                                      turn_signature(case, profile))]
    start = time.perf_counter()
    print(f"S4i AH hybrid: {len(pending)} physical frequencies to compute with {workers} workers", flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_solve_frequency, i) for i in pending]
            for done, future in enumerate(as_completed(futures), 1):
                index, error, seconds = future.result()
                if done == 1 or done % 16 == 0 or done == len(pending) or error > 2e-3:
                    print(f"  {done}/{len(pending)} AH hybrid frequencies complete; index={index} "
                          f"max R-vs-full={error:.6g} worker={seconds:.2f}s", flush=True)
    return {"new_count": len(pending), "workers": workers,
            "wall_seconds": time.perf_counter()-start}


def _context(index):
    case, profile = case_profile()
    with np.load(REFERENCE_ASSETS / f"frequency_{index:03d}.npz", allow_pickle=False) as item:
        asset = {key: item[key].copy() for key in item.files}
    with np.load(TURN_ASSETS / f"turn_{index:03d}.npz", allow_pickle=False) as item:
        turn = {key: item[key].copy() for key in item.files}
    with np.load(SOLUTIONS / f"solution_{index:03d}.npz", allow_pickle=False) as item:
        solution = {key: item[key].copy() for key in item.files}
    models = _models(case, float(asset["frequency_hz"]), profile)
    window, _ = _window(case, models["O"], 5, case.entrance, case.thickness_m)
    return case, profile, asset, turn, solution, models, window


def _actual_ah_anchor(spec):
    index, qu, qv = spec
    case, profile, asset, turn, solution, models, window = _context(index)
    frequency = float(asset["frequency_hz"])
    i = int(np.flatnonzero(np.all(window["indices"] == [qu, qv], axis=1))[0])
    kt, height = turn["kt_rad_m"][i], float(turn["match_height_km"][i])
    match = _matched_ports(case, profile, frequency, height, *kt, turn, i)
    started = time.perf_counter()
    actual = transport_to_match(case, frequency, *kt, height, window["slabs"][i].right_ports,
                                match, overlap_samples=UPPER_SAMPLES, max_step_km=.25, models=models)
    up_error = float(np.linalg.norm(solution["grid5_T_up"][i]-actual["T_up"], 2))
    down_error = float(np.linalg.norm(solution["grid5_T_down"][i]-actual["T_down"], 2))
    reflection = actual["T_down"] @ turn["R_turn"][i] @ actual["T_up"]
    block = solution["grid5_R"][2*i:2*i+2, 2*i:2*i+2]
    row = {"index": index, "frequency_hz": frequency, "q": [qu, qv],
           "actual_AH_max_step_km": .25, "overlap_samples": UPPER_SAMPLES,
           "up_absolute_error": up_error, "down_absolute_error": down_error,
           "reflection_block_absolute_error": float(np.linalg.norm(block-reflection, 2)),
           "AH_dispersion_residual": float(actual["max_dispersion_residual"]),
           "AH_endpoint_k_relative_error": float(actual["max_endpoint_k_relative_error"]),
           "wall_seconds": time.perf_counter()-started}
    name = f"anchor_{index:03d}_{qu:+d}_{qv:+d}.npz"
    np.savez_compressed(OUT / name, frequency_hz=frequency, q=[qu, qv],
                        AH_T_up=actual["T_up"], AH_T_down=actual["T_down"],
                        AH_hybrid_R=reflection, batch_T_up=solution["grid5_T_up"][i],
                        batch_T_down=solution["grid5_T_down"][i], batch_hybrid_R=block)
    return row


def _turn_refinement(index):
    case, profile, asset, turn, solution, models, window = _context(index)
    frequency = float(asset["frequency_hz"])
    rows = []
    for q in ((0, 0), (0, 1), (2, 2)):
        i = int(np.flatnonzero(np.all(window["indices"] == q, axis=1))[0])
        fine = layered_reflection_operator(
            frequency, *turn["kt_rad_m"][i], None, None, case.magnetic_field_v_T,
            case.plasma_coefficient, match_gap_km=MATCH_GAP_KM,
            evanescent_buffer_km=BUFFER_KM, step_m=5., ne_profile=profile)
        error = float(np.linalg.norm(fine["R"]-turn["R_turn"][i], 2))
        rows.append({"index": index, "frequency_hz": frequency, "q": q,
                     "turn_10m_vs_5m_absolute": error})
    return rows


def _upper_refinement_center():
    case, profile, asset, turn, solution, models, window = _context(N_FINE//2)
    f = float(asset["frequency_hz"])
    rows = []
    for i, (q, slab, kt, height) in enumerate(zip(window["indices"], window["slabs"],
                                                  turn["kt_rad_m"], turn["match_height_km"])):
        match = _matched_ports(case, profile, f, height, *kt, turn, i)
        cached_up, cached_down = solution["grid5_T_up"][i], solution["grid5_T_down"][i]
        base = cached_down @ turn["R_turn"][i] @ cached_up
        row = {"q": q.tolist()}
        for count in (101, 401):
            comparison = stratified_upper_transport(case, f, *kt, height, slab.right_ports, match,
                                                     model=models["O"], overlap_samples=count,
                                                     quadrature_order=UPPER_GAUSS_ORDER)
            other = comparison["T_down"] @ turn["R_turn"][i] @ comparison["T_up"]
            row[f"upper_{count}_vs_201_up"] = float(np.linalg.norm(comparison["T_up"]-cached_up, 2))
            row[f"upper_{count}_vs_201_down"] = float(np.linalg.norm(comparison["T_down"]-cached_down, 2))
            row[f"upper_{count}_vs_201_R"] = float(np.linalg.norm(other-base, 2))
        if tuple(q) in ((0, 0), (0, 1), (2, 2), (-1, -1), (-1, 1)):
            comparison = stratified_upper_transport(case, f, *kt, height, slab.right_ports, match,
                                                     model=models["O"], overlap_samples=UPPER_SAMPLES,
                                                     quadrature_order=2)
            other = comparison["T_down"] @ turn["R_turn"][i] @ comparison["T_up"]
            row["gauss_2_vs_4_up"] = float(np.linalg.norm(comparison["T_up"]-cached_up, 2))
            row["gauss_2_vs_4_down"] = float(np.linalg.norm(comparison["T_down"]-cached_down, 2))
            row["gauss_2_vs_4_R"] = float(np.linalg.norm(other-base, 2))
        rows.append(row)
    return rows


def physical_checks():
    print("S4i actual ECEF AH anchors, turn refinement and upper sampling checks", flush=True)
    anchors = [(i, *q) for i in (0, N_FINE//2, N_FINE-1) for q in ((0, 0), (0, 1), (2, 2))]
    anchors.extend([(N_FINE//2, -1, -1), (N_FINE//2, -1, 1)])
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(_actual_ah_anchor, spec) for spec in anchors]
        future_refinement = [pool.submit(_turn_refinement, i) for i in (0, N_FINE//2, N_FINE-1)]
        future_upper = pool.submit(_upper_refinement_center)
        anchor_rows = [future.result() for future in futures]
        turn_rows = [row for future in future_refinement for row in future.result()]
        upper_rows = future_upper.result()
    return {"actual_ECEF_AH_anchors": anchor_rows, "turn_refinement": turn_rows,
            "upper_center_refinement": upper_rows}


def _stack(size, indices):
    keys = ("J", "J0", "P_source", "P_source0", "P_transmitted", "T_lower",
            "feedback", "terms", "remainder", "remainder_bound", "remainder_actual",
            "feedback_spectral_radius", "feedback_residual", "power_matrix_residual",
            "background_power_matrix_residual", "source_min_eigenvalue", "R")
    data = {key: [] for key in keys}
    data["frequency_hz"] = []
    if size == 5:
        for key in ("T_up", "T_down", "R_vs_fullwave_block_error", "upper_unitarity",
                    "min_root_gap", "max_assignment_error"):
            data[key] = []
    for index in indices:
        with np.load(SOLUTIONS / f"solution_{index:03d}.npz", allow_pickle=False) as item:
            data["frequency_hz"].append(float(item["frequency_hz"]))
            for key in data:
                if key != "frequency_hz":
                    data[key].append(item[f"grid{size}_"+key].copy())
    return {key: np.asarray(values) for key, values in data.items()}


def _fullwave_reference():
    path = REFERENCE_SOLUTIONS.parent / "observables.npz"
    manifest = json.loads((REFERENCE_SOLUTIONS.parent / "manifest.json").read_text(encoding="utf-8"))
    status = json.loads((REFERENCE_SOLUTIONS.parent / "validation.json").read_text(encoding="utf-8"))
    if manifest["background_backend"] != "stratified_fullwave" or status["status"] != "PASS":
        raise ValueError("fullwave reference does not identify an accepted S4h result")
    keys = ("frequency_hz", "J", "J0", "P_source", "terms", "remainder")
    with np.load(path, allow_pickle=False) as item:
        fine = {key: item["grid5_fine_"+key].copy() for key in keys}
        three = {key: item["grid3_coarse_"+key].copy() for key in keys}
    coarse = {key: value[::2] for key, value in fine.items()}
    return fine, coarse, three, str(path)


def _reference_comparisons(products, reference_products):
    rows = []
    for grid in ("grid5_fine", "grid5_coarse"):
        for window in ("rectangular", "hann"):
            p, q = products[(grid, window)], reference_products[(grid, window)]
            actual = p["total_pulse"]/np.sqrt(float(p["weighted_source_power_mean_W"]))
            baseline = q["total_pulse"]/np.sqrt(float(q["weighted_source_power_mean_W"]))
            relative = float(np.linalg.norm(actual-baseline)/max(np.linalg.norm(baseline), 1e-30))
            actual_main = float(p["delay_s"][np.argmax(p["total_energy_per_source_bin"])])
            reference_main = float(q["delay_s"][np.argmax(q["total_energy_per_source_bin"])])
            actual_echo = float(p["delay_s"][np.argmax(p["term_energy_per_source_bin"][:, 1])])
            reference_echo = float(q["delay_s"][np.argmax(q["term_energy_per_source_bin"][:, 1])])
            rows.append({"grid": grid, "window": window, "normalized_pulse_L2_relative": relative,
                         "AH_main_delay_s": actual_main, "fullwave_main_delay_s": reference_main,
                         "AH_first_feedback_delay_s": actual_echo,
                         "fullwave_first_feedback_delay_s": reference_echo})
    return rows


def _reference_and_phase_checks(fine):
    error_rx = []
    rephase_window, rephase_match = [], []
    for index in range(N_FINE):
        with np.load(REFERENCE_ASSETS / f"frequency_{index:03d}.npz", allow_pickle=False) as item:
            U = item["grid5_U"]
            with np.load(REFERENCE_SOLUTIONS / f"solution_{index:03d}.npz", allow_pickle=False) as ref:
                error_rx.append(float(np.linalg.norm(fine["J"][index]-ref["grid5_J"], 2)/
                                      max(np.linalg.norm(U, 2), 1e-30)))
    for index in (0, N_FINE//2, N_FINE-1):
        case, profile, asset, turn, solution, models, window = _context(index)
        rephase_window.append(_rephase_error(asset["grid5_S"], solution["grid5_R"],
                                             asset["grid5_U"], asset["grid5_V"],
                                             solution["grid5_T_lower"], solution["grid5_J"]))
        i = int(np.flatnonzero(np.all(window["indices"] == [0, 1], axis=1))[0])
        up, down, R = solution["grid5_T_up"][i], solution["grid5_T_down"][i], turn["R_turn"][i]
        df = np.diag(np.exp(1j*np.array([.31, -.73])))
        db = np.diag(np.exp(1j*np.array([-.27, .44])))
        transformed = (down @ db) @ (db.conj().T @ R @ df) @ (df.conj().T @ up)
        rephase_match.append(float(np.linalg.norm(transformed-down @ R @ up, 2)))
    return {"Jones_vs_fullwave_per_source_amplitude_max": max(error_rx),
            "window_port_rephase_max": max(rephase_window),
            "turn_match_rephase_max": max(rephase_match)}


def run_wideband_ah():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    turn_stats = build_turn_assets()
    solution_stats = build_hybrid_solutions()
    checks = physical_checks()
    fine = _stack(5, range(N_FINE))
    coarse = {key: value[::2] for key, value in fine.items()}
    three = _stack(3, range(0, N_FINE, 2))
    full_fine, full_coarse, full_three, full_path = _fullwave_reference()
    expected = 10e6+DF_FINE_HZ*(np.arange(N_FINE)-N_FINE//2)
    np.testing.assert_array_equal(fine["frequency_hz"], expected)
    np.testing.assert_array_equal(three["frequency_hz"], expected[::2])
    np.testing.assert_array_equal(full_fine["frequency_hz"], expected)
    products = {(grid, window): _products(series, window)
                for grid, series in (("grid5_fine", fine), ("grid5_coarse", coarse), ("grid3_coarse", three))
                for window in ("rectangular", "hann")}
    references = {(grid, window): _products(series, window)
                  for grid, series in (("grid5_fine", full_fine), ("grid5_coarse", full_coarse),
                                       ("grid3_coarse", full_three))
                  for window in ("rectangular", "hann")}
    comparisons = _reference_comparisons(products, references)
    phase = _reference_and_phase_checks(fine)
    ah_rows, turn_rows, upper_rows = (checks[key] for key in
                                     ("actual_ECEF_AH_anchors", "turn_refinement", "upper_center_refinement"))
    max_ah = max(max(row["up_absolute_error"], row["down_absolute_error"]) for row in ah_rows)
    peaks = {window: _peak_comparison(products[("grid3_coarse", window)],
                                      products[("grid5_coarse", window)])
             for window in ("rectangular", "hann")}
    half = {window: _half_step_comparison(products[("grid5_coarse", window)],
                                          products[("grid5_fine", window)])
            for window in ("rectangular", "hann")}
    dft = _dft_selfcheck()
    metric = {
        "all_frequency_Rhyb_vs_fullwave_max_block": _metric(np.max(fine["R_vs_fullwave_block_error"]), 2e-3),
        "all_frequency_Jones_vs_fullwave_per_source": _metric(phase["Jones_vs_fullwave_per_source_amplitude_max"], 2e-3),
        "actual_ECEF_AH_upper_transport_anchor": _metric(max_ah, 1e-4),
        "actual_ECEF_AH_dispersion": _metric(max(row["AH_dispersion_residual"] for row in ah_rows), 1e-8),
        "turn_10m_vs_5m_blocks": _metric(max(row["turn_10m_vs_5m_absolute"] for row in turn_rows), 1e-5),
        "upper_201_vs_401_reflection_blocks": _metric(max(row["upper_401_vs_201_R"] for row in upper_rows), 1e-4),
        "upper_gauss2_vs4_reflection_blocks": _metric(max(row.get("gauss_2_vs_4_R", 0.) for row in upper_rows), 1e-4),
        "upper_transport_unitarity": _metric(np.max(fine["upper_unitarity"]), 1e-8),
        "source_power_matrix_residual": _metric(max(np.max(fine["power_matrix_residual"]), np.max(three["power_matrix_residual"])), 1e-8),
        "background_power_matrix_residual": _metric(max(np.max(fine["background_power_matrix_residual"]), np.max(three["background_power_matrix_residual"])), 1e-8),
        "negative_source_power_eigenvalue": _metric(max(0., -float(min(np.min(fine["source_min_eigenvalue"]), np.min(three["source_min_eigenvalue"])))), 1e-10),
        "feedback_residual": _metric(max(np.max(fine["feedback_residual"]), np.max(three["feedback_residual"])), 1e-8),
        "neumann_spectral_radius": _metric(max(np.max(fine["feedback_spectral_radius"]), np.max(three["feedback_spectral_radius"])), 1.-1e-12),
        "neumann_remainder_bound_violation": _metric(max(0., float(np.max(fine["remainder_actual"]-fine["remainder_bound"])), float(np.max(three["remainder_actual"]-three["remainder_bound"]))), 1e-12),
        "window_port_rephase_error": _metric(phase["window_port_rephase_max"], 1e-9),
        "turn_port_rephase_error": _metric(phase["turn_match_rephase_max"], 1e-9),
        "source_normalized_pulse_vs_fullwave_L2": _metric(max(row["normalized_pulse_L2_relative"] for row in comparisons), 2e-3),
        "main_peak_vs_fullwave_delay_s": _metric(max(abs(row["AH_main_delay_s"]-row["fullwave_main_delay_s"]) for row in comparisons), 1/(128*625.)+1e-14),
        "first_feedback_peak_vs_fullwave_delay_s": _metric(max(abs(row["AH_first_feedback_delay_s"]-row["fullwave_first_feedback_delay_s"]) for row in comparisons), 1/(128*625.)+1e-14),
        "angular_3_to_5_Jones": _metric(_relative_frequency_error(three["J"], coarse["J"]), 2e-3),
        "rectangular_reportable_peak_3_to_5": _metric(peaks["rectangular"]["max_relative"], .1),
        "hann_reportable_peak_3_to_5": _metric(peaks["hann"]["max_relative"], .1),
        "hann_outside_coarse_period": _metric(half["hann"]["outside_coarse_period_fraction"], 1e-6),
        "rectangular_complex_folding": _metric(half["rectangular"]["folded_complex_field_max_absolute_difference"], 1e-10),
        "hann_complex_folding": _metric(half["hann"]["folded_complex_field_max_absolute_difference"], 1e-10),
        "delay_DFT": _metric(dft["dft_error"], 1e-10),
        "positive_delay_sign": _metric(dft["signed_delay_error_s"], 1e-14),
        "parseval_relative": _metric(max(float(p["parseval_relative"]) for p in products.values()), 1e-10),
        "neumann_pulse_reconstruction": _metric(max(float(p["pulse_reconstruction_absolute"]) for p in products.values()), 1e-10),
    }
    status = "PASS" if all(row["pass"] for row in metric.values()) else "FAIL"
    data = {"coherent_source_vector": COHERENT_SOURCE, "frequency_origin_hz": np.array(10e6)}
    for name, series in (("grid5_fine", fine), ("grid5_coarse", coarse), ("grid3_coarse", three)):
        for key, value in series.items():
            data[name+"_"+key] = value
        data[name+"_DeltaJ"] = series["J"]-series["J0"]
    for name, series in (("fullwave_grid5_fine", full_fine), ("fullwave_grid5_coarse", full_coarse)):
        for key, value in series.items():
            data[name+"_"+key] = value
    for (grid, window), product in products.items():
        for key, value in product.items():
            data[grid+"_"+window+"_"+key] = value
        if grid.startswith("grid5_"):
            data["fullwave_"+grid+"_"+window+"_total_pulse"] = references[(grid, window)]["total_pulse"]
    np.savez_compressed(OUT / "observables.npz", **data)
    worst = np.unravel_index(np.argmax(fine["R_vs_fullwave_block_error"]),
                             fine["R_vs_fullwave_block_error"].shape)
    with np.load(TURN_ASSETS / f"turn_{worst[0]:03d}.npz", allow_pickle=False) as item:
        worst_q = item["indices"][worst[1]].tolist()
    summary = {"status": status, "background_backend": BACKEND, "lower_backend": "planar_wkb",
               "actual_frequency_count": N_FINE, "formal_upper_samples": UPPER_SAMPLES,
               "formal_upper_gauss_order": UPPER_GAUSS_ORDER, "turn_gap_km": MATCH_GAP_KM,
               "turn_step_m": TURN_STEP_M, "fullwave_reference": full_path,
               "worst_R_vs_fullwave": {"index": int(worst[0]), "frequency_hz": float(expected[worst[0]]),
                                         "q": worst_q,
                                         "absolute": float(fine["R_vs_fullwave_block_error"][worst])},
               "reference_comparisons": comparisons, "AH_actual_ECEF_anchor_results": ah_rows,
               "turn_refinement": turn_rows, "upper_center_refinement": upper_rows,
               "phase_checks": phase, "angular_peak_comparison": peaks,
               "half_frequency_step_comparison": half,
               "scope": "controlled planar Hamiltonian phase transport and local Maxwell turn; actual ECEF AH only at anchors",
               "lower_internal_reflection": "not included; planar WKB as accepted in S4h"}
    turn_files = list(TURN_ASSETS.glob("turn_???.npz"))
    solve_files = list(SOLUTIONS.glob("solution_???.npz"))
    turn_walls, solve_walls = [], []
    for path in turn_files:
        with np.load(path, allow_pickle=False) as item:
            turn_walls.append(float(item["worker_wall_seconds"]))
    for path in solve_files:
        with np.load(path, allow_pickle=False) as item:
            solve_walls.append(float(item["solve_wall_seconds"]))
    manifest = {"command": "python -B -m ray_wave_oneway --case wideband-ah",
                "background_backend": BACKEND, "upper_backend": "planar AH dispersion and Hamiltonian action with O/X overlap",
                "actual_ECEF_AH": "only explicit anchor calculations; 201 overlap samples and 0.25 km maximum ray step",
                "lower_backend": "planar_wkb", "lower_internal_reflection": "not included",
                "physical_frequency_count": N_FINE, "coarse_count": N_FINE//2,
                "frequency_interpolation": False, "formal_upper_overlap_samples": UPPER_SAMPLES,
                "formal_upper_quadrature_order": UPPER_GAUSS_ORDER, "turn_match_gap_km": MATCH_GAP_KM,
                "turn_max_step_m": TURN_STEP_M, "window_and_lower_source": str(REFERENCE_ASSETS.parent),
                "fullwave_reference": full_path, "parameters": asdict(case_profile()[0]),
                "profile_metadata": case_profile()[1].get_metadata(),
                "time_convention": "exp(-i omega t), positive delay exp(+i 2 pi (f-f0) tau)",
                "pulse_transform": "frequency ifftshift, FFT/N, delay fftshift; f0 complex envelope",
                "reference_delay_s": {"coarse": 1/(2*625.), "fine": 1/(2*DF_FINE_HZ)},
                "normalization": "each delay-bin energy divided by mean(w**2 * c^H P_source(f) c)",
                "runtime": {"OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                            "turn_generation": turn_stats, "hybrid_generation": solution_stats,
                            "turn_worker_wall_seconds_sum": sum(turn_walls),
                            "hybrid_worker_wall_seconds_sum": sum(solve_walls),
                            "turn_file_mtime_span_seconds": max(p.stat().st_mtime for p in turn_files)-min(p.stat().st_mtime for p in turn_files),
                            "solution_file_mtime_span_seconds": max(p.stat().st_mtime for p in solve_files)-min(p.stat().st_mtime for p in solve_files),
                            "current_run_wall_seconds_before_manifest": time.perf_counter()-started},
                "arrays": sorted(data)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    (OUT / "validation.json").write_text(json.dumps({"status": status, "metrics": metric}, indent=2,
                                                     allow_nan=False), encoding="utf-8")
    print(f"AH wideband delay: {status}; results {OUT}", flush=True)
    return status == "PASS"
