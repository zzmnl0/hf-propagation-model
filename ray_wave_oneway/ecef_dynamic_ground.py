"""Actual translating ECEF body on the accepted one-way ground link.

Every local result is a fresh Maxwell S/S0 calculation at its body position.
The AH/source/RX background stays fixed and uses the accepted S4s caches.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np

from .ecef_wideband_ground import (OUT as STATIC_OUT, fixed_contract,
                                   run_frequency, run_local_maxwell)

OUT = Path(__file__).resolve().parents[1]/"output2/ray_wave_oneway/s4/s4t_delay_doppler"
FORMAT = "s4t-ecef-frozen-gaussian-v1"
F0_HZ = 8_000_000.
BANDWIDTH_HZ = 16_000.
PERIOD_S = 40.
VELOCITY_M_S = 60.
PILOT_HZ = (7_992_000, 7_996_000, 8_000_000, 8_004_000, 8_008_000)
PILOT_TIMES_S = (-20., -10., 0., 10., 20.)


def _z(value):
    return complex(*value)


def moving_body(time_s, velocity_m_s=VELOCITY_M_S):
    """Frozen-axis transverse translation; time is the window snapshot time."""
    reference = fixed_contract()["body"]
    body = dict(reference)
    body["center_ecef_km"] = (reference["center_ecef_km"] +
                               velocity_m_s*time_s*reference["perpendicular_ecef"]/1000.)
    return body


def _point_path(hz, time_s, grid, slices, scenario):
    millis = int(round(1000.*time_s))
    return OUT/"points"/scenario/f"f{int(hz)}_t{millis:+07d}_g{grid}_s{slices}.json"


def _point(hz, time_s, grid, slices, *, scenario="nominal", velocity_m_s=VELOCITY_M_S,
           strength=.05, source_factor=1.+0j):
    """Recompute actual and local responses and persist only small records."""
    path = _point_path(hz, time_s, grid, slices, scenario)
    expected = {"format": FORMAT, "frequency_hz": int(hz), "slow_time_s": float(time_s),
                "grid": int(grid), "slices": int(slices), "velocity_m_s": float(velocity_m_s),
                "strength": float(strength), "source_factor": [float(complex(source_factor).real),
                                                                    float(complex(source_factor).imag)]}
    if path.exists():
        stored = json.loads(path.read_text(encoding="utf-8"))
        if all(stored.get(k) == v for k, v in expected.items()):
            return stored
    start = time.perf_counter()
    body = moving_body(time_s, velocity_m_s)
    actual = run_frequency(hz/1.e6, grid=grid, slices=slices, strength=strength,
                           source_factor=source_factor, fixed_body=body, write_result=False)
    local = run_local_maxwell(hz/1.e6, grid=grid, slices=slices, strength=strength,
                              source_factor=source_factor, fixed_body=body, write_result=False)
    data = dict(expected, body_center_ecef_km=body["center_ecef_km"].tolist(),
                actual=actual, local=local, elapsed_s=time.perf_counter()-start)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)
    print(f"S4t point f={hz} Hz t={time_s:+.3f}s g={grid}x{slices} "
          f"completed in {data['elapsed_s']:.2f}s", flush=True)
    return data


def _metric(value, truth, source_amp=1.):
    error = abs(value-truth)/source_amp
    low = bool(abs(truth/source_amp)**2 < 1.e-8)
    relative = float(abs(value-truth)/abs(truth)) if abs(truth) else None
    return {"absolute_source_normalized": float(error), "relative": relative,
            "low_power": low, "pass": bool(error <= 5.e-6 if low else relative <= .05)}


def _calibration(anchor_points, tau):
    """Fit each slow-time's actual/locally calculated response on three anchors."""
    frequencies = np.array([7_992_000., 8_000_000., 8_008_000.])
    points = [anchor_points[int(f)] for f in frequencies]
    bg = np.array([_z(p["actual"]["H_bg"]) for p in points])
    delta = np.array([_z(p["actual"]["DeltaH"]) for p in points])
    local = np.array([_z(p["local"]["DeltaH_local"]) for p in points])
    source_amp = np.sqrt(points[1]["actual"]["source_net_port_power_W"])
    x = (frequencies-F0_HZ)/8000.
    phase = np.exp(-2j*np.pi*(frequencies-F0_HZ)*tau)
    bg_coeff = np.polynomial.polynomial.polyfit(x, bg*phase, 2)
    if np.all(delta == 0.) and np.all(local == 0.):
        method, delta_coeff = "zero", np.zeros(3, complex)
    elif np.min(abs(delta)/source_amp) < 1.e-4 or np.min(abs(local)/source_amp) < 1.e-4:
        method = "direct_low_power"
        delta_coeff = np.polynomial.polynomial.polyfit(x, delta*phase, 2)
    else:
        method = "local_ratio"
        delta_coeff = np.polynomial.polynomial.polyfit(x, delta*phase/local, 2)
    return {"bg_coeff": bg_coeff, "delta_coeff": delta_coeff,
            "delta_method": method, "tau": tau, "source_amp": source_amp}


def _predict(calibration, hz, local_delta):
    frequency = np.asarray(hz, float)
    x = (frequency-F0_HZ)/8000.
    carrier = np.exp(2j*np.pi*(frequency-F0_HZ)*calibration["tau"])
    bg = np.polynomial.polynomial.polyval(x, calibration["bg_coeff"])*carrier
    delta = np.polynomial.polynomial.polyval(x, calibration["delta_coeff"])*carrier
    if calibration["delta_method"] == "local_ratio":
        delta *= local_delta
    return bg, delta


def _run_jobs(jobs, workers=4):
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        pending = {executor.submit(_point, hz, t, grid, slices): (hz, t, grid, slices)
                   for hz, t, grid, slices in jobs}
        for future in as_completed(pending):
            results[pending[future]] = future.result()
    return results


def run_pilot(workers=4):
    """Five actual frequencies and five actual body positions at two window grids."""
    start = time.perf_counter()
    jobs = [(hz, t, grid, slices) for grid, slices in ((51, 5), (101, 9))
            for t in PILOT_TIMES_S for hz in PILOT_HZ]
    points = _run_jobs(jobs, workers)
    tau = json.loads((STATIC_OUT/"products_summary.json").read_text(encoding="utf-8"))["reference_delay_s"]
    comparisons, holdouts = [], []
    for t in PILOT_TIMES_S:
        for hz in PILOT_HZ:
            coarse, fine = points[(hz, t, 51, 5)], points[(hz, t, 101, 9)]
            tests = {key: _metric(_z(coarse["actual"][key]), _z(fine["actual"][key]))
                     for key in ("H_bg", "DeltaH", "H_total")}
            tests["DeltaH_local"] = _metric(_z(coarse["local"]["DeltaH_local"]),
                                            _z(fine["local"]["DeltaH_local"]))
            comparisons.append({"frequency_hz": hz, "slow_time_s": t, "metrics": tests,
                                "edge_body_max": fine["actual"]["window_edge_body_max"],
                                "edge_incident_relative_max": fine["actual"]["window_edge_incident_relative_max"]})
        for grid, slices in ((51, 5), (101, 9)):
            records = {hz: points[(hz, t, grid, slices)] for hz in PILOT_HZ}
            calibration = _calibration(records, tau)
            for hz in (7_996_000, 8_004_000):
                point = records[hz]
                bg, delta = _predict(calibration, hz, _z(point["local"]["DeltaH_local"]))
                tests = {"H_bg": _metric(bg, _z(point["actual"]["H_bg"])),
                         "DeltaH": _metric(delta, _z(point["actual"]["DeltaH"]))}
                holdouts.append({"frequency_hz": hz, "slow_time_s": t, "grid": grid,
                                 "slices": slices, "delta_method": calibration["delta_method"], "metrics": tests})
    all_grid = all(v["pass"] for row in comparisons for v in row["metrics"].values())
    all_holdout = all(v["pass"] for row in holdouts for v in row["metrics"].values())
    result = {"format": FORMAT, "frequency_hz": list(PILOT_HZ), "slow_time_s": list(PILOT_TIMES_S),
              "velocity_perpendicular_m_s": VELOCITY_M_S, "tau_ref_s": tau,
              "grid_comparisons": comparisons, "dynamic_held_out_checks": holdouts,
              "grid_pass": all_grid, "held_out_pass": all_holdout,
              "elapsed_s": time.perf_counter()-start, "workers": workers}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"pilot.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(f"S4t pilot grid={all_grid}, dynamic holdouts={all_holdout}, elapsed={result['elapsed_s']:.1f}s", flush=True)
    return result


def _local_point(hz, time_s, grid=51, slices=5, *, scenario="nominal",
                 velocity_m_s=VELOCITY_M_S, strength=.05, source_factor=1.+0j):
    """Evaluate only the moving local window when no actual AH anchor is needed."""
    pair_path = _point_path(hz, time_s, grid, slices, scenario)
    expected = {"format": FORMAT, "frequency_hz": int(hz), "slow_time_s": float(time_s),
                "grid": int(grid), "slices": int(slices), "velocity_m_s": float(velocity_m_s),
                "strength": float(strength), "source_factor": [float(complex(source_factor).real),
                                                                    float(complex(source_factor).imag)]}
    if pair_path.exists():
        pair = json.loads(pair_path.read_text(encoding="utf-8"))
        if all(pair.get(k) == v for k, v in expected.items()):
            return pair["local"]
    local_path = pair_path.with_name("local_"+pair_path.name)
    if local_path.exists():
        data = json.loads(local_path.read_text(encoding="utf-8"))
        if all(data.get(k) == v for k, v in expected.items()):
            return data["local"]
    body = moving_body(time_s, velocity_m_s)
    local = run_local_maxwell(hz/1.e6, grid=grid, slices=slices, strength=strength,
                              source_factor=source_factor, fixed_body=body, write_result=False)
    data = dict(expected, body_center_ecef_km=body["center_ecef_km"].tolist(), local=local)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = local_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(local_path)
    print(f"S4t local f={hz} Hz t={time_s:+.3f}s done", flush=True)
    return local


def _bulk_points(frequencies, times, workers):
    """Actual three-anchor and all other physical local solutions at each t."""
    anchor_hz = (7_992_000, 8_000_000, 8_008_000)
    actual = {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        pending = {executor.submit(_point, hz, float(t), 51, 5): (hz, float(t))
                   for t in times for hz in anchor_hz}
        for future in as_completed(pending):
            actual[pending[future]] = future.result()
    local = {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        pending = {executor.submit(_local_point, int(hz), float(t)): (int(hz), float(t))
                   for t in times for hz in frequencies if int(hz) not in anchor_hz}
        for future in as_completed(pending):
            local[pending[future]] = future.result()
    for t in times:
        for hz in anchor_hz:
            if hz in frequencies:
                local[(hz, float(t))] = actual[(hz, float(t))]["local"]
    return actual, local


def run_series(nf, nt, workers=4):
    """Run nested, non-periodic actual-body responses for one frequency/time grid."""
    from .ecef_dynamic_transform import products, verify_synthetic
    if nf not in (16, 32, 64) or nt not in (16, 32):
        raise ValueError("S4t supports 16/32 grids and the 64-frequency diagnostic")
    start = time.perf_counter()
    f = F0_HZ+(BANDWIDTH_HZ/nf)*np.arange(-nf//2, nf//2)
    t = -PERIOD_S/2.+(PERIOD_S/nt)*np.arange(nt)
    tau = json.loads((STATIC_OUT/"products_summary.json").read_text(encoding="utf-8"))["reference_delay_s"]
    actual, local = _bulk_points(f, t, workers)
    hbg, delta, local_values = (np.empty((nf, nt), complex) for _ in range(3))
    anchor_values = np.empty((3, nt), complex)
    methods = []
    for j, time_s in enumerate(t):
        anchor = {hz: actual[(hz, float(time_s))] for hz in (7_992_000, 8_000_000, 8_008_000)}
        calibrated = _calibration(anchor, tau)
        methods.append(calibrated["delta_method"])
        for ai, hz in enumerate((7_992_000, 8_000_000, 8_008_000)):
            anchor_values[ai, j] = _z(anchor[hz]["actual"]["DeltaH"])
        for i, hz in enumerate(f):
            local_values[i, j] = _z(local[(int(hz), float(time_s))]["DeltaH_local"])
            hbg[i, j], delta[i, j] = _predict(calibrated, hz, local_values[i, j])
    bg_time_error = float(np.max(abs(hbg-hbg[:, :1]))/max(np.max(abs(hbg)), 1.e-300))
    if bg_time_error > 1.e-10:
        raise ValueError("background response changed between frozen slow-time snapshots")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT/f"series_{nf}_{nt}.npz", frequency_hz=f, slow_time_s=t,
                        H_bg=hbg, DeltaH=delta, H_total=hbg+delta, DeltaH_local=local_values,
                        anchor_DeltaH=anchor_values, calibration_method=np.array(methods),
                        reference_delay_s=tau, source_power_W=1.)
    checks = {}
    for fw in ("rectangular", "hann"):
        for tw in ("rectangular", "hann"):
            result = products(f, t, hbg, delta, tau, frequency_window=fw, time_window=tw)
            np.savez_compressed(OUT/f"joint_{nf}_{nt}_{fw}_{tw}.npz", **result)
            checks[f"{fw}_{tw}"] = {key: result[key] for key in
                                      ("parseval_error", "power_identity_error", "field_closure_error", "direct_dft_error")}
    synthetic = verify_synthetic(tau)
    summary = {"format": FORMAT, "nf": nf, "nt": nt, "bandwidth_hz": BANDWIDTH_HZ,
               "period_s": PERIOD_S, "dt_s": PERIOD_S/nt, "doppler_resolution_hz": 1./PERIOD_S,
               "doppler_nyquist_hz": nt/(2.*PERIOD_S), "delay_resolution_s": 1./BANDWIDTH_HZ,
               "velocity_perpendicular_m_s": VELOCITY_M_S, "reference_delay_s": tau,
               "background_slow_time_max_relative": bg_time_error, "calibration_methods": methods,
               "joint_checks": checks, "synthetic_transform": synthetic,
               "elapsed_s": time.perf_counter()-start,
               "scope": "finite nonperiodic ECEF Gaussian motion; fixed O adiabatic AH background"}
    (OUT/f"summary_{nf}_{nt}.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    if (any(max(v.values()) > 1.e-10 for v in checks.values()) or
            synthetic["delay_error_s"] > 1.e-12 or synthetic["doppler_error_hz"] > 1.e-12 or
            synthetic["peak_complex_error"] > 1.e-10 or synthetic["direct_dft_error"] > 1.e-10):
        raise ValueError("joint transform, power identity or synthetic sign check failed")
    print(f"S4t series {nf}x{nt} finished in {summary['elapsed_s']:.1f}s; "
          f"max DFT error={max(v['direct_dft_error'] for v in checks.values()):.3g}", flush=True)
    return summary


def run_complete(workers=4):
    """Normal S4t entry: actual motion, nested products and 64-frequency diagnostic."""
    start = time.perf_counter()
    pilot = run_pilot(workers)
    if not pilot["grid_pass"] or not pilot["held_out_pass"]:
        raise ValueError("S4t physical pilot did not satisfy the grid/holdout criteria")
    grids = [run_series(nf, nt, workers) for nf, nt in
             ((16, 16), (16, 32), (32, 32), (64, 32))]
    summary = {"format": FORMAT, "plan_version": "S4t v1.1",
               "formal_frequency_window": "hann",
               "formal_slow_time_windows": ["rectangular", "hann"],
               "rectangular_frequency_window": "diagnostic",
               "window_gain_compensated": False,
               "frequency_hann_mainlobe_null_to_null_s": 250.e-6,
               "delay_bin_s": 62.5e-6, "doppler_bin_hz": .025,
               "source_power_W": 1., "grids": [[x["nf"], x["nt"]] for x in grids],
               "reference_delay_s": grids[2]["reference_delay_s"],
               "finite_observation_s": PERIOD_S,
               "velocity_perpendicular_m_s": VELOCITY_M_S,
               "elapsed_s": time.perf_counter()-start,
               "status": "products_generated; independent validation reported separately"}
    (OUT/"run_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"S4t normal entry completed in {summary['elapsed_s']:.1f}s; formal frequency window=hann", flush=True)
    return summary
