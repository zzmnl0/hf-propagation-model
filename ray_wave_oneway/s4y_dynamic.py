"""S4y full-path wideband and frozen-background moving-body products.

Three frequency anchors and two independent holdouts use individually traced
ground-to-RX AH bundles.  At every other frequency the local Maxwell window is
solved anew using the full-path 8 MHz incident field and RX functional; its
frequency correction comes from those full-path anchors.  Thus intermediate
frequencies are interpolated, not individually traced rays.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np

from .ecef_dynamic_transform import products, verify_synthetic, weights
from .wideband import _pulse
from .ecef_receiver_integral import grid_integral
from .ecef_actual_field_integral import propagate_to_section
from .ecef_tid05_corrected import corrected_screen
from .s4y_fullpath import OUT as FULL_OUT, _case_model, _load_full_path, _window_context
from .s4y_receiver import fixed_receiver, forward_receiver_kernel


OUT = FULL_OUT / "dynamic"
FORMAT = "s4y-fullpath-moving-v1"
F0_HZ = 8_000_000
BANDWIDTH_HZ = 16_000
PERIOD_S = 40.
VELOCITY_M_S = 60.
ANCHORS_HZ = (7_992_000, 8_000_000, 8_008_000)
HOLDOUT_HZ = (7_996_000, 8_004_000)
PILOT_TIMES_S = (-20., -10., 0., 10., 20.)
_PREPARED = {}


def _pair(z):
    return [float(np.real(z)), float(np.imag(z))]


def _z(z):
    return complex(*z)


def _body(reference, time_s, velocity_m_s):
    body = dict(reference["body"])
    body["center_ecef_km"] = (body["center_ecef_km"] +
        float(velocity_m_s)*float(time_s)*body["perpendicular_ecef"]/1000.)
    return body


def _prepare_actual(hz, grid):
    key = ("actual", int(hz), int(grid))
    if key in _PREPARED:
        return _PREPARED[key]
    path = _load_full_path("smooth", frequency_mhz=hz/1.e6)
    beam, arrays, source = path["beam"], path["arrays"], path["source_grid"]
    rx = fixed_receiver(beam, arrays, path["rx_geometry"])
    k0 = forward_receiver_kernel(beam, arrays, 0, rx)
    bg = grid_integral(k0, source["O_envelope"], source["coordinates_m"],
                       source["grid_spacing_m"])
    j = path["window_index"]
    context = _window_context(path["case"], path["model"], arrays, beam, j)
    radius = float(np.sqrt(2./np.min(np.linalg.eigvalsh(beam["Z_rad_m2"][j].imag))))
    axis = np.linspace(-6.*radius, 6.*radius, grid)
    u, v = np.meshgrid(axis, axis, indexing="ij")
    q = np.stack((u, v), axis=-1)
    incident = propagate_to_section(beam, arrays, j, source["coordinates_m"],
                                    source["O_envelope"], q)["field"]
    kernel = forward_receiver_kernel(beam, arrays, j, rx)
    bg_window = grid_integral(kernel, incident, q, float(axis[1]-axis[0]))
    result = {"path": path, "beam": beam, "arrays": arrays, "context": context,
              "q": q, "incident": incident, "kernel": kernel, "H_bg": bg,
              "H_bg_window": bg_window, "source": source,
              "receiver_plane_residual_m": rx["plane_residual_m"]}
    _PREPARED[key] = result
    return result


def _prepare_local(hz, grid):
    """Actual-frequency local operator on the 8 MHz *full-path* window."""
    key = ("local", int(hz), int(grid))
    if key in _PREPARED:
        return _PREPARED[key]
    base = _prepare_actual(F0_HZ, grid)
    if int(hz) == F0_HZ:
        _PREPARED[key] = base
        return base
    case, model, _ = _case_model("smooth", hz/1.e6)
    ratio = hz/F0_HZ
    beam = dict(base["beam"])
    old_z = beam["Z_rad_m2"]
    beam["Z_rad_m2"] = ratio*old_z.real+1j*old_z.imag
    beam["p_rad_m"] = ratio*beam["p_rad_m"]
    j = base["path"]["window_index"]
    context = _window_context(case, model, base["arrays"], beam, j)
    result = dict(base, beam=beam, context=context)
    _PREPARED[key] = result
    return result


def _point_path(kind, hz, t, grid, slices, velocity, strength):
    # Non-nominal controls receive distinct names and never overwrite products.
    label = f"{kind}_f{int(hz)}_t{int(round(t*1000)):+07d}_g{grid}_s{slices}"
    label += f"_v{velocity:.8g}_a{strength:.8g}.json"
    return OUT/"points"/label


def point(kind, hz, t, *, grid=31, slices=40, velocity_m_s=VELOCITY_M_S,
          strength=.05, with_split=False, source_factor=1.+0j, cache=True):
    """Solve one physical S/S0 window; `actual` requires a full-path bundle."""
    if kind not in ("actual", "local") or grid < 5 or slices % 2:
        raise ValueError("invalid full-path dynamic point")
    source_factor = complex(source_factor)
    if not np.isfinite(source_factor):
        raise ValueError("source factor must be finite")
    cache_path = _point_path(kind, hz, t, grid, slices, velocity_m_s, strength)
    expected = {"format": FORMAT, "kind": kind, "frequency_hz": int(hz),
                "slow_time_s": float(t), "grid": int(grid), "slices": int(slices),
                "velocity_m_s": float(velocity_m_s), "strength": float(strength)}
    use_cache = cache and not with_split and source_factor == 1.+0j
    if use_cache and cache_path.exists():
        record = json.loads(cache_path.read_text(encoding="utf-8"))
        if all(record.get(k) == v for k, v in expected.items()):
            return record
    started = time.perf_counter()
    prepared = _prepare_actual(hz, grid) if kind == "actual" else _prepare_local(hz, grid)
    path = prepared["path"]
    body = _body(path["reference"], t, velocity_m_s)
    incident = source_factor*prepared["incident"]
    screen = corrected_screen(prepared["beam"], prepared["arrays"], prepared["context"],
        prepared["q"], incident, prepared["kernel"], body,
        prepared["context"]["model"].provider, slices=slices,
        strength=strength, with_split=with_split)
    bg = source_factor*prepared["H_bg"]
    delta = complex(screen["delta_H"])
    denom = 1.-float(screen["feedback_norm_bound"])
    if denom <= 0.:
        raise ValueError("local feedback is not contractive")
    source = prepared["source"]
    result = dict(expected, H_bg=_pair(bg), DeltaH=_pair(delta), H_total=_pair(bg+delta),
        H_bg_window=_pair(source_factor*prepared["H_bg_window"]),
        background_composition_residual_abs=float(abs(source_factor*(prepared["H_bg_window"]-prepared["H_bg"]))),
        body_center_ecef_km=body["center_ecef_km"].tolist(),
        window_center_ecef_km=prepared["context"]["center"].tolist(),
        source_origin_ecef_km=prepared["arrays"]["start_ecef_km"].tolist(),
        receiver_center_ecef_km=path["rx_geometry"]["center_ecef_km"].tolist(),
        receiver_plane_residual_m=prepared["receiver_plane_residual_m"],
        source_O_power_W=float(source["O_full_spectral_power_W"])*abs(source_factor)**2,
        source_X_power_W=float(source["X_full_spectral_power_W"])*abs(source_factor)**2,
        source_grid_O_power_W=float(source["O_grid_power_W"])*abs(source_factor)**2,
        generated_mode_bound_abs=float(screen["omitted_rx_amplitude_bound"]),
        background_X_power_W=float(screen["background_X_power_W"]),
        background_up_power_W=float(screen["background_up_power_W"]),
        feedback_norm=float(screen["feedback_norm_bound"]),
        left_inverse_gain=float(screen["left_inverse_gain"]),
        right_inverse_gain=float(screen["right_inverse_gain"]),
        delta_operator_norm=float(np.linalg.svd(screen["S"]-screen["S0"], compute_uv=False)[..., 0].max()),
        delta_field_norm=float(np.linalg.norm(screen["delta_field"])*screen["grid_spacing_m"]),
        screen_unitarity_residual=float(screen["unitary_error"]),
        background_screen_unitarity_residual=float(screen["S0_unitary_error"]),
        max_abs_S_minus_S0=float(np.max(abs(screen["S"]-screen["S0"]))),
        body_edge_max=float(max(np.max(screen["body"][[0, -1], :]), np.max(screen["body"][:, [0, -1]]))),
        incident_edge_relative_max=float(max(np.max(abs(incident[[0, -1], :])),
            np.max(abs(incident[:, [0, -1]])))/max(np.max(abs(incident)), 1.e-300)),
        reference_group_delay_s=float(prepared["beam"]["samples_relative_m"][0, -1, 6]),
        source_factor=_pair(source_factor), elapsed_s=time.perf_counter()-started,
        operator_source=("individual full-path AH bundle" if kind == "actual" else
                         "8 MHz full-path AH bundle; actual-frequency local dielectric"))
    if with_split:
        result["split_DeltaH"] = _pair(screen["split_delta_H"])
    if use_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        temporary.replace(cache_path)
    print(f"S4Y_DYNAMIC {kind} {int(hz)} {t:+.3f}s {grid}x{slices} "
          f"elapsed={result['elapsed_s']:.2f}s", flush=True)
    return result


def _call_job(job):
    kind, hz, t, grid, slices = job
    return point(kind, hz, t, grid=grid, slices=slices)


def _split_job(t):
    return point("actual", F0_HZ, t, grid=51, slices=480, with_split=True, cache=False)


def split_controls(workers=2):
    """Check split propagation at moving extremes on the full-path beam."""
    start = time.perf_counter()
    if workers == 1:
        rows = [_split_job(t) for t in (-20., 20.)]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_split_job, (-20., 20.)))
    samples = [{"frequency_hz": r["frequency_hz"], "slow_time_s": r["slow_time_s"],
                "DeltaH": r["DeltaH"], "split_DeltaH": r["split_DeltaH"],
                "difference": _metric(_z(r["split_DeltaH"]), _z(r["DeltaH"]))} for r in rows]
    center = json.loads((FULL_OUT/"case_smooth_g51_s480_src51_split.json").read_text(encoding="utf-8"))
    samples.append({"frequency_hz": F0_HZ, "slow_time_s": 0.,
        "DeltaH": center["delta_H"], "split_DeltaH": center["split_delta_H"],
        "difference": _metric(_z(center["split_delta_H"]), _z(center["delta_H"]))})
    result = {"format": FORMAT, "samples": samples,
              "max_abs_sqrtW": max(x["difference"]["absolute_sqrtW"] for x in samples),
              "all_pass": all(x["difference"]["pass"] for x in samples),
              "elapsed_s": time.perf_counter()-start,
              "scope": "finite three-position split-window comparison on full-path 8 MHz beam"}
    (OUT/"split_controls.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("S4Y_DYNAMIC_SPLIT", result["all_pass"], "elapsed", result["elapsed_s"], flush=True)
    return result


def _jobs(jobs, workers):
    jobs = list(dict.fromkeys(jobs))
    done = {}
    if workers == 1:
        return {job: _call_job(job) for job in jobs}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(_call_job, job): job for job in jobs}
        for future in as_completed(pending):
            done[pending[future]] = future.result()
    return done


def refinement_controls(workers=4):
    """Representative moving/frequency checks against 51x480 actual windows."""
    jobs = [("actual", hz, t, 51, 480) for hz, t in
            ((F0_HZ, -20.), (F0_HZ, 20.), (7_996_000, 0.), (8_004_000, 0.))]
    return _jobs(jobs, workers)


def _metric(value, truth):
    absolute = float(abs(value-truth))
    low = bool(abs(truth)**2 < 1.e-8)
    relative = float(absolute/abs(truth)) if abs(truth) else None
    return {"absolute_sqrtW": absolute, "relative": relative, "low_power": low,
            "pass": bool(absolute <= 5.e-6 if low else relative <= .05)}


def _calibration(actual, local, tau):
    f = np.asarray(ANCHORS_HZ, float)
    x = (f-F0_HZ)/8000.
    phase = np.exp(-2j*np.pi*(f-F0_HZ)*tau)
    bg = np.array([_z(actual[int(hz)]["H_bg"]) for hz in f])
    delta = np.array([_z(actual[int(hz)]["DeltaH"]) for hz in f])
    ld = np.array([_z(local[int(hz)]["DeltaH"]) for hz in f])
    bg_coeff = np.polynomial.polynomial.polyfit(x, bg*phase, 2)
    if np.all(delta == 0.) and np.all(ld == 0.):
        mode, coeff = "zero", np.zeros(3, complex)
    elif np.min(abs(delta)) < 1.e-4 or np.min(abs(ld)) < 1.e-4:
        mode, coeff = "direct_low_power", np.polynomial.polynomial.polyfit(x, delta*phase, 2)
    else:
        mode, coeff = "local_ratio", np.polynomial.polynomial.polyfit(x, delta*phase/ld, 2)
    return {"bg": bg_coeff, "delta": coeff, "method": mode, "tau": tau}


def _predict(calibration, hz, local_delta):
    x = (float(hz)-F0_HZ)/8000.
    carrier = np.exp(2j*np.pi*(float(hz)-F0_HZ)*calibration["tau"])
    bg = np.polynomial.polynomial.polyval(x, calibration["bg"])*carrier
    delta = np.polynomial.polynomial.polyval(x, calibration["delta"])*carrier
    if calibration["method"] == "local_ratio":
        delta *= local_delta
    return complex(bg), complex(delta)


def reference_delay():
    """Use the actual full-path central group time as the fixed common origin."""
    path = _load_full_path("smooth")
    return float(path["beam"]["samples_relative_m"][0, -1, 6])


def pilot(workers=4):
    """Five independent full-path frequencies x five actual body positions."""
    start = time.perf_counter()
    frequencies = sorted(ANCHORS_HZ+HOLDOUT_HZ)
    jobs = [(kind, hz, t, 31, 40) for kind in ("actual", "local")
            for hz in frequencies for t in PILOT_TIMES_S]
    points = _jobs(jobs, workers)
    tau = reference_delay()
    rows = []
    for t in PILOT_TIMES_S:
        actual = {hz: points[("actual", hz, t, 31, 40)] for hz in frequencies}
        local = {hz: points[("local", hz, t, 31, 40)] for hz in frequencies}
        calibration = _calibration(actual, local, tau)
        for hz in HOLDOUT_HZ:
            bg, delta = _predict(calibration, hz, _z(local[hz]["DeltaH"]))
            truth = actual[hz]
            rows.append({"frequency_hz": hz, "slow_time_s": t,
                         "method": calibration["method"],
                         "H_bg": _metric(bg, _z(truth["H_bg"])),
                         "DeltaH": _metric(delta, _z(truth["DeltaH"])),
                         "H_total": _metric(bg+delta, _z(truth["H_total"]))})
    result = {"format": FORMAT, "frequency_hz": frequencies,
              "slow_time_s": list(PILOT_TIMES_S), "reference_delay_s": tau,
              "holdouts": rows, "heldout_pass": all(v[k]["pass"] for v in rows
                          for k in ("H_bg", "DeltaH", "H_total")),
              "elapsed_s": time.perf_counter()-start,
              "scope": "independent frequency holdouts at actual full-path AH bundles; finite time/frequency samples"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"pilot.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("S4Y_DYNAMIC_PILOT", result["heldout_pass"], "elapsed", result["elapsed_s"], flush=True)
    return result


def run_series(nf=32, nt=32, workers=4):
    if nf not in (16, 32, 64) or nt not in (16, 32):
        raise ValueError("supported products are 16/32/64 frequencies and 16/32 times")
    start = time.perf_counter()
    frequencies = F0_HZ+(BANDWIDTH_HZ//nf)*np.arange(-nf//2, nf//2)
    times = -PERIOD_S/2.+(PERIOD_S/nt)*np.arange(nt)
    actual_jobs = [("actual", hz, float(t), 31, 40) for hz in ANCHORS_HZ for t in times]
    all_f = sorted(set(map(int, frequencies)) | set(ANCHORS_HZ))
    local_jobs = [("local", hz, float(t), 31, 40) for hz in all_f for t in times]
    points = _jobs(actual_jobs+local_jobs, workers)
    tau = reference_delay()
    bg = np.empty((nf, nt), complex)
    delta = np.empty_like(bg)
    local_delta = np.empty_like(bg)
    anchors = np.empty((3, nt), complex)
    methods = []
    for j, t in enumerate(times):
        actual = {hz: points[("actual", hz, float(t), 31, 40)] for hz in ANCHORS_HZ}
        local = {hz: points[("local", hz, float(t), 31, 40)] for hz in all_f}
        calibration = _calibration(actual, local, tau)
        methods.append(calibration["method"])
        for k, hz in enumerate(ANCHORS_HZ):
            anchors[k, j] = _z(actual[hz]["DeltaH"])
        for i, hz in enumerate(frequencies):
            local_delta[i, j] = _z(local[int(hz)]["DeltaH"])
            bg[i, j], delta[i, j] = _predict(calibration, hz, local_delta[i, j])
    bg_variation = float(np.max(abs(bg-bg[:, :1]))/max(np.max(abs(bg)), 1.e-300))
    if bg_variation > 1.e-10:
        raise ValueError("background changes across a frozen slow-time observation")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT/f"series_{nf}_{nt}.npz", frequency_hz=frequencies,
        slow_time_s=times, H_bg=bg, DeltaH=delta, H_total=bg+delta,
        DeltaH_local=local_delta, anchor_frequency_hz=np.array(ANCHORS_HZ),
        anchor_DeltaH=anchors, calibration_method=np.array(methods),
        reference_delay_s=tau, source_power_W=1.)
    checks = {}
    for fw in ("rectangular", "hann"):
        for tw in ("rectangular", "hann"):
            result = products(frequencies, times, bg, delta, tau,
                              frequency_window=fw, time_window=tw)
            np.savez_compressed(OUT/f"joint_{nf}_{nt}_{fw}_{tw}.npz", **result)
            checks[fw+"_"+tw] = {key: result[key] for key in
                ("parseval_error", "power_identity_error", "field_closure_error", "direct_dft_error")}
    synthetic = verify_synthetic(tau)
    summary = {"format": FORMAT, "nf": nf, "nt": nt,
               "bandwidth_hz": BANDWIDTH_HZ, "period_s": PERIOD_S,
               "delay_resolution_s": 1./BANDWIDTH_HZ, "doppler_resolution_hz": 1./PERIOD_S,
               "doppler_nyquist_hz": nt/(2.*PERIOD_S), "velocity_m_s": VELOCITY_M_S,
               "reference_delay_s": tau, "background_slow_time_max_relative": bg_variation,
               "calibration_methods": methods, "joint_checks": checks,
               "synthetic_transform": synthetic, "elapsed_s": time.perf_counter()-start,
               "scope": "3 independently integrated full-path frequency anchors; frequency-dependent local Maxwell windows at all samples; interpolated intermediate full-path corrections"}
    (OUT/f"summary_{nf}_{nt}.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    if any(max(v.values()) > 1.e-10 for v in checks.values()) or max(synthetic.values()) > 1.e-10:
        raise ValueError("joint transform control failed")
    static_products(nf, nt)
    print("S4Y_DYNAMIC_SERIES", nf, nt, "elapsed", summary["elapsed_s"], flush=True)
    return summary


def static_products(nf=32, nt=32):
    """Derive t=0 wideband products from exactly the same full-path series."""
    with np.load(OUT/f"series_{nf}_{nt}.npz", allow_pickle=False) as s:
        f, times, tau = s["frequency_hz"].copy(), s["slow_time_s"].copy(), float(s["reference_delay_s"])
        index = int(np.argmin(abs(times)))
        if abs(times[index]) > 1.e-12:
            raise ValueError("static wideband slice needs a t=0 sample")
        signals = {name: s[key][:, index].copy() for name, key in
                   (("bg", "H_bg"), ("delta", "DeltaH"), ("total", "H_total"))}
    summary = {}
    for window in ("rectangular", "hann"):
        wf = weights(nf, window)
        pulses = {}
        for name, values in signals.items():
            delay, pulses[name] = _pulse(values, f, wf, tau, carrier_frequency_hz=F0_HZ)
        powers = {name: abs(value)**2 for name, value in pulses.items()}
        cross = 2.*np.real(pulses["bg"]*pulses["delta"].conj())
        mean_power = float(np.mean(abs(wf*signals["total"])**2))
        parseval = float(abs(np.sum(powers["total"])-mean_power)/max(mean_power, 1.e-300))
        closure = float(np.linalg.norm(pulses["total"]-pulses["bg"]-pulses["delta"])/
                        max(np.linalg.norm(pulses["total"]), 1.e-300))
        np.savez_compressed(OUT/f"static_{nf}_{window}.npz", frequency_hz=f, delay_s=delay,
            frequency_window=wf, H_bg=signals["bg"], DeltaH=signals["delta"],
            H_total=signals["total"], h_bg=pulses["bg"], h_delta=pulses["delta"],
            h_total=pulses["total"], P_bg=powers["bg"], P_delta=powers["delta"],
            P_total=powers["total"], P_cross=cross, reference_delay_s=tau,
            slow_time_s=0., source_power_W=1.)
        summary[window] = {"parseval_relative": parseval, "field_closure_relative": closure,
            "peak": {name: {"power_W": float(np.max(power)),
                            "delay_s": float(delay[np.argmax(power)])}
                     for name, power in powers.items()}}
        if max(parseval, closure) > 1.e-10:
            raise ValueError("static full-path pulse transform failed")
    (OUT/f"static_summary_{nf}.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return summary


def _read_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {key: f[key].copy() for key in f.files}


def _indices(coarse, fine):
    indices = np.array([int(np.argmin(abs(fine-x))) for x in coarse])
    if np.max(abs(fine[indices]-coarse)) > 1.e-11:
        raise ValueError("nested physical axes do not match")
    return indices


def _compare_products(coarse, fine):
    i = _indices(coarse["delay_s"], fine["delay_s"])
    j = _indices(coarse["doppler_hz"], fine["doppler_hz"]) if "doppler_hz" in coarse else None
    selector = np.ix_(i, j) if j is not None else i
    result = {}
    for key in ("h_bg", "h_delta", "h_total"):
        reference = fine[key][selector]
        difference = abs(coarse[key]-reference)
        common = float(np.linalg.norm(difference))
        amplitude = float(np.linalg.norm(reference))
        outside = fine[key].copy()
        outside[selector] = 0.
        outside_norm = float(np.linalg.norm(outside))
        low = bool(amplitude**2 < 1.e-8)
        relative = common/amplitude if amplitude else None
        reportable = abs(reference)**2 >= 1.e-8
        strong_max = float(np.max(difference[reportable]/abs(reference[reportable]))) if np.any(reportable) else 0.
        weak_max = float(np.max(difference[~reportable])) if np.any(~reportable) else 0.
        result[key] = {"common_axis_error_abs": common, "common_axis_relative": relative,
            "outside_coarse_axes_L2_abs": outside_norm,
            "full_axis_L2_error_abs": float(np.hypot(common, outside_norm)),
            "reportable_max_relative": strong_max, "weak_max_abs": weak_max,
            "reportable_count": int(np.sum(reportable)), "low_power": low,
            "pass": bool((common <= 5.e-6 if low else relative <= .05)
                         and strong_max <= .05 and weak_max <= 5.e-6)}
    for key in ("P_bg", "P_delta", "P_total"):
        reference = fine[key][selector]
        reportable = reference >= 1.e-8
        strong_max = float(np.max(abs(coarse[key][reportable]-reference[reportable])/
                                  reference[reportable])) if np.any(reportable) else 0.
        weak_max = float(np.max(abs(np.sqrt(coarse[key][~reportable])-
                                    np.sqrt(reference[~reportable])))) if np.any(~reportable) else 0.
        result[key] = {"reportable_max_relative": strong_max, "weak_amplitude_max_abs": weak_max,
                       "reportable_count": int(np.sum(reportable)),
                       "pass": bool(strong_max <= .05 and weak_max <= 5.e-6)}
    return result


def sampling_convergence():
    """Check nested spectra and retain the energy outside each coarse axis."""
    checks, peaks, tails = {}, {}, {}
    for fw in ("rectangular", "hann"):
        for tw in ("rectangular", "hann"):
            label = fw+"_"+tw
            spectra = {(nf, nt): _read_npz(OUT/f"joint_{nf}_{nt}_{label}.npz")
                       for nf, nt in ((16, 16), (16, 32), (32, 32), (64, 32))}
            checks[label] = {"time_16_to_32": _compare_products(spectra[16, 16], spectra[16, 32]),
                             "frequency_16_to_32": _compare_products(spectra[16, 32], spectra[32, 32]),
                             "frequency_32_to_64": _compare_products(spectra[32, 32], spectra[64, 32])}
            d = spectra[32, 32]
            peaks[label] = {}
            for key in ("P_bg", "P_delta", "P_total"):
                ij = np.unravel_index(np.argmax(d[key]), d[key].shape)
                peaks[label][key] = {"power_W": float(d[key][ij]),
                    "delay_s": float(d["delay_s"][ij[0]]), "doppler_hz": float(d["doppler_hz"][ij[1]])}
            spectrum = np.sum(d["P_delta"], axis=0)
            denom = max(float(np.sum(spectrum)), 1.e-300)
            mean = float(np.sum(d["doppler_hz"]*spectrum)/denom)
            tails[label] = {"fraction_abs_doppler_ge_0p3_hz": float(np.sum(spectrum[abs(d["doppler_hz"]) >= .3])/denom),
                            "non_dc_fraction": float(1.-spectrum[np.argmin(abs(d["doppler_hz"]))]/denom),
                            "mean_doppler_hz": mean,
                            "rms_width_hz": float(np.sqrt(np.sum((d["doppler_hz"]-mean)**2*spectrum)/denom))}
    static = {}
    for window in ("rectangular", "hann"):
        s16, s32, s64 = (_read_npz(OUT/f"static_{n}_{window}.npz") for n in (16, 32, 64))
        static[window] = {"frequency_16_to_32": _compare_products(s16, s32),
                          "frequency_32_to_64": _compare_products(s32, s64)}
    formal_pass = all(v["pass"] for label, stages in checks.items() if label.startswith("hann_")
                      for metrics in stages.values() for v in metrics.values())
    static_pass = all(v["pass"] for metrics in static["hann"].values() for v in metrics.values())
    result = {"checks": checks, "static": static, "formal_hann_pass": formal_pass,
              "static_hann_pass": static_pass, "reportable_peaks": peaks, "doppler": tails,
              "scope": "finite nested 16/32/64 frequency and 16/32 slow-time samples; coarse-axis outside energy retained"}
    (OUT/"sampling_convergence.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("S4Y_DYNAMIC_SAMPLING", formal_pass, "static", static_pass, flush=True)
    return result


def physical_budget():
    """Finite-sample static/joint budget; never assert a continuous-domain bound."""
    def read_json(path):
        return json.loads(path.read_text(encoding="utf-8"))

    baseline = read_json(FULL_OUT/"summary.json")["cases"]["smooth"]["error_estimate"]
    convergence = read_json(OUT/"sampling_convergence.json")
    pilot_data = read_json(OUT/"pilot.json")
    split_data = read_json(OUT/"split_controls.json")
    sample_pairs = [(8_000_000, -20.), (8_000_000, 20.),
                    (7_996_000, 0.), (8_004_000, 0.)]
    comparisons, fine_samples = [], []
    for hz, t in sample_pairs:
        coarse = read_json(_point_path("actual", hz, t, 31, 40, VELOCITY_M_S, .05))
        fine = read_json(_point_path("actual", hz, t, 51, 480, VELOCITY_M_S, .05))
        fine_samples.append(fine)
        comparisons.append({"frequency_hz": hz, "slow_time_s": t,
            "fast": [31, 40], "reference": [51, 480],
            "H_bg": _metric(_z(coarse["H_bg"]), _z(fine["H_bg"])),
            "DeltaH": _metric(_z(coarse["DeltaH"]), _z(fine["DeltaH"])),
            "H_total": _metric(_z(coarse["H_total"]), _z(fine["H_total"]))})
    center_coarse = read_json(_point_path("actual", F0_HZ, 0., 31, 40, VELOCITY_M_S, .05))
    center_fine = read_json(FULL_OUT/"case_smooth_g101_s480_src51.json")
    comparisons.append({"frequency_hz": F0_HZ, "slow_time_s": 0.,
        "fast": [31, 40], "reference": [101, 480],
        "H_bg": _metric(_z(center_coarse["H_bg"]), _z(center_fine["H_bg"])),
        "DeltaH": _metric(_z(center_coarse["DeltaH"]), _z(center_fine["delta_H"])),
        "H_total": _metric(_z(center_coarse["H_total"]), _z(center_fine["H_total"]))})
    fast_error = max(row["DeltaH"]["absolute_sqrtW"] for row in comparisons)
    bg_holdout = max(row["H_bg"]["absolute_sqrtW"] for row in pilot_data["holdouts"])
    delta_holdout = max(row["DeltaH"]["absolute_sqrtW"] for row in pilot_data["holdouts"])
    bg_terms = dict(baseline["background_terms_abs"])
    delta_terms = dict(baseline["delta_terms_abs"])
    # At these representative points use the actual 480-slab generated modes,
    # source projection and feedback rather than a coarse-grid surrogate.
    omitted = [np.sqrt(max(0., x["source_X_power_W"]+x["source_O_power_W"]-
                           x["source_grid_O_power_W"])) for x in fine_samples]
    bg_terms["source_omitted_mode_and_aperture"] = max(
        bg_terms.get("source_omitted_mode_and_aperture", 0.), max(omitted))
    delta_terms["source_omitted_mode_and_aperture"] = max(
        delta_terms.get("source_omitted_mode_and_aperture", 0.), 2.*max(omitted))
    bg_generated = [np.sqrt(x["background_X_power_W"])+np.sqrt(x["background_up_power_W"])/
                    (1.-x["feedback_norm"]) for x in fine_samples]
    bg_terms["background_X_and_return"] = max(bg_terms.get("background_X_and_return", 0.), max(bg_generated))
    delta_terms["generated_X_and_return"] = max(delta_terms.get("generated_X_and_return", 0.),
                                                 max(x["generated_mode_bound_abs"] for x in fine_samples))
    return_cross = [x["delta_operator_norm"]*np.sqrt(x["background_up_power_W"])/
                    (1.-x["feedback_norm"])**2 for x in fine_samples]
    delta_terms["background_return_cross"] = max(delta_terms.get("background_return_cross", 0.), max(return_cross))
    pilot_fast = [read_json(_point_path("actual", hz, t, 31, 40, VELOCITY_M_S, .05))
                  for hz in sorted(ANCHORS_HZ+HOLDOUT_HZ) for t in PILOT_TIMES_S]
    bg_terms["direct_vs_window_composition"] = max(bg_terms.get("direct_vs_window_composition", 0.),
        max(x["background_composition_residual_abs"] for x in pilot_fast))
    delta_terms["fast_window_31x40_vs_480_layers"] = fast_error
    delta_terms["split_screen"] = max(delta_terms.get("split_screen", 0.), split_data["max_abs_sqrtW"])
    bg_terms["frequency_holdout"] = bg_holdout
    delta_terms["frequency_holdout"] = delta_holdout
    bg_error = float(sum(bg_terms.values()))
    delta_error = float(sum(delta_terms.values()))
    with np.load(OUT/"series_32_32.npz", allow_pickle=False) as s:
        f, t = s["frequency_hz"].copy(), s["slow_time_s"].copy()
    results = {}
    for label in ("hann_rectangular", "hann_hann"):
        joint = _read_npz(OUT/f"joint_32_32_{label}.npz")
        window = joint["frequency_window"][:, None]*joint["time_window"][None, :]
        results[label] = {}
        for key, error in (("h_bg", bg_error), ("h_delta", delta_error), ("h_total", bg_error+delta_error)):
            propagated = float(np.sqrt(np.mean((window*error)**2)))
            stage = convergence["checks"][label]
            time_error = stage["time_16_to_32"][key]["full_axis_L2_error_abs"]
            freq_error = max(stage["frequency_16_to_32"][key]["full_axis_L2_error_abs"],
                             stage["frequency_32_to_64"][key]["full_axis_L2_error_abs"])
            combined = propagated+time_error+freq_error
            reference = float(np.linalg.norm(joint[key]))
            low = bool(reference**2 < 1.e-8)
            results[label][key] = {"physical_and_interpolation_L2_abs": propagated,
                "time_sampling_L2_abs": time_error, "frequency_sampling_L2_abs": freq_error,
                "absolute_sqrtW": combined, "reference_L2_sqrtW": reference,
                "relative": combined/max(reference, 1.e-300), "low_power": low,
                "pass": bool(combined <= 5.e-6 if low else combined <= .05*reference)}
    static = _read_npz(OUT/"static_32_hann.npz")
    static_result = {}
    for key, error in (("h_bg", bg_error), ("h_delta", delta_error), ("h_total", bg_error+delta_error)):
        propagated = float(np.sqrt(np.mean((static["frequency_window"]*error)**2)))
        checks = convergence["static"]["hann"]
        freq_error = max(checks["frequency_16_to_32"][key]["full_axis_L2_error_abs"],
                         checks["frequency_32_to_64"][key]["full_axis_L2_error_abs"])
        combined = propagated+freq_error
        reference = float(np.linalg.norm(static[key]))
        low = bool(reference**2 < 1.e-8)
        static_result[key] = {"physical_and_interpolation_L2_abs": propagated,
            "frequency_sampling_L2_abs": freq_error, "absolute_sqrtW": combined,
            "reference_L2_sqrtW": reference, "relative": combined/max(reference, 1.e-300),
            "low_power": low, "pass": bool(combined <= 5.e-6 if low else combined <= .05*reference)}
    budget = {"format": FORMAT, "baseline_source": str(FULL_OUT/"summary.json"),
        "baseline_status": baseline["status"], "baseline_pending_comparisons": baseline["pending_comparisons"],
        "sample_refinements": comparisons, "background_terms_abs": bg_terms,
        "delta_terms_abs": delta_terms, "pointwise_background_estimate_abs": bg_error,
        "pointwise_delta_estimate_abs": delta_error, "joint": results, "static": static_result,
        "scope": "finite five-time/frequency holdouts and five fast/fine window samples; source, split, beam, and domain terms inherited from actual full-path 8 MHz controls; no strict unsampled-frequency/time bound"}
    (OUT/"physical_error_estimates.json").write_text(json.dumps(budget, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    static_summary = read_json(OUT/"static_summary_32.json")["hann"]
    sampling_pass = bool(convergence["formal_hann_pass"] and convergence["static_hann_pass"])
    comparison_pass = all(row[k]["pass"] for row in comparisons for k in ("H_bg", "DeltaH", "H_total"))
    budget_pass = all(x["pass"] for row in results.values() for x in row.values()) and all(
        x["pass"] for x in static_result.values())
    ready = bool(pilot_data["heldout_pass"] and split_data["all_pass"] and sampling_pass and comparison_pass and budget_pass
                 and not baseline["pending_comparisons"])
    summary = {"format": FORMAT, "reference_delay_s": float(static["reference_delay_s"]),
        "scenario": {
            "name": "parameterized Gaussian electron-density perturbation",
            "classification": "synthetic_parameterized_case",
            "observation_based_event": False,
            "background": "controlled smooth Chapman electron-density background",
            "relative_peak_amplitude": 0.05,
            "profile": "delta_Ne(r,t) = 0.05 * Ne_reference(r) * exp(-(s/200 m)^2 - (u_parallel/4000 m)^2 - (u_perpendicular/1200 m)^2)",
            "scale_definition": "all three lengths are 1/e amplitude lengths",
            "longitudinal_e_folding_length_m": 200.,
            "parallel_transverse_e_folding_length_m": 4000.,
            "perpendicular_transverse_e_folding_length_m": 1200.,
            "center_at_t0_ecef_km": center_coarse["body_center_ecef_km"],
            "motion": "translation along the fixed perpendicular transverse axis",
            "velocity_m_s": VELOCITY_M_S, "observation_duration_s": PERIOD_S,
            "frequency_center_hz": F0_HZ, "bandwidth_hz": BANDWIDTH_HZ,
            "source_power_W": 1.,
            "interpretation": "parameterized simulation for method demonstration; no observed event is represented",
            "frequency_treatment": "three individually integrated full-path anchors and two independent full-path holdouts; intermediate frequencies use anchor-calibrated actual-frequency local windows"
        },
        "pilot": {"heldout_pass": pilot_data["heldout_pass"], "H_bg_max_abs_sqrtW": bg_holdout,
                  "DeltaH_max_abs_sqrtW": delta_holdout},
        "static": {"file": "static_32_hann.npz", "peak": static_summary["peak"],
                   "combined_estimate": static_result},
        "dynamic": {"file": "joint_32_32_hann_hann.npz",
                    "peak": convergence["reportable_peaks"]["hann_hann"],
                    "combined_estimate": results["hann_hann"],
                    "doppler": convergence["doppler"]["hann_hann"]},
        "acceptance": {"heldout_pass": pilot_data["heldout_pass"], "sampling_pass": sampling_pass,
            "window_refinement_pass": comparison_pass, "split_pass": split_data["all_pass"],
            "combined_budget_pass": budget_pass,
            "fullpath_baseline_pending": baseline["pending_comparisons"],
            "ready_for_independent_review": ready,
            "interpretation": "finite-sample numerical checks for this parameterized case; not independent acceptance or observation validation"},
        "evidence": {"pilot": "pilot.json", "sampling": "sampling_convergence.json",
                     "split": "split_controls.json", "budget": "physical_error_estimates.json",
                     "verification": "verification_summary.json"}}
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("S4Y_DYNAMIC_BUDGET", "ready_for_review", ready, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "refine", "series", "split", "sampling", "budget", "complete"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--nf", type=int, default=32)
    parser.add_argument("--nt", type=int, default=32)
    args = parser.parse_args()
    if args.stage in ("pilot", "complete"):
        result = pilot(args.workers)
        if not result["heldout_pass"]:
            raise ValueError("independent full-path frequency holdout did not pass")
    if args.stage == "refine":
        refinement_controls(args.workers)
    elif args.stage == "series":
        run_series(args.nf, args.nt, args.workers)
    elif args.stage == "split":
        split_controls(min(args.workers, 2))
    elif args.stage == "sampling":
        sampling_convergence()
    elif args.stage == "budget":
        physical_budget()
    elif args.stage == "complete":
        refinement_controls(args.workers)
        for nf, nt in ((32, 32), (16, 16), (16, 32), (64, 32)):
            run_series(nf, nt, args.workers)
        split_controls(min(args.workers, 2))
        sampling_convergence()
        physical_budget()


if __name__ == "__main__":
    main()
