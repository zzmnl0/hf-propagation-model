"""Replay 7-grid joint-product evidence with sampled direct Ne windows."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import maximum_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.doppler_static import case_profile
from ray_wave_oneway.grid7_geometry import turning_heights_offset_km, window_upper_height_km
from ray_wave_oneway.joint_delay_doppler import (DT_S, GRID7_ASSETS, GRID7_GAP4, GRID7_OUT, N_TIME,
    OUT, PERIOD_S, UNIQUE_COUNT, VELOCITY, _context, _density)
from ray_wave_oneway.nonlinear_background import _models, _solve, _window
from ray_wave_oneway.periodic import solve_periodic_slab
from ray_wave_oneway.wideband import COHERENT_SOURCE
from ray_wave_oneway.wideband_ah import SOLUTIONS as AH_SOLUTIONS
from ray_wave_oneway.wideband_assets import ASSETS
from ray_wave_oneway.wideband_ah_assets import TURN_ASSETS


def read(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def relative(a, b):
    return float(np.linalg.norm(a-b) / max(np.linalg.norm(b), 1e-30))


def metric(value, limit):
    value = float(value)
    return {"value": value, "limit": limit, "pass": bool(np.isfinite(value) and value <= limit)}


def main():
    obs = read(GRID7_OUT / "observables.npz")
    formal = json.loads((GRID7_OUT / "validation.json").read_text(encoding="utf-8"))
    initial = json.loads((OUT / "diagnostics" / "initial_3to5" / "validation.json").read_text(encoding="utf-8"))
    freq, unique, times = obs["frequency_hz"], obs["unique_slow_time_s"], obs["slow_time_s"]
    assert freq.shape == (128,) and np.all(np.diff(freq) == 625.)
    assert np.array_equal(unique, np.arange(UNIQUE_COUNT)*DT_S)
    assert np.array_equal(times, np.arange(N_TIME)*DT_S)
    J, J0, P, Pout = (obs["grid7_"+k] for k in ("J", "J0", "P_source", "P_transmitted"))
    J5, P5 = obs["grid5_J"], obs["grid5_P_source"]
    assert J.shape == (128, UNIQUE_COUNT, 2, 2) and P.shape == J.shape
    max_block = max_record = max_shared = cache_difference = geometry_error = 0.
    retry_count = 0
    gap_policy_errors = 0
    case, profile = case_profile()
    for k, i in enumerate(range(0, 256, 2)):
        z = read(GRID7_ASSETS / f"probe_grid7_{i:03d}.npz")
        a = read(ASSETS / f"frequency_{i:03d}.npz")
        ah = read(AH_SOLUTIONS / f"solution_{i:03d}.npz")
        shared_turn = read(TURN_ASSETS / f"turn_{i:03d}.npz")
        lookup = {tuple(q): j for j, q in enumerate(z["indices"])}
        shared = {tuple(q): n for n, q in enumerate(a["grid5_indices"])}
        assert len(lookup) == 49
        for q, j in lookup.items():
            sl = slice(2*j, 2*j+2)
            actual = float(np.linalg.norm(z["R"][sl, sl]-z["R_full"][sl, sl], 2))
            max_block = max(max_block, actual)
            max_record = max(max_record, abs(actual-float(z["reflection_error_by_q"][j])))
            initial_target = 4. if q in GRID7_GAP4 else 3.
            initial_error = z["initial_reflection_error_by_q"][j]
            target = 4. if initial_target == 3. and initial_error > 2e-3 else initial_target
            window = float(z["window_upper_height_km"])
            turns = z["turn_heights_km"][j]
            match = float(z["match_height_km"][j])
            if q in shared:
                expected_turns = shared_turn["turn_heights_km"][shared[q]]
                first_expected, expected_gap, margin = initial_target, target, 0.
            else:
                expected_turns = turning_heights_offset_km(case, profile, freq[k], *z["tangent_k_rad_m"][j])
                maximum = float(np.min(turns)-window-.001)
                first_expected, expected_gap, margin = min(initial_target, maximum), min(target, maximum), .001
            geometry_error = max(geometry_error, abs(window-window_upper_height_km(case)),
                float(np.max(abs(turns-(window+expected_turns)))), abs((np.min(turns)-match)-z["gap_by_q_km"][j]))
            retry_count += int(target == 4. and initial_target == 3.)
            gap_policy_errors += int(abs(z["initial_target_gap_by_q_km"][j]-initial_target) > 1e-8 or
                abs(z["target_gap_by_q_km"][j]-target) > 1e-8 or
                abs(z["initial_gap_by_q_km"][j]-first_expected) > 1e-8 or
                abs(z["gap_by_q_km"][j]-expected_gap) > 1e-8 or
                match < window+margin-1e-9 or np.any(turns <= match))
        for n, q in enumerate(a["grid5_indices"]):
            j = lookup[tuple(q)]; s5, s7 = slice(2*n, 2*n+2), slice(2*j, 2*j+2)
            max_shared = max(max_shared, relative(z["R"][s7, s7], ah["grid5_R"][s5, s5]),
                relative(z["T_lower"][s7, s7], ah["grid5_T_lower"][s5, s5]),
                float(np.linalg.norm(z["U"][s7]-a["grid5_U"][s5])),
                float(np.linalg.norm(z["V"][s7]-a["grid5_V"][s5])))
        cache_difference = max(cache_difference, relative(z["J"], J[k]), relative(z["J0"], J0[k]),
                               relative(z["P_source"], P[k]), relative(z["P_transmitted"], Pout[k]))
    metrics = {"all_frequency_all_block_vs_fullwave": metric(max_block, 2e-3),
               "reflection_error_record": metric(max_record, 1e-12),
               "adaptive_gap_policy": metric(gap_policy_errors, 0.),
               "physical_turn_match_window_geometry_km": metric(geometry_error, 1e-8),
               "shared_5grid_ports_and_blocks": metric(max_shared, 1e-10),
               "all_frequency_cache_agreement": metric(cache_difference, 1e-13),
               "source_output_power_matrix": metric(relative(P, Pout), 1e-8),
               "delta_J": metric(relative(obs["grid7_DeltaJ"], J-J0[:, None]), 1e-13)}
    max_S = max_J = max_bg = 0.
    for k, i in ((0, 0), (64, 128), (127, 254)):
        case, _, _, asset, _ = _context(i, 5)
        _, profile = case_profile()
        model = _models(case, float(asset["frequency_hz"]), profile)["O"]
        w, layer = _window(case, model, 7, case.entrance, case.thickness_m)
        z = read(GRID7_ASSETS / f"probe_grid7_{i:03d}.npz")
        def calc(t, velocity):
            ne = _density(case, layer, 7, t, velocity)
            wave = solve_periodic_slab(w, layer, ne, background_ne_m3=layer.Ne_m3)
            return wave, _solve(wave.S, z["R"], z["U"], z["V"], z["T_lower"])["J"]
        wave, j = calc(DT_S, VELOCITY)
        repeated, jp = calc(PERIOD_S+DT_S, VELOCITY)
        reverse, jr = calc(DT_S, -VELOCITY)
        last, jl = calc(PERIOD_S-DT_S, VELOCITY)
        max_S = max(max_S, relative(wave.S, repeated.S), relative(reverse.S, last.S))
        max_J = max(max_J, relative(j, J[k, 1]), relative(jp, J[k, 1]),
                    relative(jr, J[k, -1]), relative(jl, J[k, -1]))
        bg = _solve(wave.S0, z["R"], z["U"], z["V"], z["T_lower"])["J"]
        max_bg = max(max_bg, relative(bg, J0[k]))
    metrics["sampled_period_reverse_complete_S"] = metric(max_S, 1e-9)
    metrics["sampled_period_reverse_J"] = metric(max_J, 1e-9)
    metrics["sampled_background_J0"] = metric(max_bg, 1e-10)
    J160, P160 = np.tile(J, (1, 4, 1, 1)), np.tile(P, (1, 4, 1, 1))
    response = np.einsum("ftij,j->fti", J160, COHERENT_SOURCE)
    dft_err = source_err = parseval_err = decomposition_err = angular_err = 0.
    norm5 = J5/np.sqrt(np.real(np.diagonal(P5, axis1=-2, axis2=-1)))[..., None, :]
    norm7 = J/np.sqrt(np.real(np.diagonal(P, axis1=-2, axis2=-1)))[..., None, :]
    angular_jones = np.max(np.linalg.norm(norm5-norm7, ord=2, axis=(-2, -1)) /
                           np.maximum(np.linalg.norm(norm7, ord=2, axis=(-2, -1)), 1e-30))
    for fwname in ("rectangular", "hann"):
        for twname in ("rectangular", "hann"):
            suffix = f"{fwname}_{twname}_"
            prefix = "grid7_"+suffix
            fw = np.ones(len(freq)) if fwname == "rectangular" else .5-.5*np.cos(2*np.pi*np.arange(len(freq))/len(freq))
            tw = np.ones(N_TIME) if twname == "rectangular" else .5-.5*np.cos(2*np.pi*np.arange(N_TIME)/N_TIME)
            weighted = response*fw[:, None, None]*tw[None, :, None]
            field, delay, doppler = (obs[prefix+k] for k in ("field", "delay_s", "doppler_hz"))
            src = np.einsum("i,ftij,j->ft", COHERENT_SOURCE.conj(), P160, COHERENT_SOURCE).real
            mean = float(np.mean(fw[:,None]**2*tw[None,:]**2*src))
            source_err = max(source_err, abs(mean-float(obs[prefix+"source_power_mean_W"]))/mean)
            for di, vi in ((0, 0), (32, 84), (64, 80), (110, 88)):
                ef = np.exp(-2j*np.pi*(freq-10e6)*delay[di])
                et = np.exp(2j*np.pi*doppler[vi]*times)
                direct = np.einsum("f,ftc,t->c", ef, weighted, et)/(len(freq)*N_TIME)
                dft_err = max(dft_err, float(np.max(abs(direct-field[di, vi])))/max(float(np.max(abs(field))), 1e-30))
            energy = np.sum(abs(field)**2)
            expected = np.mean(np.sum(abs(weighted)**2, axis=-1))
            parseval_err = max(parseval_err, abs(energy-expected)/max(expected, 1e-30))
            total = obs[prefix+"total_power"]
            rhs = obs[prefix+"background_power"]+obs[prefix+"delta_power"]+obs[prefix+"interference_power"]
            decomposition_err = max(decomposition_err, float(np.max(abs(total-rhs)))/max(float(np.max(total)), 1e-30))
            five_power = obs["grid5_"+suffix+"total_power"]
            peaks = ((total == maximum_filter(total,size=3,mode="wrap")) |
                     (five_power == maximum_filter(five_power,size=3,mode="wrap"))) & (np.maximum(total,five_power) >= 1e-8)
            if np.any(peaks):
                angular_err = max(angular_err, float(np.max(abs(five_power[peaks]-total[peaks])/np.maximum(total[peaks],1e-30))))
    metrics["direct_complex_2d_DFT"] = metric(dft_err, 1e-10)
    metrics["window_weighted_source_power"] = metric(source_err, 1e-10)
    metrics["two_dimensional_parseval"] = metric(parseval_err, 1e-10)
    metrics["coherent_interference_identity"] = metric(decomposition_err, 1e-10)
    metrics["5_to_7_source_normalized_J"] = metric(angular_jones, 2e-3)
    metrics["5_to_7_reportable_peak_power"] = metric(angular_err, .05)
    sample_freq = np.fft.fftfreq(20, d=2*DT_S)
    interpolation = np.exp(2j*np.pi*np.outer(unique, sample_freq))
    spectrum = np.fft.fft(J[:, ::2], axis=1)/20
    reconstructed = np.einsum("tj,fjkl->ftkl", interpolation, spectrum)
    scale = np.sqrt(np.real(np.diagonal(P, axis1=-2, axis2=-1)))[..., None, :]
    numerator = np.linalg.norm(((reconstructed-J)/scale)[:, 1::2], ord=2, axis=(-2, -1))
    denominator = np.maximum(np.linalg.norm((J/scale)[:, 1::2], ord=2, axis=(-2, -1)), 1e-30)
    metrics["20_to_40_unsampled_source_normalized_J"] = metric(np.max(numerator/denominator), 1e-4)
    metrics["initial_3_to_5_failure_preserved"] = metric(0. if initial["status"] == "FAIL" and not initial["metrics"]["angular_reportable_peaks"]["pass"] else 1., 0.)
    status = "PASS" if all(v["pass"] for v in metrics.values()) else "FAIL"
    result = {"status": status, "formal_status": formal["status"], "adaptive_3_to_4_retries": retry_count, "metrics": metrics}
    (GRID7_OUT / "replay_validation.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    for key, v in metrics.items():
        print(f"{'PASS' if v['pass'] else 'FAIL'} {key}: {v['value']:.8g} <= {v['limit']:.8g}")
    print(f"7-grid replay {status}: {sum(v['pass'] for v in metrics.values())}/{len(metrics)}; adaptive retries={retry_count}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
