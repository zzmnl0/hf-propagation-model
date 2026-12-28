"""Independent replay of saved S4j products and a few actual Ne windows."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.joint_delay_doppler import (DT_S, N_TIME, OUT, PERIOD_S, SOLUTIONS,
    UNIQUE_COUNT, VELOCITY, _context, _coupling, _density)
from ray_wave_oneway.nonlinear_background import _solve
from ray_wave_oneway.periodic import solve_periodic_slab
from ray_wave_oneway.wideband import COHERENT_SOURCE
from ray_wave_oneway.wideband_ah import SOLUTIONS as AH_SOLUTIONS


def relative(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def metric(value, limit):
    value = float(value)
    return {"value": value, "limit": limit, "pass": bool(np.isfinite(value) and value <= limit)}


def read_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key].copy() for key in z.files}


def main():
    data = read_npz(OUT / "observables.npz")
    official = json.loads((OUT / "validation.json").read_text(encoding="utf-8"))
    f, times = data["frequency_hz"], data["slow_time_s"]
    assert f.shape == (256,) and times.shape == (N_TIME,) and np.all(np.diff(f) == 312.5)
    assert np.array_equal(data["unique_time_s"], np.arange(UNIQUE_COUNT) * DT_S)
    J, J0 = data["grid5_fine_J"], data["grid5_fine_J0"]
    source, transmitted = data["grid5_fine_P_source"], data["grid5_fine_P_transmitted"]
    assert J.shape == (256, UNIQUE_COUNT, 2, 2) and source.shape == J.shape
    metrics = {}
    metrics["delta_J"] = metric(relative(data["grid5_fine_DeltaJ"], J - J0[:, None]), 1e-13)
    metrics["matrix_power_closure"] = metric(relative(source, transmitted), 1e-8)
    baseline = 0.
    cache_agreement = 0.
    for i in range(256):
        item = read_npz(SOLUTIONS / f"joint_{i:03d}.npz")
        ah = read_npz(AH_SOLUTIONS / f"solution_{i:03d}.npz")
        baseline = max(baseline, relative(item["grid5_J"][0], ah["grid5_J"]),
                       relative(item["grid5_J0"], ah["grid5_J0"]),
                       relative(item["grid5_P_source"][0], ah["grid5_P_source"]))
        cache_agreement = max(cache_agreement, relative(item["grid5_J"], J[i]),
                              relative(item["grid5_P_source"], source[i]))
        if i % 2 == 0:
            k = i // 2
            baseline = max(baseline, relative(item["grid3_J"][0], ah["grid3_J"]),
                           relative(item["grid3_J0"], ah["grid3_J0"]),
                           relative(item["grid3_P_source"][0], ah["grid3_P_source"]))
            cache_agreement = max(cache_agreement, relative(item["grid3_J"], data["grid3_coarse_J"][k]))
    metrics["all_frequency_t0_against_S4i"] = metric(baseline, 1e-10)
    metrics["all_frequency_cache_agreement"] = metric(cache_agreement, 1e-13)
    sampled_S = sampled_J = 0.
    for i in (0, 128, 255):
        case, window, layer, asset, ah = _context(i, 5)
        R, U, V, lower = _coupling(asset, ah, 5)
        def actual(t, velocity):
            ne = _density(case, layer, 5, t, velocity)
            wave = solve_periodic_slab(window, layer, ne, background_ne_m3=layer.Ne_m3)
            return wave.S, _solve(wave.S, R, U, V, lower)["J"]
        S1, J1 = actual(DT_S, VELOCITY)
        Sp, Jp = actual(PERIOD_S + DT_S, VELOCITY)
        Sr, Jr = actual(DT_S, -VELOCITY)
        Sm, Jm = actual(PERIOD_S - DT_S, VELOCITY)
        sampled_S = max(sampled_S, relative(S1, Sp), relative(Sr, Sm))
        sampled_J = max(sampled_J, relative(J1, J[i, 1]), relative(Jp, J[i, 1]),
                        relative(Jr, J[i, -1]), relative(Jm, J[i, -1]))
    metrics["direct_sampled_period_and_reverse_S"] = metric(sampled_S, 1e-9)
    metrics["direct_sampled_period_and_reverse_J"] = metric(sampled_J, 1e-9)
    J160 = np.tile(J, (1, 4, 1, 1))
    P160 = np.tile(source, (1, 4, 1, 1))
    field_ft = np.einsum("ftij,j->fti", J160, COHERENT_SOURCE)
    dft_err = source_err = decomp_err = parseval_err = 0.
    for fw_name in ("rectangular", "hann"):
        for tw_name in ("rectangular", "hann"):
            prefix = f"grid5_fine_{fw_name}_{tw_name}_"
            wf = np.ones(len(f)) if fw_name == "rectangular" else .5 - .5 * np.cos(2*np.pi*np.arange(len(f))/len(f))
            wt = np.ones(N_TIME) if tw_name == "rectangular" else .5 - .5 * np.cos(2*np.pi*np.arange(N_TIME)/N_TIME)
            field, delay, doppler = data[prefix+"field"], data[prefix+"delay_s"], data[prefix+"doppler_hz"]
            src = np.einsum("i,ftij,j->ft", COHERENT_SOURCE.conj(), P160, COHERENT_SOURCE).real
            expected_source = float(np.mean(wf[:, None]**2 * wt[None, :]**2 * src))
            source_err = max(source_err, abs(float(data[prefix+"source_power_mean_W"]) - expected_source) / expected_source)
            weighted = field_ft * wf[:, None, None] * wt[None, :, None]
            for di, vi in ((0, 0), (32, 84), (128, 80), (220, 88)):
                ef = np.exp(-2j*np.pi*(f-10e6)*delay[di])
                et = np.exp(2j*np.pi*doppler[vi]*times)
                direct = np.einsum("f,ftc,t->c", ef, weighted, et) / (len(f)*N_TIME)
                dft_err = max(dft_err, float(np.max(abs(direct - field[di, vi]))) / max(float(np.max(abs(field))), 1e-30))
            energy = np.sum(abs(field)**2)
            expected_energy = np.mean(np.sum(abs(weighted)**2, axis=-1))
            parseval_err = max(parseval_err, abs(energy-expected_energy) / max(expected_energy, 1e-30))
            total = data[prefix+"total_power"]
            rhs = data[prefix+"background_power"] + data[prefix+"delta_power"] + data[prefix+"interference_power"]
            decomp_err = max(decomp_err, float(np.max(abs(total-rhs))) / max(float(np.max(total)), 1e-30))
    metrics["sparse_direct_complex_2d_DFT"] = metric(dft_err, 1e-10)
    metrics["window_weighted_source_power"] = metric(source_err, 1e-10)
    metrics["independent_parseval"] = metric(parseval_err, 1e-10)
    metrics["coherent_interference_identity"] = metric(decomp_err, 1e-10)
    freq = np.fft.fftfreq(20, d=2*DT_S)
    interpolation = np.exp(2j*np.pi*np.outer(np.arange(40)*DT_S, freq))
    spectrum = np.fft.fft(J[:, ::2], axis=1)/20
    reconstructed = np.einsum("tj,fjkl->ftkl", interpolation, spectrum)
    scale = np.sqrt(np.real(np.diagonal(source, axis1=-2, axis2=-1)))[..., None, :]
    numerator = np.linalg.norm(((reconstructed-J)/scale)[:, 1::2], ord=2, axis=(-2, -1))
    denominator = np.maximum(np.linalg.norm((J/scale)[:, 1::2], ord=2, axis=(-2, -1)), 1e-30)
    metrics["odd_time_20_to_40_normalized_J"] = metric(np.max(numerator/denominator), 1e-4)
    cross = np.tile(data["grid5_fine_cross_bins"], (1, 4, 1))
    power = abs(np.fft.fftshift(np.fft.ifft(cross, axis=1), axes=1))
    axis = np.fft.fftshift(np.fft.fftfreq(N_TIME, DT_S))
    peaks = axis[np.argmax(power, axis=1)]
    metrics["measured_drift_channel_peaks"] = metric(np.max(abs(peaks-np.array([.2,-.2,.1,-.1]))), 1/(N_TIME*DT_S)+1e-12)
    metrics["formal_angular_jones"] = official["metrics"]["angular_5_to_7_source_normalized_jones"]
    metrics["formal_angular_peaks"] = official["metrics"]["angular_5_to_7_reportable_peaks"]
    metrics["formal_status"] = metric(0 if official["status"] == "PASS" else 1, 0)
    metrics["initial_3_to_5_failure_preserved"] = metric(
        0 if not official["diagnostics"]["angular_3_to_5_reportable_peaks"]["pass"] else 1, 0)
    status = "PASS" if all(m["pass"] for m in metrics.values()) else "FAIL"
    result = {"status": status, "formal_status": official["status"], "metrics": metrics}
    (OUT / "replay_validation.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    for name, value in metrics.items():
        print(f"{'PASS' if value['pass'] else 'FAIL'} {name}: {value['value']:.8g} <= {value['limit']:.8g}")
    print(f"S4j replay {status}: {sum(m['pass'] for m in metrics.values())}/{len(metrics)} checks")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
