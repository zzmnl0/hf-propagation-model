"""Replay S4g Jones/port powers, signed Doppler and direct-window samples."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.doppler_static import case_profile
from ray_wave_oneway.nonlinear_background import _models, _window
from ray_wave_oneway.periodic import solve_periodic_slab

OUT = (Path(__file__).resolve().parents[1] / "output2" / "ray_wave_oneway" / "s4"
       / "slow_time_doppler")


def _solve(S, R, U, V, T):
    m = R.shape[0]
    rr, lr = S[m:, m:], S[:m, m:]
    A = np.linalg.solve(np.eye(m)-R @ rr, R @ U)
    B, L = rr @ A, lr @ A
    J = V.conj().T @ T @ L
    return J, U.conj().T @ U+U.conj().T @ B+B.conj().T @ U, L.conj().T @ L


def _fft_power(values):
    return abs(np.fft.fftshift(np.fft.ifft(values, axis=0), axes=0))**2


def _direct_window(case, profile, static, size, time, velocity):
    model = _models(case, case.frequency_hz, profile)["O"]
    window, layer = _window(case, model, size, case.entrance, case.thickness_m)
    u = np.arange(size)*case.period_u_m/size
    v = np.arange(size)*case.period_v_m/size
    density = layer.Ne_m3*(1.+case.irregularity_fraction*np.cos(
        2*np.pi*(u[:, None]-velocity[0]*time)/case.period_u_m)
        + .03*np.cos(2*np.pi*(v[None, :]-velocity[1]*time)/case.period_v_m))
    result = solve_periodic_slab(window, layer, density, background_ne_m3=layer.Ne_m3)
    J, psrc, ptx = _solve(result.S, static["R"], static["U"], static["V"], static["T_lower"])
    return window, result.S, J, psrc, ptx


def main():
    validation = json.loads((OUT / "validation.json").read_text(encoding="utf-8"))
    assert validation["status"] == "PASS"
    d = np.load(OUT / "observables.npz", allow_pickle=False)
    cache = np.load(OUT / "static_7.npz", allow_pickle=False)
    case, profile = case_profile()
    times, freq = d["times_s"], d["frequency_hz"]
    assert len(times) == 160 and np.allclose(np.diff(times), .25, rtol=0, atol=1e-13)
    np.testing.assert_array_equal(freq, np.fft.fftshift(np.fft.fftfreq(160, .25)))
    np.testing.assert_array_equal(d["velocity_m_s"], [100., 60.])
    assert len(cache["new_indices"]) == 24
    assert np.max(cache["reflection_block_error"]) <= 2e-3
    assert np.max(cache["diagnostics"][:, :2]) <= 1e-8
    assert np.min(cache["match_height_km"]) > 0.
    np.testing.assert_allclose(cache["turn_heights_km"][:, 0]-cache["match_height_km"],
                               cache["match_gap_km"], atol=1e-11, rtol=0)

    max_replay = max_budget = max_parseval = max_mix = 0.
    for size in (5, 7):
        prefix = f"grid{size}_"
        static = {name: d[prefix+"static_"+name] for name in ("indices", "R", "R_full", "T_lower", "U", "V")}
        J, J0, delta = (d[prefix+name] for name in ("J", "J0", "delta_J"))
        source, transmitted = d[prefix+"P_source"], d[prefix+"P_transmitted"]
        np.testing.assert_allclose(J-J0[None, :, :], delta, atol=2e-12, rtol=0)
        for index in (0, 37, 83, 159):
            window, S, j, psrc, ptx = _direct_window(case, profile, static, size, times[index], d["velocity_m_s"])
            for a, b in ((j, J[index]), (psrc, source[index]), (ptx, transmitted[index])):
                error = float(np.max(abs(a-b)))
                max_replay = max(max_replay, error)
                np.testing.assert_allclose(a, b, atol=4e-11, rtol=0)
            if size == 7:
                n = size*size
                center = int(np.flatnonzero(np.all(window["indices"] == [0, 0], axis=1))[0])
                for k, pair in enumerate(d["cross_pairs"]):
                    out = int(np.flatnonzero(np.all(window["indices"] == pair, axis=1))[0])
                    np.testing.assert_allclose(S[2*out, 2*n+2*center],
                                               d["cross_bin_coefficients"][index, k], atol=3e-11, rtol=0)
        for a, b in zip(source, transmitted):
            error = float(np.linalg.norm(a-b, 2)/np.linalg.norm(a, 2))
            max_budget = max(max_budget, error)
            assert error <= 1e-8
        expected_total, expected_delta = _fft_power(J), _fft_power(delta)
        expected_background = _fft_power(np.broadcast_to(J0, J.shape))
        np.testing.assert_allclose(expected_total, d[prefix+"total_spectrum_W"], atol=2e-13, rtol=0)
        np.testing.assert_allclose(expected_delta, d[prefix+"delta_spectrum_W"], atol=2e-13, rtol=0)
        np.testing.assert_allclose(expected_background, d[prefix+"background_spectrum_W"], atol=2e-13, rtol=0)
        np.testing.assert_allclose(expected_total-expected_background-expected_delta,
                                   d[prefix+"interference_spectrum_W"], atol=2e-13, rtol=0)
        error = float(np.max(abs(np.sum(expected_total, axis=0)-np.mean(abs(J)**2, axis=0))))
        max_parseval = max(max_parseval, error)
        assert error <= 1e-10
        mean_source = np.mean(np.real(np.diagonal(source, axis1=1, axis2=2)), axis=0)
        np.testing.assert_allclose(expected_total/mean_source[None, None, :],
                                   d[prefix+"total_spectrum_per_source"], atol=2e-13, rtol=0)
        mix = np.array([1., 1j])/np.sqrt(2)
        np.testing.assert_allclose(d[prefix+"coherent_source_vector"], mix, atol=0, rtol=0)
        h = np.einsum("tij,j->ti", J, mix)
        p = np.real(np.einsum("i,tij,j->t", mix.conj(), source, mix))
        np.testing.assert_allclose(h, d[prefix+"coherent_J"], atol=2e-12, rtol=0)
        np.testing.assert_allclose(p, d[prefix+"coherent_P_source"], atol=2e-12, rtol=0)
        rx = np.sum(abs(h)**2, axis=1)
        np.testing.assert_allclose(rx, d[prefix+"coherent_P_RX_total"], atol=2e-12, rtol=0)
        matrix_rx = np.real(np.einsum("i,tij,j->t", mix.conj(), d[prefix+"P_RX_matrix"], mix))
        max_mix = max(max_mix, float(np.max(abs(rx-matrix_rx))))
        np.testing.assert_allclose(rx, matrix_rx, atol=2e-12, rtol=0)
        mixed_power = _fft_power(h)
        np.testing.assert_allclose(mixed_power, d[prefix+"coherent_total_spectrum_W"], atol=2e-13, rtol=0)
        np.testing.assert_allclose(mixed_power/np.mean(p), d[prefix+"coherent_total_spectrum_per_source"],
                                   atol=2e-13, rtol=0)
        np.testing.assert_allclose(np.sum(mixed_power, axis=0), np.mean(abs(h)**2, axis=0), atol=2e-12, rtol=0)

    J5, J7 = d["grid5_J"], d["grid7_J"]
    jerror = max(float(np.linalg.norm(a-b, 2)/np.linalg.norm(b, 2)) for a, b in zip(J5, J7))
    assert jerror <= 2e-3
    for label in ("total", "delta"):
        a, b = d[f"grid5_{label}_spectrum_per_source"], d[f"grid7_{label}_spectrum_per_source"]
        mask = (np.maximum(a, b) >= 1e-8) & (freq[:, None, None] != 0.)
        rel = abs(a-b)/np.maximum(b, 1e-30)
        assert np.any(mask) and np.max(rel[mask]) <= .1
    np.testing.assert_allclose(d["reverse_J"], J7[(-np.arange(len(times))) % len(times)], atol=1e-10, rtol=0)
    np.testing.assert_allclose(d["stationary_J"], np.broadcast_to(d["stationary_J"][0], J7.shape), atol=1e-12, rtol=0)
    np.testing.assert_allclose(d["zero_perturbation_J"], np.broadcast_to(d["grid7_J0"], J7.shape), atol=1e-10, rtol=0)
    np.testing.assert_allclose(d["fine_J"][::2], J7, atol=1e-10, rtol=0)
    cross_power = _fft_power(d["cross_bin_coefficients"])
    np.testing.assert_allclose(cross_power, d["cross_bin_power"], atol=2e-13, rtol=0)
    np.testing.assert_array_equal(freq[np.argmax(cross_power, axis=0)], d["cross_expected_hz"])
    payload = {"status": "PASS", "metrics": {"direct_window_replay_max": max_replay,
               "power_budget_matrix_relative": max_budget, "parseval_absolute_W": max_parseval,
               "coherent_rx_matrix_absolute_W": max_mix, "Jones_5_to_7_relative": jerror}}
    (OUT / "replay_validation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Moving-irregularity S4g replay PASS")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "replay_validation.json").write_text(json.dumps({"status": "FAIL", "detail": repr(exc)}, indent=2),
                                                    encoding="utf-8")
        print("Moving-irregularity S4g replay FAIL: " + repr(exc))
        raise
