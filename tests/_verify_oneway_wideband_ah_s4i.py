"""Reproduce S4i AH hybrid reflection, power, delay and fullwave comparison."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from ray_wave_oneway.doppler_static import case_profile
from ray_wave_oneway.layered_reflection import layered_reflection_operator
from ray_wave_oneway.nonlinear_background import _models, _rephase_error, _solve, _window
from ray_wave_oneway.reflection_transport import transport_to_match
from ray_wave_oneway.stratified_upper import stratified_upper_transport
from ray_wave_oneway.wideband import SOLUTIONS as FULL_SOLUTIONS
from ray_wave_oneway.wideband_assets import ASSETS as FULL_ASSETS
from ray_wave_oneway.wideband_ah import _matched_ports
from ray_wave_oneway.wideband_ah_assets import OUT, TURN_ASSETS


def main():
    checks = {}
    def check(name, value, limit):
        value = float(value)
        checks[name] = {"value": value, "limit": limit,
                        "pass": bool(np.isfinite(value) and value <= limit)}
        print(f"{'PASS' if checks[name]['pass'] else 'FAIL'} {name}: {value:.8g} <= {limit:g}", flush=True)

    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    validation = json.loads((OUT / "validation.json").read_text(encoding="utf-8"))
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    if (manifest["background_backend"] != "planar_ah_hamiltonian_local_maxwell" or
            manifest["formal_upper_overlap_samples"] != 201 or manifest["formal_upper_quadrature_order"] != 4 or
            manifest["frequency_interpolation"] or validation["status"] != "PASS"):
        raise ValueError("production backend, numerical settings or validation mismatch")
    with np.load(OUT / "observables.npz", allow_pickle=False) as item:
        d = {key: item[key].copy() for key in item.files}
    frequencies = d["grid5_fine_frequency_hz"]
    np.testing.assert_array_equal(frequencies, 10e6+312.5*(np.arange(256)-128))
    np.testing.assert_array_equal(d["grid5_coarse_frequency_hz"], frequencies[::2])
    np.testing.assert_array_equal(d["grid3_coarse_frequency_hz"], frequencies[::2])
    np.testing.assert_array_equal(d["fullwave_grid5_fine_frequency_hz"], frequencies)
    np.testing.assert_array_equal(d["grid5_coarse_J"], d["grid5_fine_J"][::2])
    c = np.array([1., 1j])/np.sqrt(2.)
    np.testing.assert_array_equal(d["coherent_source_vector"], c)

    max_r, max_diag, max_rx_source = 0., 0., 0.
    for index in range(256):
        with np.load(FULL_ASSETS / f"frequency_{index:03d}.npz", allow_pickle=False) as item:
            full = item["grid5_R"]
            source = item["grid5_U"]
            if float(item["frequency_hz"]) != frequencies[index]:
                raise ValueError("fullwave asset frequency mismatch")
        hybrid = d["grid5_fine_R"][index]
        error = np.array([np.linalg.norm(hybrid[2*i:2*i+2, 2*i:2*i+2]-
                                         full[2*i:2*i+2, 2*i:2*i+2], 2) for i in range(25)])
        max_r = max(max_r, float(np.max(error)))
        max_diag = max(max_diag, float(np.max(abs(error-d["grid5_fine_R_vs_fullwave_block_error"][index]))))
        max_rx_source = max(max_rx_source, float(np.linalg.norm(d["grid5_fine_J"][index]-
                                    d["fullwave_grid5_fine_J"][index], 2)/np.linalg.norm(source, 2)))
    check("all_frequency_Rhyb_vs_fullwave", max_r, 2e-3)
    check("all_frequency_recorded_R_error", max_diag, 1e-13)
    check("all_frequency_Jones_vs_fullwave_per_source", max_rx_source, 2e-3)

    case, profile = case_profile()
    max_upper = max_product = max_feedback = max_lower = max_rephase = max_refine = max_neumann = 0.
    for index in (0, 128, 255):
        frequency = float(frequencies[index])
        with np.load(FULL_ASSETS / f"frequency_{index:03d}.npz", allow_pickle=False) as item:
            a = {key: item[key].copy() for key in item.files}
        with np.load(TURN_ASSETS / f"turn_{index:03d}.npz", allow_pickle=False) as item:
            turn = {key: item[key].copy() for key in item.files}
        with np.load(FULL_SOLUTIONS / f"solution_{index:03d}.npz", allow_pickle=False) as item:
            lower = item["grid5_T_lower"].copy()
        models = _models(case, frequency, profile)
        window, _ = _window(case, models["O"], 5, case.entrance, case.thickness_m)
        i = int(np.flatnonzero(np.all(window["indices"] == [0, 1], axis=1))[0])
        kt, height = turn["kt_rad_m"][i], float(turn["match_height_km"][i])
        ports = _matched_ports(case, profile, frequency, height, *kt, turn, i)
        upper = stratified_upper_transport(case, frequency, *kt, height, window["slabs"][i].right_ports,
                                            ports, model=models["O"], overlap_samples=201, quadrature_order=4)
        max_upper = max(max_upper, float(np.linalg.norm(upper["T_up"]-d["grid5_fine_T_up"][index, i], 2)),
                        float(np.linalg.norm(upper["T_down"]-d["grid5_fine_T_down"][index, i], 2)))
        R = d["grid5_fine_R"][index]
        block = upper["T_down"] @ turn["R_turn"][i] @ upper["T_up"]
        max_product = max(max_product, float(np.linalg.norm(block-R[2*i:2*i+2, 2*i:2*i+2], 2)))
        refined = layered_reflection_operator(frequency, *kt, None, None, case.magnetic_field_v_T,
                                               case.plasma_coefficient, match_gap_km=3.,
                                               evanescent_buffer_km=.75, step_m=5., ne_profile=profile)
        max_refine = max(max_refine, float(np.linalg.norm(refined["R"]-turn["R_turn"][i], 2)))
        max_lower = max(max_lower, float(np.max(abs(lower-d["grid5_fine_T_lower"][index]))))
        S, S0, U, V = (a["grid5_"+name] for name in ("S", "S0", "U", "V"))
        actual, background = _solve(S, R, U, V, lower), _solve(S0, R, U, V, lower)
        max_feedback = max(max_feedback, float(np.max(abs(actual["J"]-d["grid5_fine_J"][index]))),
                           float(np.max(abs(background["J"]-d["grid5_fine_J0"][index]))),
                           float(np.max(abs(actual["P_source"]-d["grid5_fine_P_source"][index]))))
        m = R.shape[0]
        F, amplitude = R @ S[m:, m:], R @ U
        receive = V.conj().T @ lower @ S[:m, m:]
        terms = []
        for _ in range(4):
            terms.append(receive @ amplitude)
            amplitude = F @ amplitude
        max_neumann = max(max_neumann, float(np.max(abs(np.asarray(terms)-d["grid5_fine_terms"][index]))))
        max_rephase = max(max_rephase, _rephase_error(S, R, U, V, lower, actual["J"]))
    check("upper_201_four_gauss_replay", max_upper, 1e-10)
    check("turn_upper_block_composition", max_product, 1e-10)
    check("turn_10m_vs_5m", max_refine, 1e-5)
    check("reused_lower_exact", max_lower, 1e-13)
    check("recomputed_J_J0_and_Psrc", max_feedback, 1e-10)
    check("neumann_frequency_terms_replay", max_neumann, 1e-10)
    check("window_and_RX_port_rephasing", max_rephase, 1e-9)

    max_ah = 0.
    for anchor in summary["AH_actual_ECEF_anchor_results"]:
        qu, qv = anchor["q"]
        path = OUT / f"anchor_{anchor['index']:03d}_{qu:+d}_{qv:+d}.npz"
        with np.load(path, allow_pickle=False) as item:
            max_ah = max(max_ah, float(np.linalg.norm(item["AH_T_up"]-item["batch_T_up"], 2)),
                         float(np.linalg.norm(item["AH_T_down"]-item["batch_T_down"], 2)))
    check("actual_ECEF_AH_transport_anchors", max_ah, 1e-4)

    # Re-trace a difficult center-frequency actual ECEF AH ray independently.
    index, qu, qv = 128, -1, 1
    with np.load(TURN_ASSETS / f"turn_{index:03d}.npz", allow_pickle=False) as item:
        turn = {key: item[key].copy() for key in item.files}
    models = _models(case, float(frequencies[index]), profile)
    window, _ = _window(case, models["O"], 5, case.entrance, case.thickness_m)
    i = int(np.flatnonzero(np.all(window["indices"] == [qu, qv], axis=1))[0])
    kt, height = turn["kt_rad_m"][i], float(turn["match_height_km"][i])
    ports = _matched_ports(case, profile, float(frequencies[index]), height, *kt, turn, i)
    ray = transport_to_match(case, float(frequencies[index]), *kt, height, window["slabs"][i].right_ports,
                             ports, models=models, overlap_samples=201, max_step_km=.25)
    independent_ah = max(np.linalg.norm(ray["T_up"]-d["grid5_fine_T_up"][index, i], 2),
                         np.linalg.norm(ray["T_down"]-d["grid5_fine_T_down"][index, i], 2))
    check("independent_actual_ECEF_AH_retrace", independent_ah, 1e-4)

    max_parseval = max_interference = max_alias = max_full_L2 = max_dft = 0.
    for grid in ("grid5_fine", "grid5_coarse", "grid3_coarse"):
        f, j, j0, psrc = (d[grid+"_"+name] for name in ("frequency_hz", "J", "J0", "P_source"))
        np.testing.assert_allclose(d[grid+"_DeltaJ"], j-j0, rtol=0, atol=1e-13)
        source = np.einsum("i,fij,j->f", c.conj(), psrc, c).real
        response = np.einsum("fij,j->fi", j, c)
        for window in ("rectangular", "hann"):
            prefix = grid+"_"+window+"_"
            w = np.ones(len(f)) if window == "rectangular" else .5-.5*np.cos(2*np.pi*np.arange(len(f))/len(f))
            denom = np.mean(w*w*source)
            np.testing.assert_allclose(denom, d[prefix+"weighted_source_power_mean_W"], rtol=0, atol=1e-12)
            pulse = d[prefix+"total_pulse"]
            expected = np.mean(w*w*np.sum(abs(response)**2, axis=1))
            max_parseval = max(max_parseval, abs(np.sum(abs(pulse)**2)-expected)/expected)
            bg, delta = d[prefix+"background_pulse"], d[prefix+"delta_pulse"]
            cross = 2*np.real(np.sum(bg.conj()*delta, axis=1))/denom
            max_interference = max(max_interference, float(np.max(abs(cross-d[prefix+"interference_energy_per_source_bin"]))))
            if grid.startswith("grid5_"):
                other_prefix = "fullwave_"+grid+"_"
                full_psrc = d[other_prefix+"P_source"]
                full_source = np.einsum("i,fij,j->f", c.conj(), full_psrc, c).real
                full_denom = np.mean(w*w*full_source)
                full_pulse = d["fullwave_"+prefix+"total_pulse"]
                ah_norm, full_norm = pulse/np.sqrt(denom), full_pulse/np.sqrt(full_denom)
                max_full_L2 = max(max_full_L2, float(np.linalg.norm(ah_norm-full_norm)/np.linalg.norm(full_norm)))
            if grid == "grid5_coarse":
                offsets = f-10e6
                tau = d[prefix+"delay_s"]
                ref = float(d[prefix+"reference_delay_s"])
                weighted = w[:, None]*response*np.exp(-2j*np.pi*offsets*ref)[:, None]
                direct = np.exp(-2j*np.pi*np.outer(tau-ref, offsets)) @ weighted/len(f)
                max_dft = max(max_dft, float(np.max(abs(direct-pulse))))
    for window in ("rectangular", "hann"):
        coarse = d["grid5_coarse_"+window+"_total_pulse"]
        fine = d["grid5_fine_"+window+"_total_pulse"]
        max_alias = max(max_alias, float(np.max(abs(coarse-fine[:128]-fine[128:]))))
    check("source_power_normalized_parseval", max_parseval, 1e-10)
    check("background_scattering_interference", max_interference, 1e-12)
    check("actual_complex_direct_DFT", max_dft, 1e-10)
    check("coarse_fine_complex_alias", max_alias, 1e-10)
    check("normalized_pulse_L2_vs_fullwave", max_full_L2, 2e-3)
    f = 10e6+625*(np.arange(128)-64)
    known_delay = .0004875
    response = np.exp(2j*np.pi*(f-10e6)*known_delay)
    ref = 1/(2*625.)
    pulse = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(response*np.exp(-2j*np.pi*(f-10e6)*ref))))/128
    delay = np.fft.fftshift(np.fft.fftfreq(128, d=625.))+ref
    check("known_positive_delay_sign", abs(delay[np.argmax(abs(pulse))]-known_delay), 1e-14)
    status = "PASS" if all(row["pass"] for row in checks.values()) else "FAIL"
    (OUT / "replay_validation.json").write_text(json.dumps({"status": status, "metrics": checks}, indent=2), encoding="utf-8")
    print(f"Wideband AH S4i replay {status}", flush=True)
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "replay_validation.json").write_text(json.dumps({"status": "FAIL", "error": repr(exc)}, indent=2), encoding="utf-8")
        print(f"Wideband AH S4i replay FAIL: {exc}", flush=True)
        raise
