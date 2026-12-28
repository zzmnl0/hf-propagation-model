"""Replay actual frequency assets, coherent feedback and delay products for S4h."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ray_wave_oneway.doppler_static import case_profile, load_static5
from ray_wave_oneway.layered_reflection import layered_reflection_operator
from ray_wave_oneway.nonlinear_background import (_models, _physical_templates, _project,
                                                 _receiver_ports, _solve, _window)
from ray_wave_oneway.periodic import solve_periodic_slab
from ray_wave_oneway.stratified_transport import stratified_lower_transport
from ray_wave_oneway.two_transverse import BUFFER_KM, MATCH_GAP_KM, _port_overlap
from ray_wave_oneway.wideband_assets import ASSETS, OUT


def main():
    checks = {}
    def check(name, value, limit):
        value = float(value)
        checks[name] = {"value": value, "limit": limit,
                        "pass": bool(np.isfinite(value) and value <= limit)}
        print(f"{'PASS' if checks[name]['pass'] else 'FAIL'} {name}: {value:.8g} <= {limit:g}", flush=True)

    metadata = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    validation = json.loads((OUT / "validation.json").read_text(encoding="utf-8"))
    if (metadata["background_backend"] != "stratified_fullwave" or
            metadata["lower_backend"] != "planar_wkb" or metadata["frequency_interpolation"] or
            validation["status"] != "PASS"):
        raise ValueError("backend, actual-frequency or production validation mismatch")
    with np.load(OUT / "observables.npz", allow_pickle=False) as opened:
        d = {key: opened[key].copy() for key in opened.files}
    f = d["grid5_fine_frequency_hz"]
    np.testing.assert_array_equal(f, 10e6+312.5*(np.arange(256)-128))
    np.testing.assert_array_equal(d["grid5_coarse_frequency_hz"], f[::2])
    np.testing.assert_array_equal(d["grid3_coarse_frequency_hz"], f[::2])
    np.testing.assert_array_equal(d["grid5_coarse_J"], d["grid5_fine_J"][::2])
    c = np.array([1., 1j])/np.sqrt(2)
    np.testing.assert_array_equal(d["coherent_source_vector"], c)

    case, profile = case_profile()
    central_model = _models(case, 10e6, profile)["O"]
    central_window, _ = _window(case, central_model, 3, case.entrance, case.thickness_m)
    templates = _physical_templates(central_window, _receiver_ports(case, central_model, central_window))
    max_reflector, max_lower, max_solver, max_feedback, max_term = 0., 0., 0., 0., 0.
    max_window = max_project = 0.
    for index in (0, 128, 255):
        frequency = float(f[index])
        model = _models(case, frequency, profile)["O"]
        window, layer = _window(case, model, 5, case.entrance, case.thickness_m)
        receiver = _receiver_ports(case, model, window)
        with np.load(ASSETS / f"frequency_{index:03d}.npz", allow_pickle=False) as opened:
            a = {key: opened[key].copy() for key in opened.files}
        if float(a["frequency_hz"]) != frequency or str(a["backend"]) != "stratified_fullwave":
            raise ValueError("asset is not the claimed physical frequency and backend")
        pos = int(np.flatnonzero(np.all(window["indices"] == [0, 0], axis=1))[0])
        slab, kt = window["slabs"][pos], window["tangent_k_rad_m"][pos]
        turn = layered_reflection_operator(frequency, *kt, None, None, case.magnetic_field_v_T,
                                           case.plasma_coefficient, start_height_km=0.,
                                           match_gap_km=MATCH_GAP_KM, evanescent_buffer_km=BUFFER_KM,
                                           step_m=10., ne_profile=profile)
        to_full = _port_overlap(turn["ports"].forward, slab.right_ports.forward, 1)
        from_full = _port_overlap(slab.right_ports.backward, turn["ports"].backward, -1)
        sl = slice(2*pos, 2*pos+2)
        max_reflector = max(max_reflector, float(np.linalg.norm(from_full @ turn["R"] @ to_full-
                                                                 a["grid5_R"][sl, sl], 2)))
        low = stratified_lower_transport(case, frequency, *kt, receiver[pos], slab.left_ports, model=model)
        lower = d["grid5_fine_T_lower"][index]
        max_lower = max(max_lower, float(np.linalg.norm(low["T_lower"]-lower[sl, sl], 2)))
        for side, key in (("source", "U"), ("receiver", "V")):
            max_project = max(max_project, float(np.max(abs(_project(window, receiver, templates, side)-
                                                            a["grid5_"+key]))))
        if index == 128:
            u = np.arange(5)*case.period_u_m/5
            v = np.arange(5)*case.period_v_m/5
            ne = layer.Ne_m3*(1+case.irregularity_fraction*np.cos(2*np.pi*u/case.period_u_m)[:, None]
                              + .03*np.cos(2*np.pi*v/case.period_v_m)[None, :])
            actual = solve_periodic_slab(window, layer, ne, background_ne_m3=layer.Ne_m3)
            max_window = max(float(np.max(abs(actual.S-a["grid5_S"]))),
                             float(np.max(abs(actual.S0-a["grid5_S0"]))))
        S, S0, R, U, V = (a["grid5_"+key] for key in ("S", "S0", "R", "U", "V"))
        direct = _solve(S, R, U, V, lower)
        background = _solve(S0, R, U, V, lower)
        max_solver = max(max_solver, float(np.max(abs(direct["J"]-d["grid5_fine_J"][index]))),
                         float(np.max(abs(background["J"]-d["grid5_fine_J0"][index]))),
                         float(np.max(abs(direct["P_source"]-d["grid5_fine_P_source"][index]))))
        m = R.shape[0]
        feedback = R @ S[m:, m:]
        max_feedback = max(max_feedback, float(np.max(abs(feedback-d["grid5_fine_feedback"][index]))))
        amplitude = R @ U
        receiver_operator = V.conj().T @ lower @ S[:m, m:]
        terms = []
        for _ in range(4):
            terms.append(receiver_operator @ amplitude)
            amplitude = feedback @ amplitude
        max_term = max(max_term, float(np.max(abs(np.asarray(terms)-d["grid5_fine_terms"][index]))))
        with np.load(OUT / f"refinement_{index:03d}.npz", allow_pickle=False) as refined:
            j5 = _solve(S, refined["R_5m"], U, V, lower)["J"]
            np.testing.assert_allclose(j5, refined["J_5m"], rtol=0, atol=2e-11)
            if np.linalg.norm(j5-direct["J"], 2)/np.linalg.norm(j5, 2) > 2e-3:
                raise ValueError("fullwave refinement exceeds its required bound")
    check("direct_reflector_replay", max_reflector, 2e-11)
    check("direct_lower_replay", max_lower, 2e-11)
    check("actual_window_replay", max_window, 2e-11)
    check("fixed_physical_port_projection", max_project, 2e-11)
    check("Jones_source_background_replay", max_solver, 2e-11)
    check("feedback_operator_replay", max_feedback, 2e-11)
    check("neumann_term_replay", max_term, 2e-11)

    ah, _ = load_static5(case, profile)
    lower = d["grid5_fine_T_lower"][128]
    lower_ah = max(np.linalg.norm(lower[2*i:2*i+2, 2*i:2*i+2]-
                                  ah["grid5_T_lower"][2*i:2*i+2, 2*i:2*i+2], 2)
                   for i in range(25))
    check("lower_vs_actual_AH", lower_ah, 1e-5)
    check("grid3_to_grid5_response", max(np.linalg.norm(a-b, 2)/np.linalg.norm(b, 2)
                                         for a, b in zip(d["grid3_coarse_J"], d["grid5_coarse_J"])), 2e-3)
    max_parseval = max_interference = max_reconstruction = max_normalization = 0.
    for grid in ("grid5_fine", "grid5_coarse", "grid3_coarse"):
        freq, j, j0, psrc = (d[grid+"_"+name] for name in ("frequency_hz", "J", "J0", "P_source"))
        np.testing.assert_allclose(d[grid+"_DeltaJ"], j-j0, rtol=0, atol=1e-13)
        source = np.einsum("i,fij,j->f", c.conj(), psrc, c).real
        response = np.einsum("fij,j->fi", j, c)
        for window in ("rectangular", "hann"):
            prefix = grid+"_"+window+"_"
            w = np.ones(len(freq)) if window == "rectangular" else .5-.5*np.cos(2*np.pi*np.arange(len(freq))/len(freq))
            np.testing.assert_allclose(d[prefix+"window"], w, rtol=0, atol=1e-14)
            denom = np.mean(w*w*source)
            max_normalization = max(max_normalization, abs(denom-float(d[prefix+"weighted_source_power_mean_W"])))
            pulse = d[prefix+"total_pulse"]
            expected = np.mean(w*w*np.sum(abs(response)**2, axis=1))
            max_parseval = max(max_parseval, abs(np.sum(abs(pulse)**2)-expected)/expected)
            background, delta = d[prefix+"background_pulse"], d[prefix+"delta_pulse"]
            expected_cross = 2*np.real(np.sum(background.conj()*delta, axis=1))/denom
            max_interference = max(max_interference, float(np.max(abs(expected_cross-d[prefix+"interference_energy_per_source_bin"]))))
            terms, remainder = d[prefix+"term_pulse"], d[prefix+"remainder_pulse"]
            max_reconstruction = max(max_reconstruction, float(np.max(abs(pulse-terms.sum(axis=1)-remainder))))
    check("window_source_normalization", max_normalization, 1e-12)
    check("real_product_parseval", max_parseval, 1e-10)
    check("background_delta_interference", max_interference, 1e-12)
    check("neumann_pulse_reconstruction", max_reconstruction, 1e-11)

    prefix = "grid5_coarse_hann_"
    freq = d["grid5_coarse_frequency_hz"]
    delay = d[prefix+"delay_s"]
    response = np.einsum("fij,j->fi", d["grid5_coarse_J"], c)
    reference = float(d[prefix+"reference_delay_s"])
    offsets = freq-10e6
    weighted = d[prefix+"window"][:, None]*response*np.exp(-2j*np.pi*offsets*reference)[:, None]
    direct_dft = np.exp(-2j*np.pi*np.outer(delay-reference, offsets)) @ weighted/len(freq)
    check("actual_complex_direct_DFT", np.max(abs(direct_dft-d[prefix+"total_pulse"])), 1e-10)
    coarse_delay = d["grid5_coarse_hann_delay_s"]
    fine_delay = d["grid5_fine_hann_delay_s"]
    check("half_step_common_time_alignment", np.max(abs(coarse_delay-fine_delay[:128])), 1e-14)
    fine_power = d["grid5_fine_hann_total_energy_per_source_bin"]
    check("hann_outside_coarse_period", sum(fine_power[128:])/sum(fine_power), 1e-6)
    for window in ("rectangular", "hann"):
        coarse_prefix, fine_prefix = "grid5_coarse_"+window+"_", "grid5_fine_"+window+"_"
        coarse_pulse = d[coarse_prefix+"total_pulse"]
        fine_pulse = d[fine_prefix+"total_pulse"]
        folded = fine_pulse[:128]+fine_pulse[128:]
        check(window+"_complex_folding", np.max(abs(coarse_pulse-folded)), 1e-10)
        folded_power = np.sum(abs(folded)**2, axis=1)/float(d[coarse_prefix+"weighted_source_power_mean_W"])
        check(window+"_folded_power", np.max(abs(d[coarse_prefix+"total_energy_per_source_bin"]-folded_power)), 1e-10)
    status = "PASS" if all(row["pass"] for row in checks.values()) else "FAIL"
    (OUT / "replay_validation.json").write_text(json.dumps({"status": status, "metrics": checks}, indent=2), encoding="utf-8")
    print(f"Wideband-delay S4h replay {status}", flush=True)
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "replay_validation.json").write_text(json.dumps({"status": "FAIL", "error": repr(exc)}, indent=2), encoding="utf-8")
        print(f"Wideband-delay S4h replay FAIL: {exc}", flush=True)
        raise
