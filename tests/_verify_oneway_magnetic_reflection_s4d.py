"""Replay controlled O/X results, including actual feedback leakage."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.constants import c
from scipy.integrate import quad
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.vector_pe_3d import cold_plasma_dielectric_tensor
from ray_wave_oneway.magnetic_reference import layered_reflection_reference


ROOT = Path(__file__).resolve().parents[1] / "output2" / "ray_wave_oneway" / "s4" / "magnetized_reflection"


def _independent_x_correction(data, params):
    """Differentiate the actual dielectric tensor, not the main-chain formulas."""
    frequency = params["frequency_hz"]
    k0 = 2 * np.pi * frequency / c
    ku = float(data["carrier_kuv_rad_m"][0])
    ne0 = float(data["background_Ne_m3"])
    ne_gradient = params["upper_n2_slope_per_km"] * frequency**2 / params["plasma_coefficient"] / 1000
    B = np.array([0., 0., params["magnetic_field_v_T"]])

    def fg(z):
        eps = cold_plasma_dielectric_tensor(2*np.pi*frequency, ne0 + ne_gradient*z, B,
                                           plasma_coefficient=params["plasma_coefficient"])
        S = float(eps[0, 0].real)
        D = float((1j * eps[0, 1]).real)
        return (S*S-D*D)/S, ku*D/S

    i = int(np.flatnonzero(data["frequency_indices"][2, data["frequency_active"][2], 0] == 0)[0])
    approximate_turn = 1000 * float(data["frequency_reference_turn_height_km"][2, i])
    root = brentq(lambda z: k0*k0*fg(z)[0] - ku*ku,
                  approximate_turn - 100, approximate_turn + 100, xtol=1e-7)

    def values(z):
        F, g = fg(z)
        Fm, gm = fg(z - 1.0)
        Fp, gp = fg(z + 1.0)
        dF, dg = (Fp-Fm)/2, (gp-gm)/2
        return F, dF, -dg + (dF/F)*g

    _, turn_dF, turn_C = values(root)
    endpoint = 2*turn_C/np.sqrt(-k0*k0*turn_dF)

    def integrand(t):
        if t*t < 1e-6:
            return endpoint
        F, _, C = values(root-t*t)
        k2 = k0*k0*F-ku*ku
        return 2*t*C/np.sqrt(k2) if k2 > 0 else endpoint

    result, _ = quad(integrand, 0., np.sqrt(root), epsabs=2e-8, epsrel=2e-8, limit=100)
    return result, i


def _replay(branch):
    output = ROOT / branch
    d = np.load(output / "observables.npz", allow_pickle=False)
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    params = json.loads((output / "manifest.json").read_text(encoding="utf-8"))["parameters"]
    assert summary["status"] == "PASS" and summary["branch"] == branch
    assert summary["physical_Ne_fixed_across_frequency"]
    assert summary["delay_result_status"] == "UNRESOLVED_AT_20_HZ_SPAN"
    frequencies = d["frequencies_hz"]
    np.testing.assert_array_equal(frequencies - params["frequency_hz"], [-10., -5., 0., 5., 10.])
    np.testing.assert_allclose(d["frequency_density"], np.broadcast_to(d["frequency_density"][0],
                                                                     d["frequency_density"].shape), atol=0, rtol=0)
    max_leak = max_feedback = max_power = max_rx_reference = 0.0
    max_residual = max_phase = 0.0
    checks = 0

    def compare(prefix, idx):
        nonlocal max_leak, max_feedback, max_power, max_rx_reference, max_residual, max_phase, checks
        def get(name):
            a = d[prefix + name]
            return a if idx is None else a[idx]
        S, S0, R, Rref = get("S"), get("S0"), get("R"), get("R_reference")
        fwd, back, left = get("forward_ids"), get("backward_ids"), get("left_ids")
        drive, rx = get("drive"), get("rx")
        n = len(get("indices"))
        np.testing.assert_allclose(drive, get("source_full")[fwd], atol=0, rtol=0)
        np.testing.assert_allclose(rx, get("rx_full")[left], atol=0, rtol=0)
        canonical = get("R_canonical")
        uncorrected = get("R_canonical_uncorrected")
        corr = get("phase_correction_rad")
        phase = get("upper_phase")
        np.testing.assert_allclose(uncorrected, -1j*np.exp(1j*phase), atol=2e-12, rtol=0)
        np.testing.assert_allclose(canonical, uncorrected*np.exp(1j*corr), atol=2e-12, rtol=0)
        component = "h_v" if branch == "X" else "e_v"
        gauge = get("upper_forward_" + component) / get("upper_backward_" + component)
        np.testing.assert_allclose(R, canonical*gauge, atol=2e-12, rtol=0)
        np.testing.assert_allclose(Rref, get("R_reference_canonical")*gauge, atol=2e-12, rtol=0)
        np.testing.assert_allclose(get("R_uncorrected"), uncorrected*gauge, atol=2e-12, rtol=0)
        assert np.max(np.abs(canonical-get("R_reference_canonical"))) <= 2e-3
        max_residual = max(max_residual, float(np.max(get("upper_dispersion_residual"))),
                           float(np.max(get("lower_dispersion_residual"))))
        assert max_residual <= 1e-8
        values = {}
        for name, matrix, r in (("actual", S, R), ("background", S0, R), ("reference", S, Rref),
                                ("uncorrected", S, get("R_uncorrected"))):
            rr = matrix[np.ix_(2*n + fwd, 2*n + back)]
            lr = matrix[np.ix_(np.arange(2*n), 2*n + back)]
            op = np.eye(len(r)) - r[:, None] * rr
            a = np.linalg.solve(op, r*drive)
            b = rr @ a
            lower = lr @ a
            H = np.vdot(rx, lower[left] * np.exp(1j*get("lower_phase")))
            psrc = float(np.vdot(drive, drive).real + 2*np.vdot(drive, b).real)
            ptrans = float(np.vdot(lower, lower).real)
            residual = float(np.linalg.norm(op @ a-r*drive)/max(np.linalg.norm(r*drive), 1e-30))
            np.testing.assert_allclose(a, get(name + "_a"), atol=3e-12, rtol=0)
            np.testing.assert_allclose(H, get(name + "_H"), atol=3e-12, rtol=0)
            np.testing.assert_allclose(psrc, get(name + "_source_power"), atol=3e-12, rtol=0)
            assert psrc > 0 and abs(psrc-ptrans)/psrc <= 1e-8
            max_feedback = max(max_feedback, residual)
            max_power = max(max_power, abs(psrc-ptrans)/psrc)
            values[name] = H
            if name == "actual":
                # Use the actual closed-loop incident field, not just port labels
                # or an operator-level worst-case bound.
                full_upper = matrix[np.ix_(2*n + np.arange(2*n), 2*n + back)] @ a
                mask_lower = np.ones(2*n, dtype=bool)
                mask_upper = np.ones(2*n, dtype=bool)
                mask_lower[left] = False
                mask_upper[fwd] = False
                leak = float((np.linalg.norm(lower[mask_lower])**2 + np.linalg.norm(full_upper[mask_upper])**2)
                             / max(np.linalg.norm(a)**2, 1e-30))
                max_leak = max(max_leak, leak)
                assert leak <= 1e-10
            checks += 1
        max_rx_reference = max(max_rx_reference, abs(values["actual"]-values["reference"])/np.linalg.norm(drive))
        for j in range(len(R)):
            length = int(get("upper_rays_length")[j])
            xyz = get("upper_rays_trajectory_ecef_km")[j, :length]
            k = get("upper_rays_wavevector_ecef_rad_km")[j, :length]
            kt = k[0].copy()
            kt[0] = 0
            ray_phase = (get("upper_rays_action_rad")[j, length-1]
                         - np.dot(kt, xyz[-1]-d["upper_reference_ecef_km"]))
            max_phase = max(max_phase, abs(ray_phase-phase[j]))
            assert k[0, 0] > 0 and k[-1, 0] < 0
            np.testing.assert_allclose(ray_phase, phase[j], atol=2e-10, rtol=0)
            checks += 1
        return values["actual"]

    H = np.array([compare("frequency_", i) for i in range(5)])
    H7 = compare("grid7_", None)
    np.testing.assert_allclose(H, d["frequency_H_fixed_drive"], atol=3e-12, rtol=0)
    grid_error = float(abs(H[2]-H7) / max(abs(H[2]), 1e-8))
    assert grid_error <= 1e-3 and max_rx_reference <= 2e-3
    ref = float(d["reference_delay_s"])
    for step, hi, lo in ((10., 4, 0), (5., 3, 1)):
        observed = ref + np.angle(H[hi]*np.conj(H[lo])*np.exp(-1j*4*np.pi*step*ref))/(4*np.pi*step)
        np.testing.assert_allclose(observed, d[f"group_delay_{int(step)}hz_s"], atol=2e-14, rtol=0)
    assert abs(float(d["group_delay_10hz_s"])-float(d["group_delay_5hz_s"])) <= 1e-7
    center = int(np.flatnonzero(d["frequency_indices"][2, d["frequency_active"][2], 0] == 0)[0])
    assert abs(d["symmetry_canonical"]-d["frequency_R_canonical"][2, center]) <= 1e-6
    assert abs(d["symmetry_reference_canonical"]-d["frequency_R_reference_canonical"][2, center]) <= 1e-6
    reference = layered_reflection_reference(params["frequency_hz"], float(d["carrier_kuv_rad_m"][0]),
        float(d["background_Ne_m3"]), params["upper_n2_slope_per_km"]*params["frequency_hz"]**2
        /params["plasma_coefficient"], params["magnetic_field_v_T"], params["plasma_coefficient"], branch=branch)
    np.testing.assert_allclose(reference["r_canonical"], d["frequency_R_reference_canonical"][2, center],
                               atol=1e-10, rtol=0)
    metrics = {"actual_closed_loop_polarization_leakage": max_leak, "max_feedback_residual": max_feedback,
               "max_source_power_residual": max_power, "max_rx_reference_error_per_source": max_rx_reference,
               "max_AH_dispersion_residual": max_residual, "max_AH_phase_replay_error_rad": max_phase,
               "grid_5_to_7_relative_error": grid_error}
    if branch == "X":
        independent, i = _independent_x_correction(d, params)
        correction_difference = float(abs(independent-d["frequency_phase_correction_rad"][2, i]))
        assert correction_difference <= 2e-5
        assert float(d["reference_buffer_refinement_error"]) <= 1e-6
        metrics["independent_tensor_derivative_phase_difference_rad"] = correction_difference
    return checks, metrics


def main():
    try:
        result = {branch: _replay(branch) for branch in ("O", "X")}
        payload = {"status": "PASS", "branches": {key: {"checks": val[0], "metrics": val[1]}
                                                        for key, val in result.items()}}
        code = 0
    except Exception as exc:
        payload, code = {"status": "FAIL", "detail": repr(exc)}, 1
    (ROOT / "replay_validation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Magnetic reflection replay " + payload["status"] + (": " + payload["detail"] if code else ""))
    return code


if __name__ == "__main__":
    sys.exit(main())
