"""Replay saved O/X Jones matrices, physical fields and actual AH paths."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from scipy.constants import c
from scipy.integrate import quad

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.vector_pe_3d import cold_plasma_dielectric_tensor
from ray_wave_oneway.reflection import ReflectionCase, _context


ROOT = (Path(__file__).resolve().parents[1] / "output2" / "ray_wave_oneway" / "s4"
        / "two_transverse_reflection")


def _overlap(port, electric, magnetic):
    return .25 * (np.cross(port.electric_suv.conj(), magnetic)
                  + np.cross(electric, port.magnetic_suv.conj()))[0]


def _templates_from_fields(d, window, kind):
    result = np.zeros((2*len(window["indices"]), 2), dtype=complex)
    for branch_index, label in enumerate(("O", "X")):
        prefix = f"template_{kind}_{label}_"
        indices = d[prefix+"indices"]
        lookup = {tuple(pair): i for i, pair in enumerate(indices)}
        for i, pair in enumerate(window["indices"]):
            j = lookup.get(tuple(pair))
            if j is None:
                continue
            slab = window["slabs"][i]
            ports = slab.right_ports.forward if kind == "source" else slab.left_ports.backward
            sign = 1 if kind == "source" else -1
            for p, port in enumerate(ports):
                result[2*i+p, branch_index] = sign * _overlap(
                    port, d[prefix+"electric"][j], d[prefix+"magnetic"][j])
    return result


def _solve(S, R, U, V, phase):
    m = R.shape[0]
    rr, lr = S[m:, m:], S[:m, m:]
    A = np.linalg.solve(np.eye(m)-R @ rr, R @ U)
    B, L = rr @ A, lr @ A
    J = V.conj().T @ (np.exp(1j*phase)[:, None] * L)
    source = U.conj().T @ U + U.conj().T @ B + B.conj().T @ U
    transmitted = L.conj().T @ L
    return A, B, L, J, source, transmitted


def _rephase(S, R, U, V, phase):
    # An independent phase pattern from the production control.
    m = len(phase)
    k = np.arange(m)
    f = np.exp(1j*(.29+.21*k))
    b = np.exp(1j*(-.71+.11*k))
    l = np.exp(1j*(.16-.05*k))
    sprime = np.zeros_like(S)
    sprime[m:, m:] = f.conj()[:, None]*S[m:, m:]*b[None, :]
    sprime[:m, m:] = l.conj()[:, None]*S[:m, m:]*b[None, :]
    rprime = b.conj()[:, None]*R*f[None, :]
    return _solve(sprime, rprime, f.conj()[:, None]*U, l.conj()[:, None]*V, phase)[3]


def _ray_checks(get, origin, receiver):
    indices = get("indices")
    n = len(indices)
    max_plane = max_phase = 0.
    for group in ("up_rays", "down_rays", "lower_rays"):
        for j in range(2*n):
            count = int(get(group+"_length")[j])
            assert count >= 2
            trajectory = get(group+"_trajectory_ecef_km")[j, :count]
            k = get(group+"_wavevector_ecef_rad_km")[j, :count]
            action = get(group+"_action_rad")[j, :count]
            height = get("match_height_km")[j//2]
            expected = (origin[0]+height if group == "up_rays"
                        else origin[0] if group == "down_rays" else receiver[0])
            max_plane = max(max_plane, abs(float(trajectory[-1, 0]-expected)))
            assert abs(trajectory[-1, 0]-expected) <= 1e-6
            kt = k[0].copy()
            kt[0] = 0.
            if group == "lower_rays":
                phase = action[-1]-np.dot(kt, trajectory[-1]-receiver)
                max_phase = max(max_phase, abs(float(phase-get("lower_phase")[j])))
                assert abs(phase-get("lower_phase")[j]) <= 1e-9
            else:
                z = trajectory[:, 0]-origin[0]
                plane_phase = action-(trajectory-origin) @ kt
                if z[-1] < z[0]:
                    z, plane_phase = z[::-1], plane_phase[::-1]
                z, keep = np.unique(z, return_index=True)
                heights = get("sample_heights_km")[j//2]
                if group == "down_rays":
                    heights = heights[::-1]
                replay = np.interp(heights, z, plane_phase[keep])
                name = "upward_action_samples_rad" if group == "up_rays" else "downward_action_samples_rad"
                delta = float(np.max(np.abs(replay-get(name)[j//2, j%2])))
                max_phase = max(max_phase, delta)
                assert delta <= 1e-9
    return max_plane, max_phase


def _independent_x_phase(case, height_km):
    """Differentiate the physical dielectric tensor for the truncated C/K phase."""
    frequency = case.frequency_hz
    gradient_m = case.upper_n2_slope_per_km * frequency**2 / case.plasma_coefficient / 1000
    B = np.array([0., 0., case.magnetic_field_v_T])
    ku = float(case.carrier[0])
    k0 = 2*np.pi*frequency/c

    def fg(z):
        eps = cold_plasma_dielectric_tensor(2*np.pi*frequency, case.background_Ne_m3+gradient_m*z,
                                           B, plasma_coefficient=case.plasma_coefficient)
        S = float(eps[0, 0].real)
        D = float((1j*eps[0, 1]).real)
        return (S*S-D*D)/S, ku*D/S

    def integrand(z):
        F, g = fg(z)
        Fm, gm = fg(z-1.)
        Fp, gp = fg(z+1.)
        dF, dg = (Fp-Fm)/2, (gp-gm)/2
        return (-dg+dF*g/F)/np.sqrt(k0*k0*F-ku*ku)
    return float(quad(integrand, 0., 1000*height_km, epsabs=2e-9, epsrel=2e-9)[0])


def main():
    d = np.load(ROOT / "observables.npz", allow_pickle=False)
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    validation = json.loads((ROOT / "validation.json").read_text(encoding="utf-8"))
    assert validation["status"] == "PASS"
    case = ReflectionCase(**manifest["parameters"])
    np.testing.assert_array_equal(d["frequencies_hz"]-case.frequency_hz, [-10., 0., 10.])
    assert manifest["numerics"]["match_gap_km"] == 3.
    assert manifest["numerics"]["overlap_samples"] == 101
    maxima = {"reflection_block_error": 0., "rx_reference_error_per_source": 0.,
              "power_matrix_residual": 0., "rephase_error": 0.,
              "AH_plane_error_km": 0., "AH_action_replay_error_rad": 0.}
    actual_jones = []
    for prefix, index, size, frequency in [
            *(('frequency_', i, 3, f) for i, f in enumerate(d["frequencies_hz"])),
            ('grid5_', None, 5, case.frequency_hz)]:
        def get(name):
            value = d[prefix+name]
            return value if index is None else value[index]
        window = _context(case, size, float(frequency))[2]
        U, V = get("U"), get("V")
        np.testing.assert_allclose(U, _templates_from_fields(d, window, "source"), atol=2e-12, rtol=0)
        np.testing.assert_allclose(V, _templates_from_fields(d, window, "receiver"), atol=2e-12, rtol=0)
        S, S0, Su, R, Rfull = (get(name) for name in ("S", "S0", "S_u", "R", "R_full"))
        n = len(get("indices"))
        for i in range(n):
            sl = slice(2*i, 2*i+2)
            calculated = get("T_down")[i] @ get("R_turn")[i] @ get("T_up")[i]
            np.testing.assert_allclose(R[sl, sl], calculated, atol=2e-12, rtol=0)
            for key in ("T_up", "T_down"):
                q = get(key)[i]
                np.testing.assert_allclose(q.conj().T @ q, np.eye(2), atol=1e-10, rtol=0)
            error = float(np.linalg.norm(R[sl, sl]-Rfull[sl, sl], 2))
            maxima["reflection_block_error"] = max(maxima["reflection_block_error"], error)
            assert error <= 2e-3
            assert abs(get("turn_heights_km")[i, 0]-get("match_height_km")[i]-3.) < 1e-10
        for name, matrix, reflection in (("actual", S, R), ("background", S0, R),
                                          ("u_control", Su, R), ("full_reference", S, Rfull)):
            replay = _solve(matrix, reflection, U, V, get("lower_phase"))
            for value, key in zip(replay, ("A", "B", "L", "J", "P_source", "P_transmitted")):
                np.testing.assert_allclose(value, get(name+"_"+key), atol=5e-11, rtol=0)
            source, transmitted = replay[-2:]
            np.testing.assert_allclose(source, source.conj().T, atol=1e-11, rtol=0)
            assert np.min(np.linalg.eigvalsh(source)) > 0
            power_error = float(np.linalg.norm(source-transmitted, 2)/np.linalg.norm(source, 2))
            maxima["power_matrix_residual"] = max(maxima["power_matrix_residual"], power_error)
            assert power_error <= 1e-8
        actual, reference = get("actual_J"), get("full_reference_J")
        reference_error = float(np.linalg.norm(actual-reference, 2)/np.linalg.norm(U, 2))
        maxima["rx_reference_error_per_source"] = max(maxima["rx_reference_error_per_source"], reference_error)
        assert reference_error <= 2e-3
        phase_error = float(np.linalg.norm(_rephase(S, R, U, V, get("lower_phase"))-actual, 2)
                            / np.linalg.norm(U, 2))
        maxima["rephase_error"] = max(maxima["rephase_error"], phase_error)
        assert phase_error <= 1e-9
        plane, action = _ray_checks(get, d["upper_origin_ecef_km"], d["receiver_origin_ecef_km"])
        maxima["AH_plane_error_km"] = max(maxima["AH_plane_error_km"], plane)
        maxima["AH_action_replay_error_rad"] = max(maxima["AH_action_replay_error_rad"], action)
        actual_jones.append(actual)
    grid_error = float(np.linalg.norm(actual_jones[1]-actual_jones[-1])/np.linalg.norm(actual_jones[-1]))
    assert grid_error <= 2e-3
    np.testing.assert_allclose(d["zero_S"], d["frequency_S0"][1], atol=1e-12, rtol=0)
    np.testing.assert_allclose(d["zero_J"], d["frequency_background_J"][1], atol=1e-12, rtol=0)
    ci = int(np.flatnonzero(np.all(d["frequency_indices"][1] == [0, 0], axis=1))[0])
    independent_phase = _independent_x_phase(case, float(d["frequency_match_height_km"][1, ci]))
    phase_error = abs(np.angle(np.exp(1j*(d["geometric_phase_x_rad"]-independent_phase))))
    assert phase_error <= 1e-5
    maxima["independent_x_geometric_phase_error_rad"] = float(phase_error)
    assert np.min(d["cross_v_cross_OX_power"]) > 1e-12
    assert np.max(d["cross_v_cross_OX_u_only_power"]) <= 1e-12
    center_S, center_Su = d["frequency_S"][1], d["frequency_S_u"][1]
    indices = d["frequency_indices"][1]
    ci = int(np.flatnonzero(np.all(indices == [0, 0], axis=1))[0])
    for incoming, outgoing in ((0, 1), (1, 0)):
        rows = [2*j+outgoing for j, pair in enumerate(indices) if pair[1] != 0]
        col = 2*len(indices)+2*ci+incoming
        assert np.linalg.norm(center_S[rows, col])**2 > 1e-12
        assert np.linalg.norm(center_Su[rows, col])**2 <= 1e-12
    mix = d["coherent_source_mix"]
    source = d["frequency_actual_P_source"][1]
    transmitted = d["frequency_actual_P_transmitted"][1]
    np.testing.assert_allclose(np.vdot(mix, source @ mix).real, d["coherent_mix_source_power"], atol=1e-11)
    np.testing.assert_allclose(np.vdot(mix, transmitted @ mix).real, d["coherent_mix_transmitted_power"], atol=1e-11)
    assert abs(float(d["coherent_mix_source_power"]-d["coherent_mix_transmitted_power"])) <= 1e-8
    maxima["angular_3_to_5_jones_relative"] = grid_error
    payload = {"status": "PASS", "metrics": maxima}
    (ROOT / "replay_validation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Two-transverse S4e replay PASS")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT / "replay_validation.json").write_text(json.dumps({"status": "FAIL", "detail": repr(exc)},
                                                                indent=2), encoding="utf-8")
        print("Two-transverse S4e replay FAIL: " + repr(exc))
        raise
