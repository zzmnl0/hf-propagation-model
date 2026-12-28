"""Independent replay of saved Chapman AH/Maxwell/RX link observables."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.local_wave import MediumSnapshot, modal_ports
from ray_wave_oneway.nonlinear_background import _models, _profile, _window_matrices
from ray_wave_oneway.reflection import ReflectionCase, _model

OUT = (Path(__file__).resolve().parents[1] / "output2" / "ray_wave_oneway" / "s4"
       / "nonlinear_background")


def _overlap(port, electric, magnetic):
    return .25*(np.cross(port.electric_suv.conj(), magnetic)
                + np.cross(electric, port.magnetic_suv.conj()))[0]


def _physical_coefficients(d, window, rx_ports, side):
    result = np.zeros((2*len(window["indices"]), 2), dtype=complex)
    for branch, label in enumerate(("O", "X")):
        prefix = f"template_{side}_{label}_"
        lookup = {tuple(pair): i for i, pair in enumerate(d[prefix+"indices"])}
        for i, pair in enumerate(window["indices"]):
            old = lookup.get(tuple(pair))
            if old is None:
                continue
            ports = (window["slabs"][i].right_ports.forward if side == "source"
                     else rx_ports[i].backward)
            sign = 1. if side == "source" else -1.
            for k, port in enumerate(ports):
                result[2*i+k, branch] = sign*_overlap(port, d[prefix+"electric"][old],
                                                      d[prefix+"magnetic"][old])
    return result


def _solve(S, R, U, V, lower):
    m = R.shape[0]
    rr, lr = S[m:, m:], S[:m, m:]
    A = np.linalg.solve(np.eye(m)-R @ rr, R @ U)
    B, L = rr @ A, lr @ A
    J = V.conj().T @ lower @ L
    source = U.conj().T @ U+U.conj().T @ B+B.conj().T @ U
    return A, B, L, J, source, L.conj().T @ L


def _rephase(S, R, U, V, lower):
    m = R.shape[0]
    k = np.arange(m)
    f, b = np.exp(1j*(.29+.21*k)), np.exp(1j*(-.71+.11*k))
    l, rx = np.exp(1j*(.16-.05*k)), np.exp(1j*(.54+.033*k))
    matrix = np.zeros_like(S)
    matrix[m:, m:] = f.conj()[:, None]*S[m:, m:]*b[None, :]
    matrix[:m, m:] = l.conj()[:, None]*S[:m, m:]*b[None, :]
    return _solve(matrix, b.conj()[:, None]*R*f[None, :], f.conj()[:, None]*U,
                  rx.conj()[:, None]*V, rx.conj()[:, None]*lower*l[None, :])[3]


def _ray_checks(get, profile, upper_origin, receiver_origin, case):
    n = len(get("indices"))
    max_plane = max_phase = max_density = 0.
    groups = (("up_rays", "upward", upper_origin, True),
              ("down_rays", "downward", upper_origin, False),
              ("lower_up_rays", "lower_upward", receiver_origin, True),
              ("lower_rays", "lower_downward", receiver_origin, False))
    for group, action_group, origin, forward in groups:
        lower = group.startswith("lower")
        for j in range(2*n):
            count = int(get(group+"_length")[j])
            assert count >= 2
            xyz = get(group+"_trajectory_ecef_km")[j, :count]
            k = get(group+"_wavevector_ecef_rad_km")[j, :count]
            action = get(group+"_action_rad")[j, :count]
            height = case.lower_distance_km if lower else get("match_height_km")[j//2]
            expected = origin[0]+height if forward else origin[0]
            plane_error = abs(float(xyz[-1, 0]-expected))
            max_plane = max(max_plane, plane_error)
            assert plane_error <= 1e-6
            kt = k[0].copy()
            kt[0] = 0.
            z = xyz[:, 0]-origin[0]
            plane_phase = action-(xyz-origin) @ kt
            if z[-1] < z[0]:
                z, plane_phase = z[::-1], plane_phase[::-1]
            z, keep = np.unique(z, return_index=True)
            heights = get("lower_sample_heights_km" if lower else "sample_heights_km")[j//2]
            if not forward:
                heights = heights[::-1]
            replay = np.interp(heights, z, plane_phase[keep])
            stored = get(action_group+"_action_samples_rad")[j//2, j%2]
            phase_error = float(np.max(np.abs(replay-stored)))
            max_phase = max(max_phase, phase_error)
            assert phase_error <= 1e-9
            for point in (xyz[0], xyz[-1]):
                offset = float(point[0]-upper_origin[0])
                direct = profile.provider.get_Ne_geocentric(
                    profile.source_lat_deg, profile.source_lon_deg,
                    profile.reference_height_km+offset, t=case.medium_time_s)
                actual = profile.get_Ne_ecef(point, case.earth_radius_km, t=case.medium_time_s)
                error = abs(actual-direct)/max(abs(direct), 1.)
                max_density = max(max_density, error)
                assert error <= 1e-12
    return max_plane, max_phase, max_density


def main():
    d = np.load(OUT / "observables.npz", allow_pickle=False)
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    validation = json.loads((OUT / "validation.json").read_text(encoding="utf-8"))
    assert validation["status"] == "PASS"
    case = ReflectionCase(**manifest["parameters"])
    profile = _profile(case)
    np.testing.assert_array_equal(d["frequencies_hz"]-case.frequency_hz, [-5., 0., 5.])
    assert manifest["numerics"]["match_gap_km"] == 3.
    slices = manifest["numerics"]["window_slices"]
    assert slices in (1, 8)
    for offset, saved in zip(d["profile_offsets_km"], d["profile_Ne_m3"]):
        direct = profile.provider.get_Ne_geocentric(profile.source_lat_deg, profile.source_lon_deg,
                                                     profile.reference_height_km+offset, t=case.medium_time_s)
        np.testing.assert_allclose(saved, direct, atol=0, rtol=1e-12)
        for displacement in ((0., 0., 0.), (0., 100., -100.)):
            point = case.upper_origin+np.array([offset, 0., 0.])+np.array(displacement)
            np.testing.assert_allclose(profile.get_Ne_ecef(point, case.earth_radius_km, t=case.medium_time_s),
                                       direct, atol=0, rtol=1e-12)
    maxima = {"reflection_block_error": 0., "rx_reference_error_per_source": 0.,
              "power_matrix_residual": 0., "rephase_error": 0., "AH_plane_error_km": 0.,
              "AH_action_replay_error_rad": 0., "density_consistency_relative": 0.}
    actual_jones = []
    for prefix, index, size, frequency in [
            *(("frequency_", i, 3, f) for i, f in enumerate(d["frequencies_hz"])),
            ("grid5_", None, 5, case.frequency_hz)]:
        def get(name):
            value = d[prefix+name]
            return value if index is None else value[index]
        models = _models(case, float(frequency), profile)
        reconstructed = _window_matrices(case, models["O"], size, slices)
        first, last = reconstructed["windows"][0], reconstructed["windows"][-1]
        # The source uses the last right port; RX is projected at its actual plane.
        window = dict(first)
        if slices > 1:
            from types import SimpleNamespace
            window["slabs"] = [SimpleNamespace(left_ports=a.left_ports, right_ports=b.right_ports)
                               for a, b in zip(first["slabs"], last["slabs"])]
        rx_medium = MediumSnapshot.from_ah_model(models["O"], case.receiver_origin, case.medium_time_s)
        rx_ports = [modal_ports(rx_medium, np.eye(3), ku, kv) for ku, kv in window["tangent_k_rad_m"]]
        U, V = get("U"), get("V")
        np.testing.assert_allclose(U, _physical_coefficients(d, window, rx_ports, "source"), atol=2e-12, rtol=0)
        np.testing.assert_allclose(V, _physical_coefficients(d, window, rx_ports, "receiver"), atol=2e-12, rtol=0)
        for saved, rebuilt in (("S", "S"), ("S0", "S0"), ("Su", "Su")):
            np.testing.assert_allclose(get(saved), reconstructed[rebuilt], atol=3e-11, rtol=0)
        S, S0, Su, R, Rfull, lower = (get(name) for name in ("S", "S0", "Su", "R", "R_full", "T_lower"))
        n = len(get("indices"))
        for i in range(n):
            sl = slice(2*i, 2*i+2)
            np.testing.assert_allclose(R[sl, sl], get("T_down")[i] @ get("R_turn")[i] @ get("T_up")[i],
                                       atol=3e-12, rtol=0)
            for q in (get("T_up")[i], get("T_down")[i], lower[sl, sl]):
                np.testing.assert_allclose(q.conj().T @ q, np.eye(2), atol=1e-10, rtol=0)
            err = float(np.linalg.norm(R[sl, sl]-Rfull[sl, sl], 2))
            maxima["reflection_block_error"] = max(maxima["reflection_block_error"], err)
            assert err <= 2e-3
            assert abs(get("turn_heights_km")[i, 0]-get("match_height_km")[i]-3.) < 1e-10
        for name, matrix, reflection in (("actual", S, R), ("background", S0, R),
                                          ("u_control", Su, R), ("full_reference", S, Rfull)):
            replay = _solve(matrix, reflection, U, V, lower)
            for val, key in zip(replay, ("A", "B", "L", "J", "P_source", "P_transmitted")):
                np.testing.assert_allclose(val, get(name+"_"+key), atol=5e-11, rtol=0)
            p, t = replay[-2:]
            np.testing.assert_allclose(p, p.conj().T, atol=1e-11, rtol=0)
            assert np.min(np.linalg.eigvalsh(p)) > 0.
            error = float(np.linalg.norm(p-t, 2)/np.linalg.norm(p, 2))
            maxima["power_matrix_residual"] = max(maxima["power_matrix_residual"], error)
            assert error <= 1e-8
        actual = get("actual_J")
        error = float(np.linalg.norm(actual-get("full_reference_J"), 2)/np.linalg.norm(U, 2))
        maxima["rx_reference_error_per_source"] = max(maxima["rx_reference_error_per_source"], error)
        assert error <= 2e-3
        error = float(np.linalg.norm(_rephase(S, R, U, V, lower)-actual, 2)/np.linalg.norm(U, 2))
        maxima["rephase_error"] = max(maxima["rephase_error"], error)
        assert error <= 1e-9
        plane, action, density = _ray_checks(get, profile, d["upper_origin_ecef_km"],
                                             d["receiver_origin_ecef_km"], case)
        maxima["AH_plane_error_km"] = max(maxima["AH_plane_error_km"], plane)
        maxima["AH_action_replay_error_rad"] = max(maxima["AH_action_replay_error_rad"], action)
        maxima["density_consistency_relative"] = max(maxima["density_consistency_relative"], density)
        actual_jones.append(actual)
    grid_error = float(np.linalg.norm(actual_jones[1]-actual_jones[-1])/np.linalg.norm(actual_jones[-1]))
    assert grid_error <= 2e-3
    center_R, center_U, center_V, center_T = (d["frequency_"+name][1]
                                               for name in ("R", "U", "V", "T_lower"))
    for count in (1, 4, 8):
        calculated = _solve(d[f"window_S_{count}"], center_R, center_U, center_V, center_T)[3]
        np.testing.assert_allclose(calculated, d[f"window_J_{count}"], atol=3e-11, rtol=0)
    frozen = float(np.linalg.norm(d["window_J_1"]-d["window_J_8"])/np.linalg.norm(d["window_J_8"]))
    refined = float(np.linalg.norm(d["window_J_4"]-d["window_J_8"])/np.linalg.norm(d["window_J_8"]))
    assert refined <= 1e-3
    assert slices == (1 if frozen <= 2e-3 else 8)
    assert np.min(d["cross_v_cross_OX_power"]) > 1e-12
    assert np.max(d["cross_v_cross_OX_u_only_power"]) <= 1e-12
    # A uniform layer must compose independently of the number of slices.
    uniform_model = _model(case, case.frequency_hz, 0.)
    uniform1 = _window_matrices(case, uniform_model, 3, 1)["S"]
    uniform8 = _window_matrices(case, uniform_model, 3, 8)["S"]
    uniform_error = float(np.linalg.norm(uniform1-uniform8, 2))
    assert uniform_error <= 1e-10
    frequencies = d["frequencies_hz"]
    for mode in range(2):
        hi, lo = d["frequency_actual_J"][2, mode, mode], d["frequency_actual_J"][0, mode, mode]
        ref = d["diagonal_AH_reference_delay_s"][mode]
        step = (frequencies[2]-frequencies[0])/2
        delay = ref+np.angle(hi*lo.conj()*np.exp(-4j*np.pi*step*ref))/(4*np.pi*step)
        np.testing.assert_allclose(delay, d["diagonal_phase_delay_s"][mode], atol=1e-14, rtol=0)
    np.testing.assert_allclose(np.diag(d["frequency_actual_P_source"][1]).real,
                               d["diagonal_source_power_W"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.abs(np.diag(d["frequency_actual_J"][1]))**2,
                               d["diagonal_receiver_power_W"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(d["diagonal_receiver_power_W"]/d["diagonal_source_power_W"],
                               d["diagonal_receiver_to_source_power"], atol=1e-12, rtol=0)
    mix = d["coherent_source_mix"]
    source, transmitted = d["frequency_actual_P_source"][1], d["frequency_actual_P_transmitted"][1]
    np.testing.assert_allclose(np.vdot(mix, source @ mix).real, d["coherent_mix_source_power"], atol=1e-11)
    np.testing.assert_allclose(np.vdot(mix, transmitted @ mix).real, d["coherent_mix_transmitted_power"], atol=1e-11)
    assert abs(float(d["coherent_mix_source_power"]-d["coherent_mix_transmitted_power"])) <= 1e-8
    maxima.update({"angular_3_to_5_jones_relative": grid_error, "window_frozen_to_8_relative": frozen,
                   "window_4_to_8_relative": refined, "uniform_window_cascade_error": uniform_error})
    (OUT / "replay_validation.json").write_text(json.dumps({"status": "PASS", "metrics": maxima}, indent=2),
                                                encoding="utf-8")
    print("Nonlinear-background S4f replay PASS")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "replay_validation.json").write_text(json.dumps({"status": "FAIL", "detail": repr(exc)},
                                                                indent=2), encoding="utf-8")
        print("Nonlinear-background S4f replay FAIL: " + repr(exc))
        raise
