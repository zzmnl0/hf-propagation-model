"""S4i planar O/X upper transport checks; run from the code directory."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import time

import numpy as np
from numpy.polynomial.legendre import leggauss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.vector_pe_3d import berreman_matrix_uniform
from ray_wave_oneway.layered_reflection import layered_reflection_operator
from ray_wave_oneway.local_wave import MediumSnapshot, modal_ports
from ray_wave_oneway.nonlinear_background import _models, _profile, _solve, _window
from ray_wave_oneway.reflection import ReflectionCase
from ray_wave_oneway.reflection_transport import _ordered, _unitary_overlap, transport_to_match
from ray_wave_oneway.stratified_upper import _berreman_batch, stratified_upper_transport
from ray_wave_oneway.two_transverse import BUFFER_KM, MATCH_GAP_KM


def _at(model, case, z, ku, kv):
    medium = MediumSnapshot.from_ah_model(
        model, case.upper_origin + np.array([z, 0., 0.]), case.medium_time_s)
    return modal_ports(medium, np.eye(3), ku, kv)


def _pointwise(case, model, ku, kv, height, first, last, count, order):
    """Slow independent pointwise port and quadrature construction."""
    z = np.linspace(0, height, count)
    ports = [first] + [_at(model, case, x, ku, kv) for x in z[1:-1]] + [last]
    points, weights = leggauss(order)
    increment = np.empty((count-1, 4))
    for j, (a, b) in enumerate(zip(z[:-1], z[1:])):
        total = np.zeros(4)
        for x, weight in zip(points, weights):
            port = _at(model, case, .5*(a+b)+.5*(b-a)*x, ku, kv)
            total += weight * np.asarray([mode.k_suv_rad_m[0] for mode in
                                          _ordered(port.forward) + _ordered(port.backward)])
        increment[j] = 500. * (b-a) * total

    def assemble(direction):
        seq = ports if direction == 1 else ports[::-1]
        delta = increment[:, :2] if direction == 1 else -increment[::-1, 2:]
        result = np.eye(2, dtype=complex)
        for j, (old, new) in enumerate(zip(seq[:-1], seq[1:])):
            old_modes = _ordered(old.forward if direction == 1 else old.backward)
            new_modes = _ordered(new.forward if direction == 1 else new.backward)
            overlap, _ = _unitary_overlap(new_modes, old_modes, direction)
            half = np.diag(np.exp(.5j * delta[j]))
            result = half @ overlap @ half @ result
        return result
    return assemble(1), assemble(-1)


def _rephase(ports, forward, backward):
    def rotate(group, phases):
        return tuple(replace(mode, electric_suv=mode.electric_suv*np.exp(1j*phase),
                             magnetic_suv=mode.magnetic_suv*np.exp(1j*phase))
                     for mode, phase in zip(_ordered(group), phases))
    return replace(ports, forward=rotate(ports.forward, forward),
                   backward=rotate(ports.backward, backward))


def main():
    checks = []

    def check(name, value, limit):
        success = bool(np.isfinite(value) and value <= limit)
        checks.append(success)
        print(f"{'PASS' if success else 'FAIL'} {name}: {value:.8g} <= {limit:g}", flush=True)

    case = ReflectionCase(magnetic_field_v_T=45e-6, branch="O")
    profile = _profile(case)
    models = _models(case, case.frequency_hz, profile)
    model = models["O"]
    window, _ = _window(case, model, 5, case.entrance, case.thickness_m)
    path = (Path(__file__).resolve().parents[1] / "output2" / "ray_wave_oneway" /
            "s4" / "nonlinear_background" / "observables.npz")
    if not path.is_file():
        raise FileNotFoundError("S4f 5x5 AH anchor missing: " + str(path))
    with np.load(path, allow_pickle=False) as cached:
        data = {key: cached[key].copy() for key in (
            "grid5_indices", "grid5_R_turn", "grid5_R", "grid5_R_full", "grid5_S",
            "grid5_U", "grid5_V", "grid5_T_lower", "grid5_sample_heights_km")}
        if (not np.array_equal(data["grid5_indices"], window["indices"]) or
                not np.isclose(cached["frequency_frequency_hz"][1], case.frequency_hz) or
                not np.allclose(cached["carrier_kuv_rad_m"], case.carrier, rtol=0, atol=1e-14)):
            raise ValueError("saved S4f anchor does not match this case")

    matrices = []
    for frequency in (case.frequency_hz-40000, case.frequency_hz, case.frequency_hz+39375):
        m = _models(case, frequency, profile)["O"]
        for i, height in ((6, 1.), (12, 8.), (24, 9.)):
            ku, kv = window["tangent_k_rad_m"][i]
            medium = MediumSnapshot.from_ah_model(
                m, case.upper_origin+np.array([height, 0., 0.]), case.medium_time_s)
            e = medium.epsilon()
            matrices.append(np.linalg.norm(_berreman_batch(e[None], medium.omega, ku, kv)[0] -
                                           berreman_matrix_uniform(e, medium.omega, ku, kv), 2))
    check("batch Maxwell matrix vs original 4x4 operator", max(matrices), 1e-10)

    for i in (6, 12, 24):
        ku, kv = window["tangent_k_rad_m"][i]
        h = data["grid5_sample_heights_km"][i, -1]
        first, last = window["slabs"][i].right_ports, _at(model, case, h, ku, kv)
        batch = stratified_upper_transport(case, case.frequency_hz, ku, kv, h, first, last,
                                          model=model, overlap_samples=21)
        up, down = _pointwise(case, model, ku, kv, h, first, last, 21, 4)
        check(f"batch vs pointwise full 2x2, bin {i}",
              max(np.linalg.norm(batch["T_up"]-up, 2),
                  np.linalg.norm(batch["T_down"]-down, 2)), 1e-10)

    Rfull = data["grid5_R_full"]
    turn = data["grid5_R_turn"]
    all_results = {}
    start = time.perf_counter()
    for count in (201, 401):
        blocks = []
        matrix = np.zeros_like(Rfull)
        for i, (ku, kv) in enumerate(window["tangent_k_rad_m"]):
            h = data["grid5_sample_heights_km"][i, -1]
            first = window["slabs"][i].right_ports
            last = _at(model, case, h, ku, kv)
            result = stratified_upper_transport(case, case.frequency_hz, ku, kv,
                                               h, first, last, model=model,
                                               overlap_samples=count)
            blocks.append(result)
            matrix[2*i:2*i+2, 2*i:2*i+2] = result["T_down"] @ turn[i] @ result["T_up"]
        all_results[count] = (blocks, matrix)
    print(f"INFO 5x5 201+401 wall time {time.perf_counter()-start:.3f} s", flush=True)
    current = all_results[201][1]
    refined = all_results[401][1]
    diff = [np.linalg.norm(current[2*i:2*i+2, 2*i:2*i+2] -
                           refined[2*i:2*i+2, 2*i:2*i+2], 2) for i in range(25)]
    check("full 5x5 reflection 201->401", max(diff), 1e-4)
    check("full 5x5 reflection vs full-wave reference",
          max(np.linalg.norm(current[2*i:2*i+2, 2*i:2*i+2] -
                             Rfull[2*i:2*i+2, 2*i:2*i+2], 2) for i in range(25)), 2e-3)
    check("upper transport unitarity", max(x["meta"]["unitarity_residual"]
                                            for x in all_results[201][0]), 1e-8)
    S, U, V, lower = (data["grid5_"+key] for key in ("S", "U", "V", "T_lower"))
    J = _solve(S, current, U, V, lower)["J"]
    Jref = _solve(S, Rfull, U, V, lower)["J"]
    check("full 5x5 fixed RX vs full-wave, source normalized",
          np.linalg.norm(J-Jref, 2)/np.linalg.norm(U, 2), 2e-3)

    i = 8
    ku, kv = window["tangent_k_rad_m"][i]
    h = data["grid5_sample_heights_km"][i, -1]
    first, last = window["slabs"][i].right_ports, _at(model, case, h, ku, kv)
    baseline = all_results[201][0][i]
    two = stratified_upper_transport(case, case.frequency_hz, ku, kv, h, first, last,
                                     model=model, quadrature_order=2)
    check("201-point Gauss 2->4", max(np.linalg.norm(two["T_up"]-baseline["T_up"], 2),
                                       np.linalg.norm(two["T_down"]-baseline["T_down"], 2)),
          1e-4)
    fa, ba, fb, bb = (np.array(x) for x in ([.23, -.47], [.35, -.72], [-.13, .62], [.49, -.32]))
    changed = stratified_upper_transport(case, case.frequency_hz, ku, kv, h,
                                         _rephase(first, fa, ba), _rephase(last, fb, bb),
                                         model=model)
    expected_up = np.diag(np.exp(-1j*fb)) @ baseline["T_up"] @ np.diag(np.exp(1j*fa))
    expected_down = np.diag(np.exp(-1j*ba)) @ baseline["T_down"] @ np.diag(np.exp(1j*bb))
    check("endpoint phase gauge in both directions",
          max(np.linalg.norm(changed["T_up"]-expected_up, 2),
              np.linalg.norm(changed["T_down"]-expected_down, 2)), 1e-9)

    turn_live = layered_reflection_operator(
        case.frequency_hz, ku, kv, None, None, case.magnetic_field_v_T,
        case.plasma_coefficient, ne_profile=profile, match_gap_km=MATCH_GAP_KM,
        evanescent_buffer_km=BUFFER_KM, step_m=10.)
    check("live reflector vs saved match plane", abs(turn_live["match_height_km"]-h), 1e-9)
    live = stratified_upper_transport(case, case.frequency_hz, ku, kv, h, first,
                                      turn_live["ports"], model=model)
    check("live matching ports vs saved matching gauge",
          max(np.linalg.norm(live["T_up"]-baseline["T_up"], 2),
              np.linalg.norm(live["T_down"]-baseline["T_down"], 2)), 1e-9)
    ah = transport_to_match(case, case.frequency_hz, ku, kv, h, first, turn_live["ports"],
                            models=models, overlap_samples=201, max_step_km=.25)
    check("live AH .25 km upper O/X transport anchor",
          max(np.linalg.norm(live["T_up"]-ah["T_up"], 2),
              np.linalg.norm(live["T_down"]-ah["T_down"], 2)), 1e-4)

    print(f"RESULT {sum(checks)}/{len(checks)} checks passed", flush=True)
    return 0 if all(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
