"""S4h short-segment O/X transport checks; run from the code directory."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import expm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.vector_pe_3d import berreman_matrix_uniform
from ray_wave_oneway.local_wave import MediumSnapshot
from ray_wave_oneway.nonlinear_background import _models, _profile, _receiver_ports, _window
from ray_wave_oneway.reflection import ReflectionCase
from ray_wave_oneway.reflection_transport import _ordered, transport_to_match
from ray_wave_oneway.stratified_transport import stratified_lower_transport


def _transport(case, frequency, model, window, receiver, i, samples=3, order=2):
    ku, kv = window["tangent_k_rad_m"][i]
    return stratified_lower_transport(
        case, frequency, ku, kv, receiver[i], window["slabs"][i].left_ports,
        model=model, overlap_samples=samples, quadrature_order=order)


def _maxwell(case, model, window, receiver, i, slices):
    """Independent full 4-component transfer for this very short propagating slab."""
    ku, kv = window["tangent_k_rad_m"][i]
    right = window["slabs"][i].left_ports
    lf, lb = (np.column_stack([p.state for p in _ordered(g)])
              for g in (receiver[i].forward, receiver[i].backward))
    rf, rb = (np.column_stack([p.state for p in _ordered(g)])
              for g in (right.forward, right.backward))
    transfer = np.eye(4, dtype=complex)
    for j in range(slices):
        position = case.receiver_origin + np.array(
            [case.lower_distance_km * (j + .5) / slices, 0., 0.])
        medium = MediumSnapshot.from_ah_model(model, position, case.medium_time_s)
        matrix = berreman_matrix_uniform(medium.epsilon(), medium.omega, ku, kv)
        transfer = expm(1j * matrix * case.lower_distance_km * 1000 / slices) @ transfer
    # Inputs [receiver forward, window backward]; outputs [receiver backward, window forward].
    return np.linalg.solve(np.column_stack((transfer @ lb, -rf)),
                           np.column_stack((-transfer @ lf, rb)))


def _rephase(ports, angles):
    modes = tuple(replace(mode, electric_suv=mode.electric_suv * np.exp(1j * phase),
                          magnetic_suv=mode.magnetic_suv * np.exp(1j * phase))
                  for mode, phase in zip(_ordered(ports.backward), angles))
    return replace(ports, backward=modes)


def main():
    checks = []

    def check(name, value, limit):
        success = bool(np.isfinite(value) and value <= limit)
        checks.append(success)
        print(f"{'PASS' if success else 'FAIL'} {name}: {value:.8g} <= {limit:g}", flush=True)

    case = ReflectionCase(magnetic_field_v_T=45e-6, branch="O")
    profile = _profile(case)
    models = _models(case, case.frequency_hz, profile)
    window, _ = _window(case, models["O"], 5, case.entrance, case.thickness_m)
    receiver = _receiver_ports(case, models["O"], window)
    path = (Path(__file__).resolve().parents[1] / "output2" / "ray_wave_oneway" /
            "s4" / "nonlinear_background" / "observables.npz")
    if not path.is_file():
        raise FileNotFoundError("S4f saved 5x5 AH anchor missing: " + str(path))
    with np.load(path, allow_pickle=False) as data:
        if (not np.array_equal(data["grid5_indices"], window["indices"]) or
                not np.isclose(data["frequency_frequency_hz"][1], case.frequency_hz) or
                not np.allclose(data["carrier_kuv_rad_m"], case.carrier, rtol=0, atol=1e-14) or
                not np.allclose(data["receiver_origin_ecef_km"], case.receiver_origin,
                                rtol=0, atol=1e-10)):
            raise ValueError("saved S4f anchor does not match this case")
        ah = data["grid5_T_lower"].copy()

    start = time.perf_counter()
    results = [_transport(case, case.frequency_hz, models["O"], window, receiver, i)
               for i in range(25)]
    elapsed = time.perf_counter() - start
    errors = [np.linalg.norm(result["T_lower"] - ah[2*i:2*i+2, 2*i:2*i+2], 2)
              for i, result in enumerate(results)]
    check("center 5x5 vs saved AH, max norm", max(errors), 1e-5)
    check("unitarity, max norm", max(r["meta"]["unitarity_residual"] for r in results), 1e-12)
    print(f"INFO center 5x5 wall time {elapsed:.4f} s ({elapsed/25:.5f} s/bin)", flush=True)

    for count in (5, 11, 101):
        diffs = [np.linalg.norm(_transport(case, case.frequency_hz, models["O"], window,
                                           receiver, i, samples=count)["T_lower"] -
                                results[i]["T_lower"], 2) for i in (0, 12, 24)]
        check(f"center representative 3 vs {count} overlap points", max(diffs), 1e-5)
    gauss_diffs = [np.linalg.norm(_transport(case, case.frequency_hz, models["O"], window,
                                             receiver, i, order=4)["T_lower"] -
                                  results[i]["T_lower"], 2) for i in (0, 12, 24)]
    check("center 2 vs 4 Gauss nodes", max(gauss_diffs), 1e-5)

    i = 24
    ku, kv = window["tangent_k_rad_m"][i]
    a, b = np.array([.39, -.7]), np.array([-.21, .84])
    gauge = stratified_lower_transport(case, case.frequency_hz, ku, kv,
                                      _rephase(receiver[i], a),
                                      _rephase(window["slabs"][i].left_ports, b),
                                      model=models["O"])["T_lower"]
    expected = np.diag(np.exp(-1j*a)) @ results[i]["T_lower"] @ np.diag(np.exp(1j*b))
    check("endpoint phase gauge", np.linalg.norm(gauge - expected, 2), 1e-12)

    for i in (12, 24):
        coarse = _maxwell(case, models["O"], window, receiver, i, 128)
        fine = _maxwell(case, models["O"], window, receiver, i, 256)
        check(f"Maxwell 128->256 slices, bin {i}", np.linalg.norm(fine-coarse, 2), 1e-5)
        check(f"Maxwell downward transmission, bin {i}",
              np.linalg.norm(fine[:2, 2:]-results[i]["T_lower"], 2), 1e-5)
        print(f"INFO Maxwell internal reflection bin {i}: "
              f"{np.linalg.norm(fine[2:, 2:], 2):.8g} (not included in T_lower)", flush=True)

    for frequency, pair in ((case.frequency_hz - 40000, (-2, -2)),
                            (case.frequency_hz + 39375, (2, 2))):
        edge_models = _models(case, frequency, profile)
        edge, _ = _window(case, edge_models["O"], 5, case.entrance, case.thickness_m)
        edge_receiver = _receiver_ports(case, edge_models["O"], edge)
        i = int(np.flatnonzero(np.all(edge["indices"] == pair, axis=1))[0])
        ku, kv = edge["tangent_k_rad_m"][i]
        short = _transport(case, frequency, edge_models["O"], edge, edge_receiver, i)
        fine = _transport(case, frequency, edge_models["O"], edge, edge_receiver, i,
                          samples=101, order=4)
        check(f"band edge {frequency:g} 3 vs 101 points / 2 vs 4 Gauss",
              np.linalg.norm(short["T_lower"] - fine["T_lower"], 2), 1e-5)
        anchor = transport_to_match(
            case, frequency, ku, kv, case.lower_distance_km, edge_receiver[i],
            edge["slabs"][i].left_ports, models=edge_models,
            start_ecef_km=case.receiver_origin, overlap_samples=101)
        check(f"band edge {frequency:g} vs live AH",
              np.linalg.norm(short["T_lower"] - anchor["T_down"], 2), 1e-5)

    print(f"RESULT {sum(checks)}/{len(checks)} checks passed", flush=True)
    return 0 if all(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
