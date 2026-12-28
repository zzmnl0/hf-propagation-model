"""Checks for the two-transverse-dimensional O/X turning reference."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.constants import c
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.vector_pe_3d import berreman_matrix_uniform, cold_plasma_dielectric_tensor
from ray_wave_oneway.layered_reflection import layered_reflection_operator
from ray_wave_oneway.magnetic_reference import layered_reflection_reference


OUT = (Path(__file__).resolve().parents[1] / "output2" / "ray_wave_oneway" / "s4" /
       "two_transverse_reflection" / "layered_reference_metrics.json")


def main():
    metrics = {}

    def check(name, error, tolerance):
        error = float(error)
        metrics[name] = {"error": error, "tolerance": float(tolerance),
                         "pass": bool(np.isfinite(error) and error <= tolerance)}

    frequency = 10e6
    omega = 2 * np.pi * frequency
    k0 = omega / c
    ku = k0 * np.sqrt(.4)
    kv = 2 * np.pi / 600
    coefficient = 80.61638587963631
    ne0 = .2 * frequency**2 / coefficient
    gradient = .02 * frequency**2 / coefficient
    field = 45e-6
    args = (frequency, ku, kv, ne0, gradient, field, coefficient)

    result = layered_reflection_operator(*args, evanescent_buffer_km=.75, step_m=5.)
    refined = layered_reflection_operator(*args, evanescent_buffer_km=.75, step_m=2.5)
    shorter_buffer = layered_reflection_operator(*args, evanescent_buffer_km=.5, step_m=5.)
    check("nonzero_kv_step_5_to_2p5", np.linalg.norm(result["R"] - refined["R"]), 1e-5)
    check("nonzero_kv_buffer_0p5_to_0p75", np.linalg.norm(result["R"] - shorter_buffer["R"]), 1e-6)
    check("nonzero_kv_unitarity", result["unitarity_residual"], 1e-8)
    check("direct_operator_reconstruction", result["operator_reconstruction_residual"], 1e-12)
    assert result["mode_order"] == ("O", "X")
    assert abs(result["R"][0, 1]) > 1e-6 and abs(result["R"][1, 0]) > 1e-6
    metrics["nonzero_kv_mode_conversion"] = {"pass": True,
                                              "amplitude": float(abs(result["R"][0, 1]))}
    for direction, ports in ((1, result["ports"].forward), (-1, result["ports"].backward)):
        assert tuple(port.label for port in ports) == ("O", "X")
        check(f"port_power_{direction}", max(abs(port.power_W - direction) for port in ports), 1e-10)

    e0 = cold_plasma_dielectric_tensor(omega, 0., [0., 0., field],
                                      plasma_coefficient=coefficient)
    e1 = cold_plasma_dielectric_tensor(omega, frequency**2 / coefficient, [0., 0., field],
                                      plasma_coefficient=coefficient) - e0
    def determinant(z_km):
        matrix = berreman_matrix_uniform(e0 + (.2 + .02 * z_km) * e1, omega, ku, kv)
        return float(np.linalg.det(matrix).real / k0**4)
    for index, turn in enumerate(result["turn_heights_km"]):
        direct_turn = brentq(determinant, turn - .1, turn + .1, xtol=1e-12)
        check(f"turn_{index}_direct_determinant_km", abs(turn - direct_turn), 1e-9)
    check("automatic_match_gap_km", abs(result["turn_heights_km"][0] -
                                         result["match_height_km"] - 1.), 1e-12)

    larger_ku = layered_reflection_operator(
        frequency, ku + 4 * np.pi / 500, 4 * np.pi / 600, ne0, gradient, field, coefficient)
    smaller_ku = layered_reflection_operator(
        frequency, ku - 4 * np.pi / 500, 4 * np.pi / 600, ne0, gradient, field, coefficient)
    assert smaller_ku["match_height_km"] - larger_ku["match_height_km"] > 10.
    check("larger_ku_unitarity", larger_ku["unitarity_residual"], 1e-8)
    check("smaller_ku_unitarity", smaller_ku["unitarity_residual"], 1e-8)
    metrics["independent_matching_planes"] = {
        "pass": True, "larger_ku_km": larger_ku["match_height_km"],
        "smaller_ku_km": smaller_ku["match_height_km"]}

    full_nonzero = layered_reflection_operator(*args, start_height_km=0., step_m=5.)
    full_refined = layered_reflection_operator(*args, start_height_km=0., step_m=2.5)
    check("full_nonzero_kv_step_5_to_2p5", np.linalg.norm(full_nonzero["R"] - full_refined["R"]), 1e-5)
    check("full_nonzero_kv_unitarity", full_nonzero["unitarity_residual"], 1e-8)
    assert full_nonzero["match_height_km"] == 0.

    zero_args = (frequency, ku, 0., ne0, gradient, field, coefficient)
    for label, start in (("local", None), ("full", 0.)):
        controlled = layered_reflection_operator(*zero_args, start_height_km=start)
        match_ne = ne0 + gradient * controlled["match_height_km"]
        ordinary = layered_reflection_reference(frequency, ku, match_ne, gradient,
                                                field, coefficient, branch="O")
        extraordinary = layered_reflection_reference(frequency, ku, match_ne, gradient,
                                                      field, coefficient, branch="X",
                                                      evanescent_buffer_km=.75)
        ports = controlled["ports"]
        ordinary_r = (ordinary["r_canonical"] * ports.forward[0].electric_suv[2] /
                      ports.backward[0].electric_suv[2])
        extraordinary_r = (extraordinary["r_canonical"] * ports.forward[1].magnetic_suv[2] /
                           ports.backward[1].magnetic_suv[2])
        check(f"{label}_O_against_Airy", abs(controlled["R"][0, 0] - ordinary_r), 1e-5)
        check(f"{label}_X_against_2x2_Maxwell", abs(controlled["R"][1, 1] - extraordinary_r), 1e-5)
        check(f"{label}_zero_kv_cross_modes", np.linalg.norm(
            controlled["R"] - np.diag(np.diag(controlled["R"]))), 1e-10)
        check(f"{label}_unitarity", controlled["unitarity_residual"], 1e-8)
        if start == 0.:
            assert controlled["match_height_km"] == 0.

    invalid = [
        ((0., ku, kv, ne0, gradient, field, coefficient), {}),
        ((frequency, ku, kv, ne0, gradient, 0., coefficient), {}),
        (args, {"start_height_km": -1.}),
        (args, {"start_height_km": 30.}),
        (args, {"step_m": 0.}),
        (args, {"evanescent_buffer_km": np.inf}),
    ]
    for positional, keywords in invalid:
        try:
            layered_reflection_operator(*positional, **keywords)
        except ValueError:
            continue
        raise AssertionError(f"invalid parameters were accepted: {positional}, {keywords}")
    metrics["invalid_inputs"] = {"pass": True, "cases": len(invalid)}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    failures = [name for name, value in metrics.items() if not value["pass"]]
    for name, value in metrics.items():
        print(f"{'PASS' if value['pass'] else 'FAIL'} {name}: {value}")
    print(f"{len(metrics) - len(failures)}/{len(metrics)} checks passed")
    if failures:
        raise AssertionError(f"failed checks: {failures}")


if __name__ == "__main__":
    main()
