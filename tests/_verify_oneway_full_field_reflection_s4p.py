"""S4p independent checks for the full-B one-way reflection kernel."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from scipy.constants import c

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.vector_pe_3d import (ETA0_OHM, berreman_matrix_uniform,
                                 cold_plasma_dielectric_tensor)
from ray_wave_oneway.full_field_reference import (cartesian_maxwell_matrix,
                                                 ode_reflection_reference)
from ray_wave_oneway.full_field_turns import full_field_turns
from ray_wave_oneway.layered_reflection import layered_reflection_operator


OUT = (Path(__file__).resolve().parents[1] / "output2/ray_wave_oneway/s4"
       / "s4p_full_field/reflection_checks.json")


def main():
    metrics = {}

    def check(name, value, limit):
        value = float(value)
        metrics[name] = {"value": value, "limit": float(limit),
                         "pass": bool(np.isfinite(value) and value <= limit)}
        print(f"{name}: {value:.6g} <= {limit:.6g} "
              f"{'PASS' if metrics[name]['pass'] else 'FAIL'}")

    frequency, coefficient = 8.e6, 80.61638587963631
    omega, k0 = 2 * np.pi * frequency, 2 * np.pi * frequency / c
    # All three components are nonzero for the mathematical full-field test.
    field = np.array([-2.875922452e-5, 1.e-6, 3.461079319e-5])
    ku, kv = .4 * k0, .03 * k0
    ne0, gradient = (.2 * frequency**2 / coefficient,
                     .02 * frequency**2 / coefficient)
    args = (frequency, ku, kv, ne0, gradient, field[2], coefficient)
    kwargs = dict(match_gap_km=.5, evanescent_buffer_km=.4)
    coarse = layered_reflection_operator(*args, B_suv_T=field, step_m=5., **kwargs)
    fine = layered_reflection_operator(*args, B_suv_T=field, step_m=2.5, **kwargs)
    reference = ode_reflection_reference(
        frequency, ku, kv, lambda h: ne0 + gradient * h, field, coefficient,
        fine["match_height_km"], fine["turn_heights_km"][1] + .4, fine["ports"])
    check("full_field_unitarity", fine["unitarity_residual"], 1.e-9)
    check("layer_refinement", np.linalg.norm(coarse["R"] - fine["R"]), 2.e-5)
    check("independent_Maxwell_ode", np.linalg.norm(fine["R"] - reference["R"]), 2.e-6)
    check("density_operator_reconstruction", fine["operator_reconstruction_residual"], 1.e-11)

    scale = np.diag([1., 1., ETA0_OHM, ETA0_OHM])
    inverse = np.diag([1., 1., 1. / ETA0_OHM, 1. / ETA0_OHM])
    epsilon = cold_plasma_dielectric_tensor(
        omega, ne0 + gradient * fine["match_height_km"], field,
        plasma_coefficient=coefficient)
    direct = cartesian_maxwell_matrix(epsilon, omega, ku, kv)
    berreman = scale @ berreman_matrix_uniform(epsilon, omega, ku, kv) @ inverse
    check("independent_Maxwell_matrix", np.linalg.norm(direct - berreman)
          / np.linalg.norm(direct), 1.e-10)

    def dispersion(p, height):
        e = cold_plasma_dielectric_tensor(omega, ne0 + gradient * height, field,
                                          plasma_coefficient=coefficient)
        n = np.array([p, ku / k0, kv / k0])
        return float(np.linalg.det(e + np.outer(n, n) - (n @ n) * np.eye(3)).real)

    for i, (height, ks) in enumerate(zip(fine["turn_heights_km"], fine["turn_k_s_rad_m"])):
        p = ks / k0
        h = 1.e-5
        check(f"turn_{i}_dispersion", abs(dispersion(p, height)), 1.e-8)
        check(f"turn_{i}_derivative", abs((dispersion(p+h, height)
                                           - dispersion(p-h, height)) / (2*h)), 1.e-7)
    check("nonzero_longitudinal_turns", 0. if min(abs(k) for k in fine["turn_k_s_rad_m"]) > 1.e-5
          else 1., 0.)

    legacy = layered_reflection_operator(*args, step_m=5., **kwargs)
    explicit = layered_reflection_operator(*args, B_suv_T=[0., 0., field[2]],
                                           step_m=5., **kwargs)
    check("transverse_B_legacy", np.linalg.norm(legacy["R"] - explicit["R"]), 1.e-13)

    # Actual B components with the controlled 5x5 angular spectrum used by the
    # ground-channel prototype. Every retained order must have two turns before
    # the longitudinal resonance and leave the 0.4 km buffer below it.
    real_field = field.copy()
    real_field[1] = 0.
    e0 = cold_plasma_dielectric_tensor(omega, 0., real_field,
                                     plasma_coefficient=coefficient)
    e1 = (cold_plasma_dielectric_tensor(omega, frequency**2 / coefficient, real_field,
                                      plasma_coefficient=coefficient) - e0)
    resonance = float(-e0[0, 0].real / e1[0, 0].real)
    margins = []
    for u in range(-2, 3):
        for v in range(-2, 3):
            roots, _ = full_field_turns(e0, e1, omega,
                                        .4*k0 + 2*np.pi*u/500.,
                                        .03*k0 + 2*np.pi*v/600., .2, resonance)
            margins.append(resonance - roots[1] - .02*.4)
    check("all_25_orders_below_resonance", 0. if min(margins) > 0. else 1., 0.)

    # The real 85-degree small-tangential-wavenumber geometry is outside the
    # present two-turn closure and must fail rather than silently cross a pole.
    try:
        full_field_turns(e0, e1, omega, 0., -.000416634, .2, resonance)
    except ValueError:
        rejected = True
    else:
        rejected = False
    check("cross_resonance_case_rejected", 0. if rejected else 1., 0.)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"metrics": metrics,
                               "turn_heights_km": fine["turn_heights_km"],
                               "turn_k_s_rad_m": fine["turn_k_s_rad_m"],
                               "actual_field_min_X_margin": min(margins),
                               "reference_nfev": reference["nfev"]}, indent=2),
                   encoding="utf-8")
    failures = sum(not metric["pass"] for metric in metrics.values())
    print(f"{failures} fail(s)")
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
