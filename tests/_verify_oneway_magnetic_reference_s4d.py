"""Independent checks for the controlled S4d O/X layer reference."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.constants import c

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.dispersion_ah import appleton_hartree_roots
from models.geomagnetic_field_3d import GYRO_MHZ_PER_T
from models.vector_pe_3d import cold_plasma_dielectric_tensor
from ray_wave_oneway.airy_reference import airy_reflection_coefficient
from ray_wave_oneway import magnetic_reference as reference


def main():
    checks = []

    def check(name, error, tolerance):
        passed = bool(np.isfinite(error) and error <= tolerance)
        checks.append(passed)
        print(f"{'PASS' if passed else 'FAIL'} {name}: {error:.12g} <= {tolerance:.12g}")

    frequency = 10e6
    k0 = 2 * np.pi * frequency / c
    ku = k0 * np.sqrt(.4)
    coefficient = 80.61638587963631
    ne0 = .2 * frequency**2 / coefficient
    gradient = .02 * frequency**2 / coefficient
    field = 45e-6
    omega = 2 * np.pi * frequency
    arguments = (frequency, ku, ne0, gradient, field, coefficient)

    eps0 = cold_plasma_dielectric_tensor(omega, 0., [0., 0., field],
                                        plasma_coefficient=coefficient)
    eps1 = cold_plasma_dielectric_tensor(omega, frequency**2 / coefficient,
                                        [0., 0., field], plasma_coefficient=coefficient)
    affine_error = 0.
    for x in (.2, .4, .8):
        direct = cold_plasma_dielectric_tensor(omega, x * frequency**2 / coefficient,
                                               [0., 0., field], plasma_coefficient=coefficient)
        affine_error = max(affine_error, np.max(np.abs(direct - (eps0 + x * (eps1 - eps0)))))
    check("actual_tensor_affine_density", affine_error, 1e-14)

    eps = cold_plasma_dielectric_tensor(omega, ne0, [0., 0., field],
                                       plasma_coefficient=coefficient)
    s = eps[0, 0].real
    d = (1j * eps[0, 1]).real
    extraordinary = (s * s - d * d) / s
    roots = appleton_hartree_roots(
        omega, ne0, [1., 0., 0.], [0., 0., 1.], GYRO_MHZ_PER_T * field,
        plasma_coefficient=coefficient,
    )
    check("O_tensor_AH", abs((1 - .2) - roots["O"]), 1e-10)
    check("X_tensor_AH", abs(extraordinary - roots["X"]), 1e-10)
    check("signed_tensor_D", abs(d - (-.025599439600192953)), 1e-12)

    ordinary = reference.layered_reflection_reference(*arguments, branch="O")
    ordinary_flip = reference.layered_reflection_reference(
        frequency, -ku, ne0, gradient, -field, coefficient, branch="O")
    airy = airy_reflection_coefficient(k0 * 1000, .8, .02, ku * 1000)
    check("O_independent_Airy", abs(ordinary["r_canonical"] - airy), 1e-14)
    check("O_flip_symmetry", abs(ordinary["r_canonical"] - ordinary_flip["r_canonical"]), 1e-14)
    check("O_normal_k_AH", abs(ordinary["normal_k_rad_m"] - k0 * np.sqrt(roots["O"].real - .4)), 1e-14)
    assert ordinary["evanescent_buffer_km"] == 0.
    assert ordinary["reference_method"] == "airy_O_Ev"

    x05 = reference.layered_reflection_reference(*arguments, branch="X", evanescent_buffer_km=.5)
    x075 = reference.layered_reflection_reference(*arguments, branch="X", evanescent_buffer_km=.75)
    x_joint = reference.layered_reflection_reference(
        frequency, -ku, ne0, gradient, -field, coefficient, branch="X")
    x_flip_ku = reference.layered_reflection_reference(
        frequency, -ku, ne0, gradient, field, coefficient, branch="X")
    x_flip_b = reference.layered_reflection_reference(
        frequency, ku, ne0, gradient, -field, coefficient, branch="X")
    check("X_buffer_0p5_vs_0p75", abs(x05["r_canonical"] - x075["r_canonical"]), 1e-6)
    check("X_lossless_flux", abs(abs(x05["r_canonical"]) - 1.), 1e-8)
    check("X_joint_B_ku_flip", abs(x05["r_canonical"] - x_joint["r_canonical"]), 1e-10)
    check("X_one_flip_equivalence", abs(x_flip_ku["r_canonical"] - x_flip_b["r_canonical"]), 1e-10)
    assert abs(x05["r_canonical"] - x_flip_ku["r_canonical"]) > 1e-4
    checks.append(True)
    print("PASS X_single_flip_changes_phase")
    check("X_normal_k_AH", abs(x05["normal_k_rad_m"] - k0 * np.sqrt(roots["X"].real - .4)), 1e-14)
    assert x05["reference_method"] == "maxwell_X_Hv"
    assert x05["evanescent_buffer_km"] == .5
    assert 0. < x05["turn_height_km"] < 20.

    original_solver = reference.solve_ivp

    def tighter_solver(*args, **kwargs):
        kwargs.update(rtol=2e-12, atol=2e-14)
        return original_solver(*args, **kwargs)

    with patch.object(reference, "solve_ivp", tighter_solver):
        x_tight = reference.layered_reflection_reference(*arguments, branch="X")
    check("X_integration_tolerance", abs(x05["r_canonical"] - x_tight["r_canonical"]), 1e-6)

    invalid = [
        ((0., ku, ne0, gradient, field, coefficient), {"branch": "X"}),
        ((frequency, ku, -ne0, gradient, field, coefficient), {"branch": "O"}),
        ((frequency, ku, ne0, 0., field, coefficient), {"branch": "X"}),
        ((frequency, ku, ne0, gradient, field, coefficient), {"branch": "other"}),
        ((frequency, ku, ne0, gradient, field, coefficient), {"branch": "X", "evanescent_buffer_km": 0.}),
        ((frequency, np.nan, ne0, gradient, field, coefficient), {"branch": "X"}),
        ((frequency, 2 * k0, ne0, gradient, field, coefficient), {"branch": "X"}),
    ]
    for args, kwargs in invalid:
        try:
            reference.layered_reflection_reference(*args, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"invalid input accepted: {args}, {kwargs}")
    checks.append(True)
    print(f"PASS invalid_input_rejection: {len(invalid)} cases")
    print(f"{sum(checks)}/{len(checks)} checks passed")
    if not all(checks):
        raise AssertionError("magnetic layer reference checks failed")


if __name__ == "__main__":
    main()
