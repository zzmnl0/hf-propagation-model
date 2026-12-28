"""Airy TE reflection checks for the S4c linear-gradient control."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.special import ai_zeros, gamma

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.airy_reference import airy_reflection_coefficient


def main():
    checks = []

    def check(name, error, tolerance):
        passed = bool(np.isfinite(error) and error <= tolerance)
        checks.append(passed)
        print(f"{'PASS' if passed else 'FAIL'} {name}: {error:.12g} <= {tolerance:.12g}")

    k0 = 20.
    intercept = .8
    tangent = k0 * np.sqrt(.4)
    slope = .5
    normal_index2 = intercept - (tangent / k0)**2
    alpha = (k0**2 * slope)**(1 / 3)
    argument = -alpha * normal_index2 / slope
    normal_k = k0 * np.sqrt(normal_index2)
    initial = [1 / (3**(2 / 3) * gamma(2 / 3)),
               -1 / (3**(1 / 3) * gamma(1 / 3))]
    ode = solve_ivp(lambda x, y: [y[1], x * y[0]], (0., argument), initial,
                    method="DOP853", rtol=1e-12, atol=1e-14)
    assert ode.success
    field, derivative = ode.y[:, -1]
    incident, reflected = np.linalg.solve(
        np.array([[1., 1.], [1j * normal_k, -1j * normal_k]]),
        np.array([field, alpha * derivative]),
    )
    result = airy_reflection_coefficient(k0, intercept, slope, tangent)
    check("independent_airy_ode_and_field_decomposition", abs(result - reflected / incident), 1e-10)
    check("lossless_normal_flux", abs(abs(result)**2 - 1.), 1e-14)
    check("signed_tangential_wavevector", abs(result - airy_reflection_coefficient(
        k0, intercept, slope, -tangent)), 1e-14)

    airy_zero, derivative_zero = (values[0] for values in ai_zeros(1)[:2])
    for label, zero, expected in (("Ai_zero", airy_zero, -1.),
                                  ("Ai_derivative_zero", derivative_zero, 1.)):
        zero_slope = k0 * (normal_index2 / abs(zero))**1.5
        at_zero = airy_reflection_coefficient(k0, intercept, zero_slope, tangent)
        below = airy_reflection_coefficient(k0, intercept, zero_slope * (1 - 1e-8), tangent)
        above = airy_reflection_coefficient(k0, intercept, zero_slope * (1 + 1e-8), tangent)
        check(f"{label}_finite_ratio", abs(at_zero - expected), 1e-12)
        check(f"{label}_continuous_ratio", abs(below - above), 1e-6)

    k0 = 2 * np.pi * 10e6 / 299792.458
    tangent = k0 * np.sqrt(.4)
    slope = .02
    normal_index2 = intercept - (tangent / k0)**2
    turning_height = normal_index2 / slope
    one_way_action = quad(lambda z: k0 * np.sqrt(max(normal_index2 - slope * z, 0.)),
                          0., turning_height, epsabs=1e-10)[0]
    wkb_reflection = np.exp(1j * (2 * one_way_action - np.pi / 2))
    airy_result = airy_reflection_coefficient(k0, intercept, slope, tangent)
    check("long_ramp_wkb_phase", abs(airy_result - wkb_reflection), 5e-5)
    check("long_ramp_normal_flux", abs(abs(airy_result)**2 - 1.), 1e-14)

    invalid = [
        (0., intercept, slope, tangent),
        (-1., intercept, slope, tangent),
        (k0, 0., slope, tangent),
        (k0, intercept, 0., tangent),
        (k0, intercept, -slope, tangent),
        (k0, intercept, slope, k0 * np.sqrt(intercept)),
        (k0, intercept, slope, k0 * np.sqrt(intercept) * 1.01),
        (np.nan, intercept, slope, tangent),
        (k0, np.inf, slope, tangent),
        (k0, intercept, slope, np.nan),
        (k0 + 0j, intercept, slope, tangent),
        ([k0], intercept, slope, tangent),
    ]
    for arguments in invalid:
        try:
            airy_reflection_coefficient(*arguments)
        except ValueError:
            continue
        raise AssertionError(f"invalid Airy parameters were accepted: {arguments}")
    checks.append(True)
    print(f"PASS invalid_input_rejection: {len(invalid)} cases")
    print(f"{sum(checks)}/{len(checks)} checks passed")
    if not all(checks):
        raise AssertionError("Airy reference checks failed")


if __name__ == "__main__":
    main()
