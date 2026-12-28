"""Lightweight cutoff geometry for the controlled S4j planar 7-grid case.

The roots are the same cold-plasma generalized eigenvalues and Chapman-profile
height roots used by layered_reflection_operator; no propagation is performed.
"""
from __future__ import annotations

import numpy as np
from scipy.constants import c
from scipy.linalg import eigvals
from scipy.optimize import brentq

from models.vector_pe_3d import cold_plasma_dielectric_tensor


def turning_heights_offset_km(case, profile, frequency_hz, ku_rad_m, kv_rad_m):
    frequency = float(frequency_hz)
    omega = 2 * np.pi * frequency
    k0 = omega / c
    coefficient = case.plasma_coefficient
    x0 = coefficient * profile.ne_at_offset(0.) / frequency**2
    field = np.array([0., 0., case.magnetic_field_v_T])
    epsilon0 = cold_plasma_dielectric_tensor(omega, 0., field, plasma_coefficient=coefficient)
    epsilon_per_x = cold_plasma_dielectric_tensor(omega, frequency**2 / coefficient, field,
                                                   plasma_coefficient=coefficient) - epsilon0
    resonance_x = -epsilon0[0, 0].real / epsilon_per_x[0, 0].real
    tangential_n = np.array([0., ku_rad_m / k0, kv_rad_m / k0])
    matrix = epsilon0 + np.outer(tangential_n, tangential_n) - (tangential_n @ tangential_n) * np.eye(3)
    roots = sorted(value.real for value in eigvals(-matrix, epsilon_per_x)
                   if np.isfinite(value) and abs(value.imag) < 1e-9 and x0 < value.real < resonance_x)
    if len(roots) != 2:
        raise ValueError("window must lie below two O/X turning points")
    result = [brentq(lambda height: coefficient * profile.ne_at_offset(height) / frequency**2 - value,
                     0., profile.max_offset_km, xtol=5e-14, rtol=1e-14) for value in roots]
    return np.asarray(result, dtype=float)


def window_upper_height_km(case):
    return float(np.linalg.norm(case.upper_origin) - case.earth_radius_km)
