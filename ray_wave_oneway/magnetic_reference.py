"""Independent layered O/X reflection reference for B along local v."""

from __future__ import annotations

import numpy as np
from scipy.constants import c
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from models.geomagnetic_field_3d import GYRO_MHZ_PER_T
from models.vector_pe_3d import cold_plasma_dielectric_tensor
from .airy_reference import airy_reflection_coefficient


def layered_reflection_reference(frequency_hz, ku_rad_m, ne0_m3,
                                 ne_gradient_m3_per_km, B_v_T,
                                 plasma_coefficient, *, branch,
                                 evanescent_buffer_km=.5):
    """Reflect a q_v=0 wave from a linear-Ne ramp in a constant v field.

    The O coefficient is E_v reflected / incident.  The X coefficient is H_v
    reflected / incident.  Both refer to the same ramp entrance in physical
    field components with exp(-i*omega*t) time convention.  The O reference
    is an Airy solution, so its returned buffer length is zero.
    """
    values = (frequency_hz, ku_rad_m, ne0_m3, ne_gradient_m3_per_km,
              B_v_T, plasma_coefficient, evanescent_buffer_km)
    if any(np.ndim(value) != 0 or not np.isrealobj(value) for value in values):
        raise ValueError("layered reflection parameters must be real scalars")
    try:
        frequency, ku, ne0, gradient, field, coefficient, buffer = (
            float(value) for value in values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("layered reflection parameters must be real scalars") from exc
    if not np.all(np.isfinite((frequency, ku, ne0, gradient, field, coefficient, buffer))):
        raise ValueError("layered reflection parameters must be finite")
    if frequency <= 0 or ne0 < 0 or gradient <= 0 or coefficient <= 0 or buffer <= 0:
        raise ValueError("frequency, density gradient, coefficient, and buffer must be positive")
    if branch not in ("O", "X"):
        raise ValueError("branch must be O or X")

    omega = 2 * np.pi * frequency
    k0 = omega / c
    x0 = coefficient * ne0 / frequency**2
    x_gradient = coefficient * gradient / frequency**2
    tangent_index2 = (ku / k0)**2
    if not np.all(np.isfinite((k0, x0, x_gradient, tangent_index2))):
        raise ValueError("layered reflection scales exceed finite numerical range")

    if branch == "O":
        normal_index2 = 1 - x0 - tangent_index2
        if normal_index2 <= 0:
            raise ValueError("O reference plane must be propagating")
        coefficient_o = airy_reflection_coefficient(
            k0 * 1000, 1 - x0, x_gradient, ku * 1000)
        return {"r_canonical": coefficient_o,
                "turn_height_km": normal_index2 / x_gradient,
                "normal_k_rad_m": k0 * np.sqrt(normal_index2),
                "reference_method": "airy_O_Ev",
                "evanescent_buffer_km": 0.0}

    gyro_ratio = GYRO_MHZ_PER_T * 1e6 * abs(field) / frequency
    if not np.isfinite(gyro_ratio) or gyro_ratio >= 1:
        raise ValueError("X reference requires frequency above the electron gyrofrequency")
    resonance_x = 1 - gyro_ratio**2
    if x0 >= resonance_x:
        raise ValueError("X reference plane must be below the plasma resonance")

    # At fixed frequency and B, the cold-plasma tensor is affine in density.
    field_vector = np.array([0., 0., field])
    epsilon_zero = cold_plasma_dielectric_tensor(
        omega, 0., field_vector, plasma_coefficient=coefficient)
    epsilon_unit = cold_plasma_dielectric_tensor(
        omega, frequency**2 / coefficient, field_vector, plasma_coefficient=coefficient)
    s_zero = float(epsilon_zero[0, 0].real)
    s_per_x = float((epsilon_unit[0, 0] - epsilon_zero[0, 0]).real)
    d_zero = float((1j * epsilon_zero[0, 1]).real)
    d_per_x = float((1j * (epsilon_unit[0, 1] - epsilon_zero[0, 1])).real)

    def coefficients(x):
        s = s_zero + x * s_per_x
        d = d_zero + x * d_per_x
        if not np.isfinite(s) or not np.isfinite(d) or s <= 0:
            raise ValueError("X reference reached an invalid plasma resonance")
        f = (s * s - d * d) / s
        return s, d, f

    def normal_index2(x):
        return coefficients(x)[2] - tangent_index2

    if normal_index2(x0) <= 0:
        raise ValueError("X reference plane must be propagating")
    upper_x = resonance_x * (1 - 1e-10)
    if normal_index2(upper_x) >= 0:
        raise ValueError("X turning point is outside the modeled plasma branch")
    turn_x = brentq(normal_index2, x0, upper_x, xtol=1e-14, rtol=1e-13)
    turn_height = (turn_x - x0) / x_gradient
    top_x = turn_x + x_gradient * buffer
    if top_x >= upper_x:
        raise ValueError("evanescent buffer reaches the X plasma resonance")

    def matrix(x):
        s, d, f = coefficients(x)
        g = ku * d / s
        return np.array([[-g, 1j * (k0 - ku**2 / (k0 * s))],
                         [1j * k0 * f, g]], dtype=complex)

    top_matrix = matrix(top_x)
    top_values, top_vectors = np.linalg.eig(top_matrix)
    decay_index = int(np.argmin(top_values.real))
    if top_values[decay_index].real >= 0:
        raise ValueError("evanescent buffer does not provide a decaying X mode")
    terminal = top_vectors[:, decay_index]
    terminal = terminal / np.linalg.norm(terminal)

    def rhs(distance_m, state):
        x = x0 + x_gradient * (distance_m / 1000)
        return matrix(x) @ state

    solution = solve_ivp(rhs, ((turn_height + buffer) * 1000, 0.), terminal,
                         method="DOP853", rtol=2e-11, atol=2e-13)
    if not solution.success or not np.all(np.isfinite(solution.y[:, -1])):
        raise RuntimeError(f"X Maxwell reference integration failed: {solution.message}")

    normal_k = k0 * np.sqrt(normal_index2(x0))
    mode_values, mode_vectors = np.linalg.eig(matrix(x0))
    up_index = int(np.argmin(np.abs(mode_values - 1j * normal_k)))
    down_index = int(np.argmin(np.abs(mode_values + 1j * normal_k)))
    if up_index == down_index:
        raise RuntimeError("X Maxwell modes cannot be separated at the reference plane")
    modes = mode_vectors[:, [up_index, down_index]]
    if np.any(np.abs(modes[1]) < 1e-14):
        raise RuntimeError("X Maxwell mode has a vanishing H_v normalization")
    modes = modes / modes[1]
    incoming, outgoing = np.linalg.solve(modes, solution.y[:, -1])
    if abs(incoming) == 0 or not np.isfinite(incoming) or not np.isfinite(outgoing):
        raise RuntimeError("X Maxwell incident field is invalid at the reference plane")
    return {"r_canonical": complex(outgoing / incoming),
            "turn_height_km": float(turn_height),
            "normal_k_rad_m": float(normal_k),
            "reference_method": "maxwell_X_Hv",
            "evanescent_buffer_km": buffer}
