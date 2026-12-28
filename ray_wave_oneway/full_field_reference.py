"""Independent Maxwell-ODE reference for the local full-field reflector."""

from __future__ import annotations

import numpy as np
from scipy.constants import c
from scipy.integrate import solve_ivp

from models.vector_pe_3d import ETA0_OHM, cold_plasma_dielectric_tensor


def cartesian_maxwell_matrix(epsilon, omega, ku, kv):
    """Derive the four tangential-field equations directly from curl E/H.

    The state is (E_u, E_v, eta0 H_u, eta0 H_v), the time convention is
    exp(-i omega t), and the evolution is d(state)/ds = i M state.
    """
    k0 = omega / c
    u, v = ku / k0, kv / k0
    es = np.array([-epsilon[0, 1], -epsilon[0, 2], v, -u]) / epsilon[0, 0]
    hs = np.array([-v, u, 0., 0.])
    matrix = np.zeros((4, 4), dtype=complex)
    matrix[0] = u * es
    matrix[0, 3] += 1.
    matrix[1] = v * es
    matrix[1, 2] -= 1.
    matrix[2] = u * hs - epsilon[2, 0] * es
    matrix[2, :2] -= epsilon[2, 1:]
    matrix[3] = v * hs + epsilon[1, 0] * es
    matrix[3, :2] += epsilon[1, 1:]
    return k0 * matrix


def ode_reflection_reference(frequency_hz, ku, kv, density_at_offset, B_suv_T,
                             plasma_coefficient, match_height_km, top_height_km,
                             ports, *, segment_m=50., rtol=2.e-9, atol=2.e-11):
    """Integrate the outgoing top subspace downward with adaptive DOP853.

    QR between independent ODE segments keeps the two-dimensional subspace
    conditioned. The finite upper boundary is the same local outgoing-mode
    condition as the production calculation; this validates the integration
    and Maxwell construction, not the choice of an infinite upper boundary.
    """
    omega = 2. * np.pi * frequency_hz
    k0 = omega / c
    epsilon_zero = cold_plasma_dielectric_tensor(
        omega, 0., B_suv_T, plasma_coefficient=plasma_coefficient)
    epsilon_per_ne = (cold_plasma_dielectric_tensor(
        omega, 1.e11, B_suv_T, plasma_coefficient=plasma_coefficient)
        - epsilon_zero) / 1.e11

    def matrix(height_m):
        epsilon = epsilon_zero + epsilon_per_ne * density_at_offset(height_m / 1000.)
        return cartesian_maxwell_matrix(epsilon, omega, ku, kv)

    top_m = top_height_km * 1000.
    bottom_m = match_height_km * 1000.
    values, vectors = np.linalg.eig(1j * matrix(top_m))
    decaying = np.flatnonzero(values.real < -k0 * 1.e-9)
    if len(decaying) != 2:
        raise ValueError("reference upper boundary needs two decaying modes")
    subspace = np.linalg.qr(vectors[:, decaying])[0]
    steps = int(np.ceil((top_m - bottom_m) / segment_m))
    if steps < 1:
        raise ValueError("reference requires a positive layer thickness")
    bounds = np.linspace(top_m, bottom_m, steps + 1)
    evaluations = 0
    for start, stop in zip(bounds[:-1], bounds[1:]):
        def rhs(height_m, flat):
            return (1j * matrix(height_m) @ flat.reshape(4, 2)).ravel()

        solved = solve_ivp(rhs, (start, stop), subspace.ravel(), method="DOP853",
                           rtol=rtol, atol=atol, t_eval=[stop])
        if not solved.success:
            raise RuntimeError("independent Maxwell ODE failed: " + solved.message)
        subspace = np.linalg.qr(solved.y[:, -1].reshape(4, 2))[0]
        evaluations += solved.nfev
    scale = np.diag([1., 1., ETA0_OHM, ETA0_OHM])
    port_matrix = scale @ np.column_stack(
        [mode.state for mode in (*ports.forward, *ports.backward)])
    amplitudes = np.linalg.solve(port_matrix, subspace)
    reflection = np.linalg.solve(amplitudes[:2].T, amplitudes[2:].T).T
    return {"R": reflection, "nfev": evaluations, "segments": steps}
