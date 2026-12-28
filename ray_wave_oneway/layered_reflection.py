"""Power-normalized O/X reflection for a magnetized linear-Ne layer."""

from __future__ import annotations

import numpy as np
from scipy.constants import c
from scipy.linalg import eigvals, expm
from scipy.optimize import brentq

from models.geomagnetic_field_3d import GYRO_MHZ_PER_T
from models.ray_tracer_ah_3d_ecef import COORDINATE_MODEL
from models.vector_pe_3d import (
    ETA0_OHM,
    berreman_matrix_uniform,
    cold_plasma_dielectric_tensor,
)
from .local_wave import MediumSnapshot, modal_ports
from .full_field_turns import full_field_turns


def layered_reflection_operator(frequency_hz, ku_rad_m, kv_rad_m, ne0_m3,
                                ne_gradient_m3_per_km, B_v_T, plasma_coefficient, *,
                                start_height_km=None, match_gap_km=1.,
                                evanescent_buffer_km=.75, step_m=5., ne_profile=None,
                                B_suv_T=None):
    """Return the O/X reflection block at a per-wavevector matching plane.

    Heights are relative to the window's upper face.  The local s/u/v frame
    defaults to B along v; B_suv_T may supply a full three-component field
    whose v component agrees with B_v_T. The density grows with s and k_u/k_v
    are in rad/m. R maps forward to backward 1-W ports in O/X order. With a frozen
    ne_profile, ne0_m3 and ne_gradient_m3_per_km can both be None; a supplied
    ne0_m3 must match the profile and the supplied gradient is not used.
    """
    values = (frequency_hz, ku_rad_m, kv_rad_m, B_v_T, plasma_coefficient,
              match_gap_km, evanescent_buffer_km, step_m)
    density_values = tuple(value for value in (ne0_m3, ne_gradient_m3_per_km)
                           if value is not None)
    if ne_profile is None and len(density_values) != 2:
        raise ValueError("linear background requires density and density gradient")
    values = values + density_values
    if any(np.ndim(value) != 0 or not np.isrealobj(value) for value in values):
        raise ValueError("layered reflection parameters must be real scalars")
    try:
        frequency, ku, kv, field, coefficient, gap, buffer, max_step = (
            float(value) for value in values[:8])
        ne0 = None if ne0_m3 is None else float(ne0_m3)
        gradient = None if ne_gradient_m3_per_km is None else float(ne_gradient_m3_per_km)
        requested_start = None if start_height_km is None else float(start_height_km)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("layered reflection parameters must be real scalars") from exc
    if not np.all(np.isfinite(tuple(float(value) for value in values))):
        raise ValueError("layered reflection parameters must be finite")
    if B_suv_T is None:
        field_vector = np.array([0., 0., field])
    else:
        try:
            field_vector = np.asarray(B_suv_T, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("B_suv_T must be a finite real three-vector") from exc
        if (field_vector.shape != (3,) or not np.all(np.isfinite(field_vector))
                or not np.isclose(field_vector[2], field, rtol=1.e-12, atol=1.e-18)):
            raise ValueError("B_suv_T must be finite and agree with B_v_T")
    field_magnitude = float(np.linalg.norm(field_vector))
    if (frequency <= 0 or (ne0 is not None and ne0 < 0)
            or (gradient is not None and gradient <= 0) or coefficient <= 0 or field_magnitude == 0
            or gap <= 0 or buffer <= 0 or max_step <= 0):
        raise ValueError("frequency, density gradient, nonzero B, coefficient, gap, buffer, and step must be valid")
    if requested_start is not None and (not np.isfinite(requested_start) or requested_start < 0):
        raise ValueError("start_height_km must be finite and nonnegative")
    gyro_ratio = GYRO_MHZ_PER_T * 1e6 * field_magnitude / frequency
    if not np.isfinite(gyro_ratio) or gyro_ratio >= 1:
        raise ValueError("reference requires frequency above the electron gyrofrequency")

    if ne_profile is not None:
        if not all(hasattr(ne_profile, name) for name in ("ne_at_offset", "max_offset_km")):
            raise TypeError("ne_profile must provide frozen density and an upper offset domain")
        profile_ne0 = float(ne_profile.ne_at_offset(0.))
        if ne0 is not None and not np.isclose(ne0, profile_ne0, rtol=1e-12, atol=0.):
            raise ValueError("ne0_m3 differs from the profile at the window")
        ne0 = profile_ne0
        max_profile_height = float(ne_profile.max_offset_km)
        if not np.isfinite(max_profile_height) or max_profile_height <= 0:
            raise ValueError("profile must extend above the window")

    omega = 2 * np.pi * frequency
    k0 = omega / c
    x0 = coefficient * ne0 / frequency**2
    x_gradient = None if ne_profile is not None else coefficient * gradient / frequency**2
    if not np.all(np.isfinite((k0, x0))) or (x_gradient is not None and
                                              (not np.isfinite(x_gradient) or x_gradient <= 0)):
        raise ValueError("layered reflection scales exceed finite numerical range")

    def density_x(height_km):
        if ne_profile is None:
            return x0 + x_gradient * height_km
        return coefficient * ne_profile.ne_at_offset(height_km) / frequency**2

    if ne_profile is not None:
        samples = np.array([density_x(height) for height in np.linspace(0., max_profile_height, 33)])
        if np.any(np.diff(samples) < -1e-12) or samples[-1] <= samples[0]:
            raise ValueError("profile domain must be monotonic increasing above the window")
    epsilon_zero = cold_plasma_dielectric_tensor(
        omega, 0., field_vector, plasma_coefficient=coefficient)
    epsilon_per_x = cold_plasma_dielectric_tensor(
        omega, frequency**2 / coefficient, field_vector, plasma_coefficient=coefficient) - epsilon_zero
    resonance_x = -epsilon_zero[0, 0].real / epsilon_per_x[0, 0].real
    if not np.isfinite(resonance_x) or resonance_x <= x0:
        raise ValueError("window must lie below the longitudinal plasma resonance")

    turn_k_s = (0., 0.)
    if field_vector[0] == 0. and field_vector[1] == 0.:
        # Preserve the established transverse-field zero-k_s result exactly.
        tangential_n = np.array([0., ku / k0, kv / k0])
        cutoff_matrix = epsilon_zero + np.outer(tangential_n, tangential_n) - (
            tangential_n @ tangential_n) * np.eye(3)
        cutoff_x = eigvals(-cutoff_matrix, epsilon_per_x)
        roots = sorted(value.real for value in cutoff_x
                       if np.isfinite(value) and abs(value.imag) < 1e-9
                       and x0 < value.real < resonance_x)
    else:
        roots, turn_k_s = full_field_turns(epsilon_zero, epsilon_per_x, omega,
                                           ku, kv, x0, resonance_x)
    if len(roots) != 2:
        raise ValueError("window must have two low-density O/X turning points")
    if ne_profile is None:
        turns = tuple(float((value - x0) / x_gradient) for value in roots)
        resonance_height = float((resonance_x - x0) / x_gradient)
    else:
        if roots[-1] >= samples[-1]:
            raise ValueError("both turning points must lie inside the increasing profile domain")
        turns = tuple(float(brentq(lambda height: density_x(height) - value,
                                   0., max_profile_height, xtol=5e-14, rtol=1e-14))
                      for value in roots)
        resonance_height = None
        if samples[-1] >= resonance_x:
            resonance_height = float(brentq(lambda height: density_x(height) - resonance_x,
                                            0., max_profile_height, xtol=5e-14, rtol=1e-14))
    match_height = turns[0] - gap if requested_start is None else requested_start
    if match_height < 0 or match_height >= turns[0]:
        raise ValueError("matching plane must lie between the window and both turning points")
    top_height = turns[1] + buffer
    if ne_profile is not None and top_height > max_profile_height:
        raise ValueError("evanescent buffer lies outside the increasing profile domain")
    top_x = density_x(top_height)
    if top_x >= resonance_x:
        raise ValueError("evanescent buffer reaches the longitudinal plasma resonance")

    scale = np.diag([1., 1., ETA0_OHM, ETA0_OHM])
    scale_inverse = np.diag([1., 1., 1 / ETA0_OHM, 1 / ETA0_OHM])

    def direct_operator(x):
        epsilon = epsilon_zero + x * epsilon_per_x
        return scale @ berreman_matrix_uniform(epsilon, omega, ku, kv) @ scale_inverse

    # epsilon_ss times the scalar Berreman matrix is quadratic in density.
    h = .25 * resonance_x
    def numerator(x):
        return direct_operator(x) * (epsilon_zero[0, 0] + x * epsilon_per_x[0, 0])

    constant = numerator(0.)
    middle = numerator(h)
    upper = numerator(2 * h)
    quadratic = (upper - 2 * middle + constant) / (2 * h * h)
    linear = (middle - constant) / h - quadratic * h

    def operator(x):
        return (constant + x * linear + x * x * quadratic) / (
            epsilon_zero[0, 0] + x * epsilon_per_x[0, 0])

    probe = .73 * resonance_x
    direct_probe = direct_operator(probe)
    operator_error = float(np.linalg.norm(operator(probe) - direct_probe) /
                           np.linalg.norm(direct_probe))
    if not np.isfinite(operator_error) or operator_error > 1e-10:
        raise RuntimeError("density-polynomial Maxwell reconstruction failed")

    values, vectors = np.linalg.eig(1j * operator(top_x))
    decaying = np.flatnonzero(values.real < -k0 * 1e-9)
    if len(decaying) != 2:
        raise ValueError("buffer does not contain two decaying Maxwell modes")
    subspace = np.linalg.qr(vectors[:, decaying])[0]
    steps = int(np.ceil((top_height - match_height) * 1000 / max_step))
    distance_m = (top_height - match_height) * 1000 / steps
    dz_km = distance_m / 1000
    gauss_offset = np.sqrt(3) / 6
    for index in range(steps):
        x1 = density_x(top_height - (index + .5 - gauss_offset) * dz_km)
        x2 = density_x(top_height - (index + .5 + gauss_offset) * dz_km)
        a1 = -1j * operator(x1)
        a2 = -1j * operator(x2)
        magnus = (distance_m * (a1 + a2) / 2
                  - np.sqrt(3) * distance_m**2 * (a1 @ a2 - a2 @ a1) / 12)
        subspace = np.linalg.qr(expm(magnus) @ subspace)[0]

    match_ne = (ne0 + gradient * match_height if ne_profile is None
                else ne_profile.ne_at_offset(match_height))
    snapshot = MediumSnapshot(frequency, 0., np.array([6371., 0., 0.]), match_ne,
                              field_vector, 0., coefficient, 6371., COORDINATE_MODEL, .02)
    ports = modal_ports(snapshot, np.eye(3), ku, kv)
    modes = (*ports.forward, *ports.backward)
    if tuple(mode.label for mode in modes) != ("O", "X", "O", "X"):
        raise ValueError("matching plane must provide propagating O/X ports")
    port_matrix = scale @ np.column_stack([mode.state for mode in modes])
    amplitudes = np.linalg.solve(port_matrix, subspace)
    incoming, outgoing = amplitudes[:2], amplitudes[2:]
    reflection = np.linalg.solve(incoming.T, outgoing.T).T
    return {"R": reflection, "mode_order": ("O", "X"), "ports": ports,
            "match_height_km": float(match_height), "turn_heights_km": turns,
            "evanescent_buffer_km": buffer, "step_m": float(distance_m),
            "step_count": steps,
            "unitarity_residual": float(np.linalg.norm(reflection.conj().T @ reflection - np.eye(2))),
            "incident_condition": float(np.linalg.cond(incoming)),
            "operator_reconstruction_residual": operator_error,
            "turn_k_s_rad_m": turn_k_s,
            "B_suv_T": field_vector.copy(),
            "resonance_height_km": resonance_height}
