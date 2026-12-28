"""Evaluate the S4n vector vacuum spectrum at arbitrary physical ECEF points.

The spectrum is summed in full; no points are obtained by rotating or
interpolating the horizontal 200 km grid.  The scalar whose phase is reported
is the fixed physical S4n source-v component of E, independent of port gauges.
"""

from __future__ import annotations

import numpy as np


def evaluate_at_ecef(source, points_ecef_km, transverse_axes_ecef, *, chunk_size=8):
    """Evaluate E/H and physical phase derivatives on given ECEF points.

    ``source`` is a normalized S4n VectorVacuumSource. ``points_ecef_km`` has
    shape (N,3), and ``transverse_axes_ecef`` has orthonormal columns (3,2).
    The full spectrum is evaluated with exp(i*k.r-i*omega*t), at t=0.  Fields
    are in SI and derivatives are per metre.  The spectrum is a vacuum
    continuation of the specified upward source, not an AH propagation solve.
    """
    points = np.asarray(points_ecef_km, dtype=float)
    axes = np.asarray(transverse_axes_ecef, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) == 0
            or axes.shape != (3, 2) or not np.all(np.isfinite(points))
            or not np.all(np.isfinite(axes))
            or not np.allclose(axes.T @ axes, np.eye(2), rtol=0., atol=1e-12)
            or not isinstance(chunk_size, int) or chunk_size < 1):
        raise ValueError("invalid ECEF points, transverse axes or chunk size")
    basis = source.basis_ecef
    position_m = 1000.*(points-source.origin_ecef_km) @ basis
    k_local = np.stack((source.ks, source.ku, source.kv), axis=-1).reshape(-1, 3)
    k_ecef = k_local @ basis.T
    carrier_local = np.array([source.carrier_ks, source.carrier_ku, 0.])
    carrier_ecef = basis @ carrier_local
    dk = k_ecef-carrier_ecef
    electric_k = source.e_spectrum.reshape(-1, 3) @ basis.T
    magnetic_k = source.h_spectrum.reshape(-1, 3) @ basis.T
    ev_k = source.e_spectrum[..., 2].reshape(-1)
    # Differentiate only the slowly varying envelope.  The carrier is added
    # back analytically, avoiding cancellation in the phase Hessian.
    first = 1j*dk*ev_k[:, None]
    pairs = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
    second = np.column_stack([-dk[:, a]*dk[:, b]*ev_k for a, b in pairs])
    curl_e = 1j*np.cross(k_ecef, electric_k)
    curl_h = 1j*np.cross(k_ecef, magnetic_k)
    div_e = 1j*np.sum(k_ecef*electric_k, axis=1)
    div_h = 1j*np.sum(k_ecef*magnetic_k, axis=1)
    weights = np.column_stack((electric_k, magnetic_k, first, second,
                               curl_e, curl_h, div_e, div_h))
    output = np.empty((len(points), weights.shape[1]), dtype=complex)
    for start in range(0, len(points), chunk_size):
        stop = min(start+chunk_size, len(points))
        phase = np.exp(1j*(position_m[start:stop] @ k_local.T))
        output[start:stop] = phase @ weights / source.case.grid_size**2
    electric, magnetic = output[:, :3], output[:, 3:6]
    ev = electric @ basis[:, 2]
    valid = ((np.abs(ev) > 1e-12*np.linalg.norm(electric, axis=1)) &
             (np.abs(ev) > 1e-20))
    inverse = np.zeros_like(ev)
    np.divide(1., ev, out=inverse, where=valid)
    first_ratio = output[:, 6:9]*inverse[:, None]
    gradient_ecef = carrier_ecef + np.imag(first_ratio)
    log_amplitude_gradient_ecef = np.real(first_ratio)
    hess_ecef = np.empty((len(points), 3, 3), dtype=float)
    log_amplitude_hess_ecef = np.empty((len(points), 3, 3), dtype=float)
    for col, (a, b) in enumerate(pairs):
        second_log = output[:, 9+col]*inverse - first_ratio[:, a]*first_ratio[:, b]
        hess_ecef[:, a, b] = np.imag(second_log)
        hess_ecef[:, b, a] = hess_ecef[:, a, b]
        log_amplitude_hess_ecef[:, a, b] = np.real(second_log)
        log_amplitude_hess_ecef[:, b, a] = log_amplitude_hess_ecef[:, a, b]
    gradient_ecef[~valid] = np.nan
    log_amplitude_gradient_ecef[~valid] = np.nan
    hess_ecef[~valid] = np.nan
    log_amplitude_hess_ecef[~valid] = np.nan
    ref_phase = position_m @ carrier_local
    return {"position_ecef_km": points.copy(), "transverse_axes_ecef": axes.copy(),
            "electric_ecef_V_m": electric, "magnetic_ecef_A_m": magnetic,
            "ev_V_m": ev, "phase_valid": valid,
            "reference_phase_rad": ref_phase, "ev_phase_rad": np.angle(ev),
            "ev_envelope_phase_rad": np.angle(ev*np.exp(-1j*ref_phase)),
            "phase_gradient_ecef_rad_m": gradient_ecef,
            "phase_hessian_ecef_rad_m2": hess_ecef,
            "phase_gradient_transverse_rad_m": gradient_ecef @ axes,
            "log_amplitude_gradient_transverse_m": log_amplitude_gradient_ecef @ axes,
            "phase_hessian_transverse_rad_m2": np.einsum("ai,nab,bj->nij", axes, hess_ecef, axes),
            "log_amplitude_hessian_transverse_m2": np.einsum(
                "ai,nab,bj->nij", axes, log_amplitude_hess_ecef, axes),
            "curl_e_V_m2": output[:, 15:18], "curl_h_A_m2": output[:, 18:21],
            "div_e_V_m2": output[:, 21], "div_h_A_m2": output[:, 22]}
