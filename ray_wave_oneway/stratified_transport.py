"""One-way, short lower-segment transport in the S4 planar background.

This is a power-port WKB approximation, not a two-way slab solver: it does
not include reflection inside the lower segment.  It is separate from the
original AH ray tracer and is restricted to the controlled, lossless planar
profile with a constant magnetic field along local v.
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss

from models.geomagnetic_field_3d import ConstantGeomagneticField3D
from .background_profile import PlaneNeProfile
from .local_wave import MediumSnapshot, modal_ports
from .reflection_transport import _ordered, _unitary_overlap


def stratified_lower_transport(case, frequency_hz, ku_rad_m, kv_rad_m,
                               receiver_ports, window_ports, *, model,
                               overlap_samples=3, quadrature_order=2):
    """Map window-bottom downgoing O/X amplitudes to receiver O/X amplitudes.

    ``receiver_ports`` and ``window_ports`` are the *actual* power-normalized
    modal ports on the receiver and window-bottom planes, respectively.  The
    output acts on their backward O/X coefficients, in that order.  Heights
    are in km and transverse wavevectors in rad/m.  The finite-frequency model
    must use the same frozen planar profile as the two supplied endpoints.

    No reflected field is returned; its omission has to be checked against a
    two-way solution for the intended background and interval.
    """
    values = np.asarray([frequency_hz, ku_rad_m, kv_rad_m,
                         case.lower_distance_km, case.medium_time_s], dtype=float)
    if not np.all(np.isfinite(values)) or frequency_hz <= 0 or case.lower_distance_km <= 0:
        raise ValueError("finite frequency, wavevectors and positive lower distance required")
    if not isinstance(overlap_samples, (int, np.integer)) or overlap_samples < 3:
        raise ValueError("overlap_samples must be an integer >= 3")
    if quadrature_order not in (2, 4):
        raise ValueError("quadrature_order must be 2 or 4")
    if not np.isclose(model.freq_MHz * 1e6, frequency_hz, rtol=1e-13, atol=1e-6):
        raise ValueError("model and requested frequencies differ")
    profile = model.provider
    if (not isinstance(profile, PlaneNeProfile) or
            not np.allclose(profile.normal_ecef, [1., 0., 0.], rtol=0, atol=1e-12)):
        raise ValueError("only the controlled ECEF-x planar Ne profile is supported")
    field = model.geomagnetic_provider
    if (not isinstance(field, ConstantGeomagneticField3D) or
            not np.allclose(field.b_ecef_T, [0., 0., case.magnetic_field_v_T],
                            rtol=1e-12, atol=1e-18) or case.magnetic_field_v_T == 0):
        raise ValueError("a nonzero constant B field along v is required")
    if model.collision_s != 0:
        raise ValueError("only a lossless exterior segment is supported")
    origin = np.asarray(case.receiver_origin, dtype=float)
    height = float(case.lower_distance_km)
    if (origin.shape != (3,) or not np.all(np.isfinite(origin)) or
            not np.allclose(origin + [height, 0., 0.], case.entrance,
                            rtol=0, atol=1e-9)):
        raise ValueError("receiver and window planes must bound the lower segment")
    for group in (receiver_ports.backward, window_ports.backward):
        for port in _ordered(group):
            if (port.direction != -1 or
                    not np.allclose(port.k_suv_rad_m[1:], [ku_rad_m, kv_rad_m],
                                    rtol=1e-12, atol=1e-12) or
                    not np.allclose(port.basis_suv_ecef, np.eye(3), rtol=0, atol=1e-12)):
                raise ValueError("endpoint ports must use the requested backward O/X basis")

    def ports_at(z_km):
        position = origin + np.array([z_km, 0., 0.])
        snapshot = MediumSnapshot.from_ah_model(model, position, case.medium_time_s)
        return modal_ports(snapshot, np.eye(3), ku_rad_m, kv_rad_m)

    z = np.linspace(0., height, overlap_samples)
    ports = [receiver_ports, *(ports_at(h) for h in z[1:-1]), window_ports]
    points, weights = leggauss(quadrature_order)
    increments = np.empty((2, overlap_samples - 1))
    for j, (a, b) in enumerate(zip(z[:-1], z[1:])):
        q = np.zeros(2)
        for point, weight in zip(points, weights):
            local = ports_at((a + b) / 2 + (b - a) * point / 2)
            q += weight * np.asarray([port.k_suv_rad_m[0]
                                      for port in _ordered(local.backward)])
        # Descending path: z decreases and backward k_s is negative.
        increments[:, j] = -500. * (b - a) * q

    total = np.eye(2, dtype=complex)
    max_polar = 0.
    max_offdiag = 0.
    descending = ports[::-1]
    for j, (old, new) in enumerate(zip(descending[:-1], descending[1:])):
        overlap, polar = _unitary_overlap(_ordered(new.backward),
                                           _ordered(old.backward), -1)
        half = np.diag(np.exp(.5j * increments[:, -(j + 1)]))
        total = half @ overlap @ half @ total
        max_polar = max(max_polar, polar)
        max_offdiag = max(max_offdiag, float(abs(overlap[0, 1])),
                          float(abs(overlap[1, 0])))

    return {"T_lower": total,
            "meta": {"overlap_samples": int(overlap_samples),
                     "quadrature_order": int(quadrature_order),
                     "phase_rad_O_X": np.sum(increments, axis=1),
                     "max_overlap_polar_deviation": max_polar,
                     "max_step_overlap_offdiagonal": max_offdiag,
                     "unitarity_residual": float(np.linalg.norm(
                         total.conj().T @ total - np.eye(2), 2)),
                     "internal_reflection": "not_included"}}
