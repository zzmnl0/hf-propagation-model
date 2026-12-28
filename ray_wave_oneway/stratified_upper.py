"""Planar AH-equivalent O/X transport between window and pre-turning face.

The ECEF AH ray tracer is unchanged.  This separate implementation is for a
frozen planar Ne profile and a constant magnetic field along local v: the
transverse wavevector is conserved and the plane action is integral(k_s dz).
It is a one-way power-port approximation; the matching face must lie below
both turning points.  The localized Maxwell reflector supplies the turning.
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.constants import c, epsilon_0, mu_0
from scipy.optimize import linear_sum_assignment

from models.dispersion_ah import appleton_hartree_roots
from models.geomagnetic_field_3d import ConstantGeomagneticField3D
from models.vector_pe_3d import ETA0_OHM
from .background_profile import PlaneNeProfile
from .local_wave import MediumSnapshot, ModalPorts, _make_mode, modal_ports
from .propagation import _power_inner
from .reflection_transport import _ordered, _unitary_overlap


def _berreman_batch(epsilon, omega, ku, kv):
    """Vectorized 4-component Maxwell operator in SI units, same state as ports."""
    e = np.asarray(epsilon, dtype=complex)
    if e.ndim != 3 or e.shape[1:] != (3, 3):
        raise ValueError("epsilon must have shape (n, 3, 3)")
    if np.any(np.abs(e[:, 0, 0]) < 1e-12):
        raise ValueError("singular longitudinal dielectric component")
    n = len(e)
    es = np.zeros((n, 4), dtype=complex)
    hs = np.zeros((n, 4), dtype=complex)
    es[:, 0] = -e[:, 0, 1] / e[:, 0, 0]
    es[:, 1] = -e[:, 0, 2] / e[:, 0, 0]
    es[:, 2] = kv / (omega * epsilon_0 * e[:, 0, 0])
    es[:, 3] = -ku / (omega * epsilon_0 * e[:, 0, 0])
    hs[:, 0] = -kv / (omega * mu_0)
    hs[:, 1] = ku / (omega * mu_0)
    matrix = np.zeros((n, 4, 4), dtype=complex)
    matrix[:, 0, :] = ku * es
    matrix[:, 0, 3] += omega * mu_0
    matrix[:, 1, :] = kv * es
    matrix[:, 1, 2] -= omega * mu_0
    matrix[:, 2, :] = ku * hs - omega * epsilon_0 * e[:, 2, 0, None] * es
    matrix[:, 2, 0] -= omega * epsilon_0 * e[:, 2, 1]
    matrix[:, 2, 1] -= omega * epsilon_0 * e[:, 2, 2]
    matrix[:, 3, :] = kv * hs + omega * epsilon_0 * e[:, 1, 0, None] * es
    matrix[:, 3, 0] += omega * epsilon_0 * e[:, 1, 1]
    matrix[:, 3, 1] += omega * epsilon_0 * e[:, 1, 2]
    return matrix


def _endpoint_check(actual, expected, ku, kv):
    """Allow arbitrary endpoint phase, while requiring the same local modes."""
    for direction, group in ((1, "forward"), (-1, "backward")):
        for port, reference in zip(_ordered(getattr(actual, group)),
                                   _ordered(getattr(expected, group))):
            if (port.direction != direction or
                    not np.allclose(port.basis_suv_ecef, np.eye(3), rtol=0, atol=1e-12) or
                    not np.allclose(port.k_suv_rad_m[1:], [ku, kv], rtol=1e-12, atol=1e-12) or
                    not np.allclose(port.k_suv_rad_m, reference.k_suv_rad_m,
                                    rtol=1e-9, atol=1e-11)):
                raise ValueError("endpoint O/X port does not match the local medium")
            overlap = direction * _power_inner(reference.electric_suv, reference.magnetic_suv,
                                               port.electric_suv, port.magnetic_suv)
            if not np.isfinite(overlap) or abs(abs(overlap) - 1.) > 1e-7:
                raise ValueError("endpoint O/X port is not power-normalized in this medium")


def stratified_upper_transport(case, frequency_hz, ku_rad_m, kv_rad_m,
                               match_height_km, start_ports, match_ports, *, model,
                               overlap_samples=201, quadrature_order=4):
    """Return power-normalized O/X matrices from/to the pre-turning face.

    Inputs ``start_ports`` and ``match_ports`` are the actual window-top and
    reflector-match modal ports, including their complex phase conventions.
    ``T_up`` maps their forward amplitudes window -> match; ``T_down`` maps
    backward amplitudes match -> window.  The return dictionary also contains
    numerical diagnostics in ``meta``.  Heights are km and wavevectors rad/m.
    """
    scalars = np.asarray([frequency_hz, ku_rad_m, kv_rad_m, match_height_km,
                          case.medium_time_s], dtype=float)
    if (not np.all(np.isfinite(scalars)) or frequency_hz <= 0 or
            match_height_km <= 0):
        raise ValueError("finite frequency and wavevectors, positive match height required")
    if not isinstance(overlap_samples, (int, np.integer)) or overlap_samples < 3:
        raise ValueError("overlap_samples must be an integer >= 3")
    if quadrature_order not in (2, 4):
        raise ValueError("quadrature_order must be 2 or 4")
    if not np.isclose(model.freq_MHz * 1e6, frequency_hz, rtol=1e-13, atol=1e-6):
        raise ValueError("model and requested frequencies differ")
    origin = np.asarray(case.upper_origin, dtype=float)
    profile = model.provider
    if (origin.shape != (3,) or not np.all(np.isfinite(origin)) or
            not isinstance(profile, PlaneNeProfile) or
            not np.allclose(profile.normal_ecef, [1., 0., 0.], rtol=0, atol=1e-12) or
            not np.allclose(profile.reference_ecef_km, origin, rtol=0, atol=1e-9)):
        raise ValueError("the upper segment requires the controlled planar Ne profile")
    field = model.geomagnetic_provider
    if (not isinstance(field, ConstantGeomagneticField3D) or
            not np.allclose(field.b_ecef_T, [0., 0., case.magnetic_field_v_T],
                            rtol=1e-12, atol=1e-18) or case.magnetic_field_v_T == 0):
        raise ValueError("a nonzero constant B field along v is required")
    if model.collision_s != 0:
        raise ValueError("only a lossless upper segment is supported")

    z = np.linspace(0., float(match_height_km), overlap_samples)
    ref = MediumSnapshot.from_ah_model(model, origin, case.medium_time_s)
    end = MediumSnapshot.from_ah_model(model, origin + np.array([z[-1], 0., 0.]),
                                       case.medium_time_s)
    expected_start = modal_ports(ref, np.eye(3), ku_rad_m, kv_rad_m)
    expected_end = modal_ports(end, np.eye(3), ku_rad_m, kv_rad_m)
    _endpoint_check(start_ports, expected_start, ku_rad_m, kv_rad_m)
    _endpoint_check(match_ports, expected_end, ku_rad_m, kv_rad_m)
    if ref.Ne_m3 <= 0:
        raise ValueError("nonzero reference Ne required for the planar tensor")
    eye = np.eye(3, dtype=complex)
    susceptibility = ref.epsilon() - eye
    scale = np.array([1., 1., ETA0_OHM, ETA0_OHM])
    k0 = ref.omega / c

    def epsilon_at(levels):
        density = np.asarray([profile.ne_at_offset(float(level), t=case.medium_time_s)
                              for level in levels], dtype=float)
        if not np.all(np.isfinite(density)) or np.any(density < 0):
            raise ValueError("invalid planar electron density")
        # Lossless cold-plasma susceptibility is linear in Ne for fixed f and B.
        epsilon = eye + susceptibility * (density[:, None, None] / ref.Ne_m3)
        return density, epsilon

    def eigenvalues(epsilon, *, vectors=False):
        operator = _berreman_batch(epsilon, ref.omega, ku_rad_m, kv_rad_m)
        scaled = operator * scale[None, :, None] / scale[None, None, :]
        return np.linalg.eig(scaled) if vectors else np.linalg.eigvals(scaled)

    density, epsilon = epsilon_at(z[1:-1])
    values, vectors = eigenvalues(epsilon, vectors=True)
    b = ref.B_ecef_T
    bhat = b / np.linalg.norm(b)
    gyro_mhz = 27_992_489_872.333 * np.linalg.norm(b) / 1e6
    ports = [start_ports]
    for j in range(overlap_samples - 2):
        modes = []
        for a, value in enumerate(values[j]):
            if abs(value.imag) > 1e-8 * k0:
                raise ValueError("upper segment has nonpropagating modes")
            k = np.array([value.real, ku_rad_m, kv_rad_m])
            roots = appleton_hartree_roots(
                ref.omega, density[j], k, bhat, gyro_mhz,
                plasma_coefficient=ref.plasma_coefficient)
            n2 = float(np.dot(k, k) / (k0 * k0))
            label = min(roots, key=lambda name: abs(roots[name] - n2))
            if not np.isfinite(roots[label].real) or roots[label].real <= ref.near_cutoff_n2:
                raise ValueError("upper segment O/X mode is at or below cutoff")
            modes.append(_make_mode(label, k, vectors[j, :, a] / scale, epsilon[j],
                                    ref.omega, ku_rad_m, kv_rad_m, np.eye(3)))
        up = tuple(sorted((x for x in modes if x.direction == 1), key=lambda x: x.label))
        down = tuple(sorted((x for x in modes if x.direction == -1), key=lambda x: x.label))
        if (len(up) != 2 or len(down) != 2 or
                {x.label for x in up} != {"O", "X"} or
                {x.label for x in down} != {"O", "X"}):
            raise ValueError("upper segment O/X modes cannot be uniquely identified")
        ports.append(ModalPorts(up, down))
    ports.append(match_ports)
    ks = np.asarray([[port.k_suv_rad_m[0] for port in
                      _ordered(group.forward) + _ordered(group.backward)] for group in ports])

    points, weights = leggauss(quadrature_order)
    fractions = .5 * (points + 1.)
    nodes = (z[:-1, None] + np.diff(z)[:, None] * fractions).ravel()
    predicted = (ks[:-1, None, :] * (1. - fractions[None, :, None]) +
                 ks[1:, None, :] * fractions[None, :, None]).reshape(-1, 4)
    _, quadrature_epsilon = epsilon_at(nodes)
    candidates = eigenvalues(quadrature_epsilon)
    if np.max(np.abs(candidates.imag)) > 1e-8 * k0:
        raise ValueError("upper segment quadrature has nonpropagating modes")
    matched = np.empty_like(predicted)
    min_gap = np.inf
    max_assignment_error = 0.
    for j, candidate in enumerate(candidates):
        rows, cols = linear_sum_assignment(np.abs(predicted[j, :, None] - candidate[None, :]))
        matched[j, rows] = candidate[cols].real
        gaps = np.abs(candidate[:, None] - candidate[None, :])
        np.fill_diagonal(gaps, np.inf)
        gap = float(np.min(gaps))
        residual = float(np.max(np.abs(predicted[j] - matched[j])))
        if not np.isfinite(gap) or gap <= 0 or residual >= .45 * gap:
            raise ValueError("ambiguous quadrature O/X branch; refine overlap sampling")
        min_gap = min(min_gap, gap)
        max_assignment_error = max(max_assignment_error, residual)
    weighted = np.einsum("ijk,j->ik", matched.reshape(overlap_samples-1,
                                                       quadrature_order, 4), weights)
    increment = weighted * np.diff(z)[:, None] * 500.

    def assemble(direction):
        sequence = ports if direction == 1 else ports[::-1]
        delta = increment[:, :2] if direction == 1 else -increment[::-1, 2:]
        matrix = np.eye(2, dtype=complex)
        max_polar = 0.
        max_offdiag = 0.
        for j, (old, new) in enumerate(zip(sequence[:-1], sequence[1:])):
            left = _ordered(new.forward if direction == 1 else new.backward)
            right = _ordered(old.forward if direction == 1 else old.backward)
            overlap, polar = _unitary_overlap(left, right, direction)
            half = np.diag(np.exp(.5j * delta[j]))
            matrix = half @ overlap @ half @ matrix
            max_polar = max(max_polar, polar)
            max_offdiag = max(max_offdiag, float(abs(overlap[0, 1])),
                              float(abs(overlap[1, 0])))
        return matrix, np.sum(delta, axis=0), max_polar, max_offdiag

    up, up_phase, up_polar, up_mix = assemble(1)
    down, down_phase, down_polar, down_mix = assemble(-1)
    unitary = max(float(np.linalg.norm(up.conj().T @ up - np.eye(2), 2)),
                  float(np.linalg.norm(down.conj().T @ down - np.eye(2), 2)))
    return {"T_up": up, "T_down": down,
            "meta": {"overlap_samples": int(overlap_samples),
                     "quadrature_order": int(quadrature_order),
                     "phase_up_rad_O_X": up_phase, "phase_down_rad_O_X": down_phase,
                     "max_overlap_polar_deviation": max(up_polar, down_polar),
                     "max_step_overlap_offdiagonal": max(up_mix, down_mix),
                     "min_quadrature_root_gap_rad_m": min_gap,
                     "max_quadrature_assignment_error_rad_m": max_assignment_error,
                     "unitarity_residual": unitary}}
