"""Single propagating AH mode for path transport with other roots evanescent."""
from __future__ import annotations

import numpy as np
from scipy.constants import c

from models.dispersion_ah import appleton_hartree_roots
from models.vector_pe_3d import ETA0_OHM, berreman_matrix_uniform, dielectric_tensor_local
from .local_wave import _make_mode


def selected_forward_mode(snapshot, basis, tangent_k_rad_m, label):
    """Return selected propagating Maxwell mode and nearest eigenvalue gap.

    The other roots may be evanescent. This is an exterior ray-field adapter,
    not a replacement for the complete scattering-window port system.
    """
    if label not in ("O", "X") or snapshot.collision_s != 0.:
        raise ValueError("selected-mode transport requires one lossless O/X branch")
    basis = np.asarray(basis, dtype=float)
    ku, kv = np.asarray(tangent_k_rad_m, dtype=float)
    epsilon = dielectric_tensor_local(snapshot.epsilon(), basis)
    omega = snapshot.omega
    k0 = omega/c
    scale = np.diag([1., 1., ETA0_OHM, ETA0_OHM])
    matrix = scale @ berreman_matrix_uniform(epsilon, omega, ku, kv) @ np.linalg.inv(scale)
    values, vectors = np.linalg.eig(matrix)
    field = basis.T @ snapshot.B_ecef_T
    magnitude = float(np.linalg.norm(field))
    if magnitude <= 1.e-18:
        raise ValueError("selected AH polarization is undefined for zero magnetic field")
    gyro_mhz = 27_992_489_872.333*magnitude/1.e6
    candidates = []
    for index, value in enumerate(values):
        if abs(value.imag) > 1.e-8*k0:
            continue
        k = np.array([value.real, ku, kv])
        roots = appleton_hartree_roots(omega, snapshot.Ne_m3, k, field/magnitude, gyro_mhz,
                                      plasma_coefficient=snapshot.plasma_coefficient)
        n2 = float(np.dot(k, k)/k0**2)
        errors = {branch: abs(root-n2) for branch, root in roots.items()}
        if not np.isfinite(errors[label]) or errors[label] > min(errors.values()) + 1.e-9:
            continue
        state = np.linalg.solve(scale, vectors[:, index])
        try:
            mode = _make_mode(label, k, state, epsilon, omega, ku, kv, basis)
        except ValueError:
            continue
        if mode.direction == 1:
            candidates.append((errors[label], index, mode))
    if not candidates:
        raise ValueError(f"no forward propagating {label} Maxwell mode")
    _, index, mode = min(candidates, key=lambda item: item[0])
    gap = float(min(abs(values[index]-other) for j, other in enumerate(values) if j != index))
    if not np.isfinite(gap) or gap <= 0.:
        raise ValueError("selected Maxwell mode is spectrally degenerate")
    return mode, gap
