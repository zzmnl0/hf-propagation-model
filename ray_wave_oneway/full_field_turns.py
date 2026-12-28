"""Turning points of a uniform-field, horizontally stratified cold plasma.

The longitudinal Berreman eigenvalues coalesce at a turning point.  In a
tilted magnetic field the common longitudinal wave number need not be zero,
so the zero-k_s cutoff used by the transverse-field reference is insufficient.
"""

from __future__ import annotations

import numpy as np
from scipy.constants import c
from scipy.optimize import brentq

from models.vector_pe_3d import ETA0_OHM, berreman_matrix_uniform


def full_field_turns(epsilon_zero, epsilon_per_x, omega, ku, kv, x_start,
                     resonance_x):
    """Find the first two lossless mode turning points below epsilon_ss=0.

    Returns dimensionless density X and the corresponding k_s in rad/m.  The
    search is intentionally restricted to a two-mode stop band on the low-X
    side of the longitudinal resonance; it does not cross that singularity.
    """
    k0 = float(omega / c)
    scale = np.diag([1., 1., ETA0_OHM, ETA0_OHM])
    inv_scale = np.diag([1., 1., 1. / ETA0_OHM, 1. / ETA0_OHM])

    # The numerator epsilon_ss * Berreman is quadratic in X.  Reconstructing
    # it avoids repeatedly building sparse derivative operators during the
    # root scan, without approximating the density dependence.
    def numerator(x):
        epsilon = epsilon_zero + x * epsilon_per_x
        matrix = scale @ berreman_matrix_uniform(epsilon, omega, ku, kv) @ inv_scale
        return matrix * epsilon[0, 0] / k0

    h = .25 * resonance_x
    a, mid, end = numerator(0.), numerator(h), numerator(2. * h)
    quadratic = (end - 2. * mid + a) / (2. * h * h)
    linear = (mid - a) / h - h * quadratic

    def eigenvalues(x):
        denominator = epsilon_zero[0, 0] + x * epsilon_per_x[0, 0]
        return np.linalg.eigvals((a + x * linear + x * x * quadratic) / denominator)

    def discriminant(x):
        roots = eigenvalues(x)
        differences = [roots[i] - roots[j] for i in range(4) for j in range(i)]
        # A real-coefficient quartic has a real discriminant. Its sign is
        # positive for four real roots or two complex pairs, and negative for
        # two real roots and one complex pair.
        value = np.prod(np.square(differences))
        return float(value.real)

    def propagating_count(x):
        return int(np.count_nonzero(np.abs(eigenvalues(x).imag) < 1.e-8))

    last_x = float(resonance_x * (1. - 1.e-8))
    if not x_start < last_x:
        raise ValueError("window must lie below longitudinal plasma resonance")
    grid = np.linspace(x_start, last_x, 1025)
    previous_x = float(grid[0])
    previous = discriminant(previous_x)
    if (not np.isfinite(previous) or previous <= 0
            or propagating_count(previous_x) != 4):
        raise ValueError("full-B matching domain must begin with four propagating modes")
    crossings = []
    for x in grid[1:]:
        x = float(x)
        current = discriminant(x)
        if not np.isfinite(current):
            raise ValueError("non-finite full-B dispersion discriminant")
        if previous * current < 0:
            root = float(brentq(discriminant, previous_x, x, xtol=1.e-13, rtol=1.e-14))
            values = eigenvalues(root)
            i, j = min(((i, j) for i in range(4) for j in range(i)),
                       key=lambda pair: abs(values[pair[0]] - values[pair[1]]))
            crossings.append((root, float(((values[i] + values[j]) / 2).real * k0)))
            if len(crossings) == 2:
                middle = (crossings[0][0] + crossings[1][0]) / 2.
                above = (crossings[1][0] + x) / 2.
                if propagating_count(middle) != 2 or propagating_count(above) != 0:
                    raise ValueError("full-B roots do not bound a two-mode stop band")
                break
        previous_x, previous = x, current
    if len(crossings) != 2:
        raise ValueError("full-B case lacks two turning points before longitudinal resonance")
    return tuple(value[0] for value in crossings), tuple(value[1] for value in crossings)
