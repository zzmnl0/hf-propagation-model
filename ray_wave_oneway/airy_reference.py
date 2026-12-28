"""Scalar TE reflection from an unbounded linear plasma-density ramp."""

from __future__ import annotations

import numpy as np
from scipy.special import airy


def airy_reflection_coefficient(k0_rad_km, n2_intercept, slope_n2_per_km,
                                k_tangent_rad_km):
    """Return the physical-E TE reflection coefficient at ramp coordinate 0.

    The isotropic lossless ramp is n^2(s) = n2_intercept - slope_n2_per_km*s,
    with s in km.  The incident field travels toward increasing s and the
    evanescent solution is bounded as s tends to infinity.  Wavevectors use
    rad/km and the temporal convention is exp(-i*omega*t).
    """
    values = (k0_rad_km, n2_intercept, slope_n2_per_km, k_tangent_rad_km)
    if any(np.ndim(value) != 0 or not np.isrealobj(value) for value in values):
        raise ValueError("Airy reflection parameters must be real scalars")
    try:
        k0, intercept, slope, tangent = (float(value) for value in values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Airy reflection parameters must be real scalars") from exc
    if not np.all(np.isfinite((k0, intercept, slope, tangent))):
        raise ValueError("Airy reflection parameters must be finite")
    if k0 <= 0 or intercept <= 0 or slope <= 0:
        raise ValueError("vacuum wavevector, n2 intercept, and slope must be positive")

    tangent_index = tangent / k0
    if not np.isfinite(tangent_index) or abs(tangent_index) >= np.sqrt(intercept):
        raise ValueError("the reference plane must have a propagating normal wavevector")
    normal_index2 = intercept - tangent_index**2
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        normal_k = k0 * np.sqrt(normal_index2)
        alpha = np.cbrt(k0) * np.cbrt(k0) * np.cbrt(slope)
        turning_height = normal_index2 / slope
        argument = -alpha * turning_height
    if (not np.all(np.isfinite((normal_k, alpha, turning_height, argument)))
            or normal_k <= 0 or alpha <= 0):
        raise ValueError("Airy reflection scales are outside the finite numerical range")
    ai, ai_prime, _, _ = airy(argument)
    if not np.all(np.isfinite((ai, ai_prime))):
        raise ValueError("Airy functions could not be evaluated at the reference plane")

    scale = max(normal_k, alpha)
    field_term = (normal_k / scale) * ai
    gradient_term = (alpha / scale) * ai_prime
    scale = max(abs(field_term), abs(gradient_term))
    if scale == 0 or not np.isfinite(scale):
        raise ValueError("Airy reflection ratio is outside the finite numerical range")
    field_term /= scale
    gradient_term /= scale
    return complex((1j * field_term - gradient_term) /
                   (1j * field_term + gradient_term))
