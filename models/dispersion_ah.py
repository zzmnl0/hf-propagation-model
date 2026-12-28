"""Appleton-Hartree dispersion roots and Hamiltonian derivatives.

The real dispersion surface determines the ray.  Collisional imaginary parts
belong to the separate attenuation integral; this module does not create
complex-coordinate rays.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import K_FP

C_KM_S = 299792.458
_COLLINEAR_SIN2 = (8 * np.finfo(float).eps)**2


@dataclass(frozen=True)
class AHRoot:
    n2: complex
    branch_id: str
    status: str
    branch_gap: float
    branch_continuity: float


def _unit_analytic(v) -> np.ndarray:
    a = np.asarray(v)
    norm = np.sqrt(np.dot(a, a))
    if abs(norm) < 1e-30:
        raise ValueError("k vector must be non-zero")
    return a / norm


def appleton_hartree_roots(
    omega, Ne_m3: float, k_vec, b_hat, gyro_MHz: float, collision_s: float = 0.0,
    *, plasma_coefficient: float | None = None,
) -> dict[str, complex]:
    """Return the two cold-plasma magnetoionic phase-index-squared roots."""
    f_hz = omega / (2.0 * np.pi)
    coefficient = K_FP**2 if plasma_coefficient is None else float(plasma_coefficient)
    if not np.isfinite(coefficient) or coefficient <= 0.0:
        raise ValueError("plasma_coefficient must be finite and positive")
    X = coefficient * max(float(Ne_m3), 0.0) / (f_hz * f_hz)
    Y = float(gyro_MHz) * 1e6 / f_hz
    Z = float(collision_s) / omega
    U = 1.0 - 1j * Z
    kh = _unit_analytic(k_vec)
    bh = np.asarray(b_hat, dtype=float)
    cos_a = np.dot(kh, bh)
    yt2 = Y * Y * (1.0 - cos_a * cos_a)
    yl2 = Y * Y * cos_a * cos_a
    ux = U - X
    if abs(ux) < 1e-14:
        return {"O": complex(np.nan), "X": complex(np.nan)}
    half = yt2 / (2.0 * ux)
    disc = np.sqrt(yt2 * yt2 / (4.0 * ux * ux) + yl2 + 0j)
    return {
        "O": 1.0 - X / (U - half + disc),
        "X": 1.0 - X / (U - half - disc),
    }


def _cold_terms(omega, Ne_m3, k_vec, b_hat, gyro_MHz, plasma_coefficient):
    f_hz = omega / (2.0 * np.pi)
    x = plasma_coefficient * Ne_m3 / (f_hz * f_hz)
    y = gyro_MHz * 1e6 / f_hz
    kh = _unit_analytic(k_vec)
    mu = np.dot(kh, b_hat)
    transverse = kh - mu * b_hat
    sin2 = np.dot(transverse, transverse)
    p = 1.0 - x
    if abs(sin2) <= _COLLINEAR_SIN2:
        if p.real <= 0:
            raise ValueError("axial AH O/X continuation at or beyond plasma resonance is unresolved")
        sin2 = 0.0
    t = y*y * sin2
    l = (y * mu)**2
    delta = np.sqrt(t*t + 4*p*p*l + 0j)
    if delta == 0:
        raise ValueError("degenerate collisionless AH sheets at parallel plasma resonance")
    return x, p, t, l, delta, kh, mu, y


def collisionless_ah_roots(omega, Ne_m3, k_vec, b_hat, gyro_MHz,
                           plasma_coefficient):
    """Booker sheets anchored to O/X in the underdense, nonparallel region."""
    if gyro_MHz == 0 or Ne_m3 == 0:
        f_hz = omega / (2.0 * np.pi)
        n2 = 1.0 - plasma_coefficient * Ne_m3 / (f_hz * f_hz)
        return {"O": complex(n2), "X": complex(n2)}
    _, p, t, l, delta, *_ = _cold_terms(
        omega, Ne_m3, k_vec, b_hat, gyro_MHz, plasma_coefficient)
    a = t + delta
    # Rationalize the underdense O sheet before continuing it through P=0.
    q = 2*p*l / a
    return {
        "O": (p + q) / (1 + q) if q != -1 else complex(np.nan),
        "X": (2*p*p - a) / (2*p - a) if 2*p != a else complex(np.nan),
    }


def collisionless_dispersion_partials(k_vec, omega, Ne_m3, b_hat, gyro_MHz,
                                      plasma_coefficient, mode):
    """D_k and D_omega on the same analytic sheet as collisionless_ah_roots."""
    k = np.asarray(k_vec, dtype=float)
    k0 = omega / C_KM_S
    if gyro_MHz == 0 or Ne_m3 == 0:
        return 2*k, -2*k0*k0 / omega
    x, p, t, l, delta, kh, mu, y = _cold_terms(
        omega, Ne_m3, k, b_hat, gyro_MHz, plasma_coefficient)
    a = t + delta

    def a_slope(dp, dt, dl):
        return dt + (t*dt + 4*p*l*dp + 2*p*p*dl) / delta

    # First component is omega times the frequency derivative at fixed Ne/B.
    a_w = a_slope(2*x, -2*t, -2*l)
    a_mu2 = a_slope(0, -y*y, y*y)
    if mode == "O":
        q = 2*p*l / a
        denom = 1 + q
        if denom == 0:
            raise ValueError("collisionless AH O-mode resonance")
        n2 = (p + q) / denom
        q_w = (4*l*(x - p) - q*a_w) / a
        q_mu2 = (2*p*y*y - q*a_mu2) / a
        n2_w = 2*x / denom + x*q_w / denom**2
        n2_mu2 = x*q_mu2 / denom**2
    else:
        denom = 2*p - a
        if denom == 0:
            raise ValueError("collisionless AH X-mode resonance")
        n2 = (2*p*p - a) / denom
        n2_w = (8*p*x - a_w - n2*(4*x - a_w)) / denom
        n2_mu2 = (n2 - 1)*a_mu2 / denom
    if not np.isfinite(n2) or abs(n2) > 1.0e6:
        raise ValueError("collisionless AH root outside the allowed resonance range")
    mu2_k = (2*mu / np.linalg.norm(k)) * (b_hat - mu*kh)
    dk = 2*k - k0*k0*n2_mu2.real*mu2_k
    dw = -(k0*k0 / omega) * (2*n2 + n2_w).real
    return dk, float(dw)


def booker_cutoff_dispersion(omega, k_vec, density, b_hat, gyro_MHz, coefficient):
    """Dimensioned Booker Hamiltonian and partials in the isolated O cutoff band."""
    f_hz = omega / (2*np.pi)
    k0 = omega / C_KM_S
    x = coefficient*density / f_hz**2
    y2 = (gyro_MHz*1e6/f_hz)**2
    p = 1-x
    q = np.asarray(k_vec) / k0
    q2 = q @ q
    q_parallel = q @ b_hat
    parallel2 = q_parallel*q_parallel
    w = q2-p
    xy2 = x*y2
    if not np.isfinite(xy2) or xy2 <= 0:
        raise ValueError("Booker cutoff chart requires finite nonzero plasma and gyrofrequency")
    scale = (p-y2)/xy2
    # Booker, with the q direction denominator removed before differentiation.
    j = scale*w*w + (1+parallel2)*w - x*parallel2
    j_q2 = 2*scale*w + 1+parallel2
    j_parallel2 = w-x
    j_q = 2*(j_q2*q + j_parallel2*q_parallel*b_hat)
    scale_omega = 2*(x+y2)/xy2 + 4*scale
    j_omega = (scale_omega*w*w - 2*j_q2*(q2+x)
               - 2*j_parallel2*parallel2 + 2*x*parallel2)
    return float(k0*k0*j), k0*j_q, float(k0*k0*(2*j+j_omega)/omega)


def select_root(roots: dict[str, complex], branch: str, previous_n2=None,
                near_cutoff_n2: float = 2e-2, resonance_limit: float = 1e6) -> AHRoot:
    """Select a continuous root and classify its physical propagation state."""
    requested = str(branch).upper()
    if requested not in roots:
        raise ValueError("branch must be 'O' or 'X'")
    finite = {key: value for key, value in roots.items()
              if np.isfinite(value.real) and np.isfinite(value.imag)}
    if not finite:
        return AHRoot(complex(np.nan), requested, "invalid_dispersion", np.nan, np.inf)
    selected_id = requested
    if previous_n2 is not None:
        selected_id = min(
            finite,
            key=lambda key: (abs(finite[key] - previous_n2), key != requested),
        )
    n2 = finite.get(selected_id, complex(np.nan))
    other = "X" if selected_id == "O" else "O"
    gap = abs(n2 - roots.get(other, complex(np.nan)))
    continuity = 0.0 if previous_n2 is None else abs(n2 - previous_n2)
    if not np.isfinite(n2.real) or not np.isfinite(n2.imag):
        status = "invalid_dispersion"
    elif selected_id != requested:
        status = "branch_lost"
    elif abs(n2) > resonance_limit:
        status = "resonance_excluded"
    elif n2.real <= 0.0:
        status = "evanescent"
    elif n2.real <= near_cutoff_n2:
        status = "near_cutoff"
    else:
        status = "ok"
    return AHRoot(n2, selected_id, status, float(gap), float(continuity))


def dispersion_D(k_vec, omega, n2: complex) -> complex:
    """Haselgrove dispersion function D=|k|^2-(omega/c)^2 n^2."""
    k = np.asarray(k_vec)
    return np.dot(k, k) - (omega / C_KM_S) ** 2 * n2


def dispersion_partials(root_fn, k_vec, omega: float) -> tuple[np.ndarray, float]:
    """Compute D_k and D_omega by complex-step differentiation of one root."""
    k = np.asarray(k_vec, dtype=float)
    hk = max(1e-7, 1e-7 * float(np.linalg.norm(k)))
    hw = max(1e-2, 1e-8 * abs(float(omega)))
    # Symmetric complex steps avoid contamination by a physical imaginary part.
    dk = np.empty(3, dtype=float)
    for i in range(3):
        kp = k.astype(complex)
        km = k.astype(complex)
        kp[i] += 1j * hk
        km[i] -= 1j * hk
        dk[i] = ((root_fn(kp, omega) - root_fn(km, omega)) / (2j * hk)).real
    dw = ((root_fn(k, omega + 1j * hw) - root_fn(k, omega - 1j * hw)) / (2j * hw)).real
    return dk, float(dw)


def group_velocity(root_fn, k_vec, omega: float) -> np.ndarray:
    dk, dw = dispersion_partials(root_fn, k_vec, omega)
    if not np.isfinite(dw) or abs(dw) < 1e-20:
        return np.full(3, np.nan)
    return -dk / dw
