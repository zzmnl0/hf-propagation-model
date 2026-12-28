"""Bloch-Galerkin projection of the collocated full Maxwell operator.

The material is sampled on an independent M x M midpoint grid; the retained
electromagnetic spectrum is N x N.  Longitudinal fields are eliminated before
projection, exactly as in ``periodic._operator``.  Fourier multiplication
matrices implement Q^H diag(f) Q without forming a 4 M^2 dense matrix.
"""
from __future__ import annotations

import numpy as np
from scipy.constants import epsilon_0, mu_0
from scipy.linalg import expm

from models.vector_pe_3d import ETA0_OHM, cold_plasma_dielectric_tensor, dielectric_tensor_local


def midpoint_grid(periods, size):
    """Physical coordinates, centered on the ray axis, in metres."""
    return tuple(((np.arange(size) + .5) / size - .5) * float(length)
                 for length in periods)


def multiplication_matrix(values, indices):
    """Q^H diag(values) Q for the midpoint-sampled full Bloch basis.

    The common Bloch carrier cancels in multiplication matrix elements, but
    remains present in both the derivative eigenvalues and physical ports.
    """
    values = np.asarray(values, dtype=complex)
    size = values.shape[0]
    if values.shape != (size, size):
        raise ValueError("material grid must be square")
    modes = np.asarray(indices, dtype=int)
    d = modes[None, :, :] - modes[:, None, :]
    transform = np.fft.ifft2(values)
    offset = .5 / size - .5
    return transform[d[..., 0] % size, d[..., 1] % size] * np.exp(
        2j * np.pi * offset * (d[..., 0] + d[..., 1]))


def projected_operator(window, layer, ne_grid_m3):
    """Return the scaled Q^H A Q Berreman operator in retained-mode order."""
    ne = np.asarray(ne_grid_m3, float)
    size = ne.shape[0]
    bins = np.asarray(window["indices"], int)
    if (ne.shape != (size, size) or size % 2 != 1 or size < 3
            or not np.all(np.isfinite(ne)) or np.any(ne < 0)
            or bins.ndim != 2 or bins.shape[1] != 2
            or len(np.unique(bins % size, axis=0)) != len(bins)
            or len(np.unique(bins[:, 0])) > size
            or len(np.unique(bins[:, 1])) > size):
        raise ValueError("invalid material grid or retained Bloch spectrum")
    eps = np.empty(ne.shape + (3, 3), complex)
    for index in np.ndindex(ne.shape):
        eps[index] = dielectric_tensor_local(cold_plasma_dielectric_tensor(
            layer.omega, ne[index], layer.B_ecef_T, layer.collision_s,
            plasma_coefficient=layer.plasma_coefficient), window["basis"])
    ss = eps[..., 0, 0]
    if np.any(np.abs(ss) < 1e-8):
        raise ValueError("longitudinal dielectric component singular")
    mul = lambda f: multiplication_matrix(f, bins)
    inv = mul(1 / ss)
    su = mul(-eps[..., 0, 1] / ss)
    sv = mul(-eps[..., 0, 2] / ss)
    vu = mul(eps[..., 2, 1] - eps[..., 2, 0] * eps[..., 0, 1] / ss)
    vv = mul(eps[..., 2, 2] - eps[..., 2, 0] * eps[..., 0, 2] / ss)
    uu = mul(eps[..., 1, 1] - eps[..., 1, 0] * eps[..., 0, 1] / ss)
    uv = mul(eps[..., 1, 2] - eps[..., 1, 0] * eps[..., 0, 2] / ss)
    vs = mul(eps[..., 2, 0] / ss)
    us = mul(eps[..., 1, 0] / ss)
    k = np.asarray(window["tangent_k_rad_m"])
    ku, kv = k[:, 0], k[:, 1]
    left = lambda q, a: q[:, None] * a
    right = lambda a, q: a * q[None, :]
    ident = np.eye(len(bins), dtype=complex)
    omega = layer.omega
    blocks = [
        [left(ku, su), left(ku, sv), left(ku, right(inv, kv)) / (omega*epsilon_0),
         -left(ku, right(inv, ku)) / (omega*epsilon_0) + omega*mu_0*ident],
        [left(kv, su), left(kv, sv), left(kv, right(inv, kv)) / (omega*epsilon_0) - omega*mu_0*ident,
         -left(kv, right(inv, ku)) / (omega*epsilon_0)],
        [-np.diag(ku*kv)/(omega*mu_0)-omega*epsilon_0*vu,
         np.diag(ku*ku)/(omega*mu_0)-omega*epsilon_0*vv,
         -right(vs, kv), right(vs, ku)],
        [-np.diag(kv*kv)/(omega*mu_0)+omega*epsilon_0*uu,
         np.diag(kv*ku)/(omega*mu_0)+omega*epsilon_0*uv,
         right(us, kv), -right(us, ku)],
    ]
    scale = np.array([1., 1., ETA0_OHM, ETA0_OHM])
    return np.block([[blocks[i][j] * scale[i] / scale[j] for j in range(4)]
                     for i in range(4)])


def modal_port_matrix(window, side, direction):
    count = len(window["slabs"])
    matrix = np.zeros((4*count, 2*count), dtype=complex)
    scale = np.array([1., 1., ETA0_OHM, ETA0_OHM])
    for i, slab in enumerate(window["slabs"]):
        ports = getattr(slab.left_ports if side == "left" else slab.right_ports, direction)
        for j, port in enumerate(ports):
            matrix[np.arange(4)*count+i, 2*i+j] = scale * port.state
    return matrix


def solve_galerkin_slab(window, layer, ne_grid_m3):
    """Complete two-sided power-port scattering matrix at the retained modes."""
    operator = projected_operator(window, layer, ne_grid_m3)
    transfer = expm(1j * operator * window["slabs"][0].thickness_m)
    lf = modal_port_matrix(window, "left", "forward")
    lb = modal_port_matrix(window, "left", "backward")
    rf = modal_port_matrix(window, "right", "forward")
    rb = modal_port_matrix(window, "right", "backward")
    match = np.column_stack((transfer @ lb, -rf))
    rhs = np.column_stack((-transfer @ lf, rb))
    result = np.linalg.solve(match, rhs)
    if not np.all(np.isfinite(result)):
        raise ValueError("non-finite Galerkin scattering matrix")
    return result
