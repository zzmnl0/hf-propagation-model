"""Propagate the sampled physical O envelope through an AH canonical map."""
from __future__ import annotations

import numpy as np

from .ecef_ground_receiver import _sqrt_determinant_positive_real
from .ecef_receiver_integral import _blocks


def propagate_to_section(beam, arrays, index, input_q, input_field, output_q, *, chunk=128):
    """Two-dimensional Huygens integral, including a discrete Maslov branch."""
    if index <= 0 or index >= len(beam["planes_m"]):
        raise ValueError("target natural section is out of range")
    q1, q2 = np.asarray(input_q, float), np.asarray(output_q, float)
    field = np.asarray(input_field, complex)
    if (q1.ndim != 3 or q1.shape[-1] != 2 or field.shape != q1.shape[:2]
            or q2.ndim != 3 or q2.shape[-1] != 2):
        raise ValueError("invalid physical source or output grid")
    dx, dy = q1[1, 0, 0]-q1[0, 0, 0], q1[0, 1, 1]-q1[0, 0, 1]
    if dx <= 0. or dy <= 0.:
        raise ValueError("source integral grid must be increasing")
    canonical = _blocks(beam, index)@np.linalg.inv(_blocks(beam, 0))
    a, b, d = canonical[:2, :2], canonical[:2, 2:], canonical[2:, 2:]
    determinant = np.linalg.det(b)
    if abs(determinant) < 1.e-12:
        raise ValueError("target section requires an invertible canonical B block")
    invb = np.linalg.inv(b)
    ba = .5*(invb@a+(invb@a).T)
    db = .5*(d@invb+(d@invb).T)
    normalizer = 1./(2.*np.pi*np.sqrt(abs(determinant)))
    coefficient = arrays["source_coefficient"] if "source_coefficient" in arrays else arrays["source_coefficient_O"]
    source_phase = coefficient/abs(coefficient)
    initial = (beam["amplitude_sqrtW_m"][0]*source_phase
               *np.exp(1j*beam["samples_relative_m"][0, 0, 7]))
    target = (beam["amplitude_sqrtW_m"][index]*source_phase
              *np.exp(1j*beam["samples_relative_m"][0, index, 7]))
    phase_action = (beam["samples_relative_m"][0, index, 7]
                    -beam["samples_relative_m"][0, 0, 7])
    connection = beam["connection_integral"][index]-beam["connection_integral"][0]
    prefactor = normalizer*np.exp(1j*phase_action+connection)
    gaussian_matrix = -1j*(beam["Z_rad_m2"][0]+ba)
    center = initial*prefactor*2.*np.pi/_sqrt_determinant_positive_real(gaussian_matrix)
    ratio = target/center
    maslov_index = int(np.rint(np.angle(ratio)/(np.pi/2.)))
    maslov = np.exp(1j*maslov_index*np.pi/2.)
    residual = float(abs(ratio/maslov-1.))
    if residual > .05:
        raise ValueError(f"source-to-window canonical center mismatch {residual:g}")
    prefactor *= maslov
    q1flat, q2flat = q1.reshape(-1, 2), q2.reshape(-1, 2)
    weighted = (field.reshape(-1)*np.exp(.5j*np.einsum("ni,ij,nj->n", q1flat, ba, q1flat))
                *dx*dy)
    output = np.empty(len(q2flat), complex)
    for first in range(0, len(q2flat), chunk):
        end = min(first+chunk, len(q2flat))
        phase = np.exp(-1j*(q1flat@invb@q2flat[first:end].T))
        quadratic = np.exp(.5j*np.einsum("ni,ij,nj->n", q2flat[first:end], db,
                                         q2flat[first:end]))
        output[first:end] = prefactor*quadratic*(weighted@phase)
    return {"field": output.reshape(q2.shape[:2]), "maslov_index": maslov_index,
            "center_complex_residual": residual, "canonical_B": b}
