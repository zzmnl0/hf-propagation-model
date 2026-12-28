"""Two-dimensional paraxial field-to-ground-receiver integral.

The downstream canonical map acts on the complete input complex envelope;
no scattered envelope is fitted to a Gaussian. The receiver Gaussian can be
integrated analytically, leaving one two-dimensional input-plane quadrature.
"""
from __future__ import annotations

import numpy as np
from scipy.constants import c

from .ecef_ground_receiver import (ground_response, _sqrt_determinant_positive_real)
from .ecef_ground_source_link import controlled_model


def _blocks(beam, i):
    return np.block([[beam["A"][i], beam["B"][i]],
                     [beam["C"][i], beam["D"][i]]])


def receiver_kernel(beam, arrays, index, *, receiver_radius_m=5000., rx=None, frequency_mhz=8.):
    """Return the RX linear functional on one natural-section envelope.

    The Maslov branch is fixed using the already transported Gaussian center,
    independently of the receiver. Its amplitude is checked, not fitted.
    """
    if index < 0 or index >= len(beam["planes_m"])-1:
        raise ValueError("integral input must precede the output plane")
    if rx is None:
        rx = ground_response(beam, arrays, receiver_radius_m=receiver_radius_m)
    case, _ = controlled_model(frequency_mhz)
    k0 = 2.*np.pi*case.frequency_mhz*1.e6/c
    between = _blocks(beam, -1)@np.linalg.inv(_blocks(beam, index))
    vacuum = np.block([[np.eye(2), rx["vacuum_distance_m"]*np.eye(2)/k0],
                       [np.zeros((2, 2)), np.eye(2)]])
    result = vacuum@between
    a, b, d = result[:2, :2], result[:2, 2:], result[2:, 2:]
    determinant = np.linalg.det(b)
    if abs(determinant) < 1.e-12:
        raise ValueError("receiver integral requires an invertible B block")
    inverse_b = np.linalg.inv(b)
    b_inv_a = inverse_b@a
    db_inv = d@inverse_b
    if max(np.linalg.norm(b_inv_a-b_inv_a.T), np.linalg.norm(db_inv-db_inv.T)) > 1.e-6:
        raise ValueError("canonical map is too nonsymplectic for a Fresnel kernel")
    b_inv_a = .5*(b_inv_a+b_inv_a.T)
    db_inv = .5*(db_inv+db_inv.T)
    z1 = beam["Z_rad_m2"][index]
    normalizer = 1./(2.*np.pi*np.sqrt(abs(determinant)))
    gaussian_matrix = -1j*(z1+b_inv_a)
    center_integral = 2.*np.pi/_sqrt_determinant_positive_real(gaussian_matrix)
    source_phase = arrays["source_coefficient_O"]/abs(arrays["source_coefficient_O"])
    initial_amplitude = (beam["amplitude_sqrtW_m"][index]*source_phase
                         *np.exp(1j*beam["samples_relative_m"][0, index, 7]))
    center_action = (beam["samples_relative_m"][0, -1, 7]
                     -beam["samples_relative_m"][0, index, 7]
                     +k0*rx["vacuum_distance_m"])
    polarization_transport = np.exp(beam["connection_integral"][-1]
                                    -beam["connection_integral"][index])
    propagation = np.exp(1j*center_action)*polarization_transport*normalizer
    center_prediction = initial_amplitude*propagation*center_integral
    branch_ratio = rx["center_amplitude"]/center_prediction
    amplitude_error = float(abs(abs(branch_ratio)-1.))
    branch_phase = float(np.angle(branch_ratio))
    maslov_index = int(np.rint(branch_phase/(np.pi/2.)))
    maslov_factor = np.exp(1j*maslov_index*np.pi/2.)
    phase_error = float(np.angle(branch_ratio/maslov_factor))
    complex_error = float(abs(branch_ratio/maslov_factor-1.))
    if complex_error > .05:
        raise ValueError(f"canonical integral center complex mismatch {complex_error:g}")
    propagation *= maslov_factor
    transform = rx["natural_to_ground"]
    receiver_matrix = 2.*np.eye(2)/receiver_radius_m**2-1j*transform.T@db_inv@transform
    response_matrix = (-1j*b_inv_a
        +inverse_b@transform@np.linalg.inv(receiver_matrix)@transform.T@inverse_b.T)
    receiver_norm = np.sqrt(2./(np.pi*receiver_radius_m**2))
    modal_overlap = rx.get("modal_overlap", np.sqrt(rx["ground_flux"]))
    factor = (propagation*modal_overlap*receiver_norm*2.*np.pi
              /_sqrt_determinant_positive_real(receiver_matrix))
    # The ray's ground-plane intersection can be displaced from a frozen
    # physical receiver. Complete the same Gaussian integral with that offset.
    offset = np.asarray(rx.get("receiver_offset_ground_m", np.zeros(2)), float)
    if offset.shape != (2,) or not np.all(np.isfinite(offset)):
        raise ValueError("receiver ground offset must be a finite 2-vector")
    current_carrier = np.asarray(rx.get("carrier_current_ground_rad_m", np.zeros(2)), float)
    reference_carrier = np.asarray(rx.get("carrier_reference_ground_rad_m", np.zeros(2)), float)
    if (current_carrier.shape != (2,) or reference_carrier.shape != (2,)
            or not np.all(np.isfinite(current_carrier)) or not np.all(np.isfinite(reference_carrier))):
        raise ValueError("receiver carrier wavevectors must be finite 2-vectors")
    shift = -transform@offset
    l0 = 1j*(transform.T@db_inv@shift+current_carrier-reference_carrier)
    l1 = -1j*transform.T@inverse_b.T
    linear = -1j*inverse_b@shift+l1.T@np.linalg.solve(receiver_matrix, l0)
    factor *= np.exp(-1j*current_carrier@offset+.5j*shift@db_inv@shift
                     +.5*l0@np.linalg.solve(receiver_matrix, l0))
    return {"factor": factor, "matrix": .5*(response_matrix+response_matrix.T), "linear": linear,
            "initial_amplitude": initial_amplitude, "initial_Z": z1,
            "map": result, "center_amplitude_error": amplitude_error,
            "center_branch_phase_rad": branch_phase, "maslov_index": maslov_index,
            "center_phase_residual_rad": phase_error,
            "center_complex_residual": complex_error, "receiver": rx}


def weights(kernel, coordinates_m):
    q = np.asarray(coordinates_m, float)
    if q.shape[-1] != 2:
        raise ValueError("input coordinates must end in two transverse axes")
    return kernel["factor"]*np.exp(-.5*np.einsum("...i,ij,...j->...", q, kernel["matrix"], q)
                                   +q@kernel.get("linear", np.zeros(2)))


def gaussian_input(kernel, coordinates_m):
    q = np.asarray(coordinates_m, float)
    return kernel["initial_amplitude"]*np.exp(.5j*np.einsum("...i,ij,...j->...", q, kernel["initial_Z"], q))


def analytic_gaussian_response(kernel, gaussian_matrix, linear, constant=0j):
    """Exact response of exp(-q^T G q/2 + linear^T q + constant)."""
    matrix = kernel["matrix"]+np.asarray(gaussian_matrix, complex)
    linear = np.asarray(linear, complex)+kernel.get("linear", np.zeros(2))
    return (kernel["factor"]*2.*np.pi/_sqrt_determinant_positive_real(matrix)
            *np.exp(constant+.5*linear@np.linalg.solve(matrix, linear)))


def grid_integral(kernel, field, coordinates_m, spacing_m):
    q = np.asarray(coordinates_m, float)
    value = np.asarray(field, complex)
    if value.shape != q.shape[:-1] or spacing_m <= 0.:
        raise ValueError("invalid input field or grid spacing")
    return np.sum(weights(kernel, q)*value)*spacing_m**2
