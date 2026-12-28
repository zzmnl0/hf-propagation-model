"""Fixed-receiver functional derived from the same forward AH map."""
from __future__ import annotations

import numpy as np

from .ecef_ground_receiver import _sqrt_determinant_positive_real
from .ecef_receiver_integral import _blocks
from .ray_bundle_transport import normal_poynting


def fixed_receiver(beam, arrays, contract):
    """Use the actual final RX-plane section and the frozen physical template."""
    end = arrays["start_ecef_km"] + beam["samples_relative_m"][0, -1, :3]/1000.
    basis, normal = contract["basis_ecef"], contract["basis_ecef"][:, 0]
    signed_plane_m = float((end-contract["center_ecef_km"])@normal*1000.)
    if abs(signed_plane_m) > .01:
        raise ValueError("full AH output is not on the fixed receiver plane")
    offset = 1000.*basis[:, 1:].T@(end-contract["center_ecef_km"])
    natural = beam["basis_suv_ecef"][-1]
    k = beam["samples_relative_m"][0, -1, 3:6]
    field, template = beam["fields_ecef"][0, -1], contract["template_ecef"]
    flux = float(normal_poynting(field, normal))
    if not np.isfinite(flux) or flux <= 0.:
        raise ValueError("forward RX mode has nonpositive flux through fixed plane")
    overlap = .25*np.dot(normal, np.cross(template[:3].conj(), field[3:])
                         + np.cross(field[:3], template[3:].conj()))
    coefficient = arrays["source_coefficient"] if "source_coefficient" in arrays else arrays["source_coefficient_O"]
    source_phase = coefficient/abs(coefficient)
    amplitude = (beam["amplitude_sqrtW_m"][-1]*source_phase
                 *np.exp(1j*beam["samples_relative_m"][0, -1, 7]))
    return {"center_amplitude": amplitude, "ground_flux": flux, "modal_overlap": overlap,
            "natural_to_ground": natural[:, 1:].T@basis[:, 1:],
            "receiver_offset_ground_m": offset, "intersection_ecef_km": end,
            "carrier_current_ground_rad_m": basis[:, 1:].T@k,
            "carrier_reference_ground_rad_m": contract["carrier_tangent_rad_m"],
            "plane_residual_m": signed_plane_m, "radius_m": float(contract["radius_m"])}


def forward_receiver_kernel(beam, arrays, index, rx):
    """Evaluate <g_RX, U field> for one upstream plane of the same forward U."""
    if index < 0 or index >= len(beam["planes_m"])-1:
        raise ValueError("receiver functional needs an upstream section")
    result = _blocks(beam, -1)@np.linalg.inv(_blocks(beam, index))
    a, b, d = result[:2, :2], result[:2, 2:], result[2:, 2:]
    determinant = np.linalg.det(b)
    if abs(determinant) < 1.e-12:
        raise ValueError("receiver integral requires an invertible B block")
    inverse_b = np.linalg.inv(b)
    b_inv_a, db_inv = inverse_b@a, d@inverse_b
    if max(np.linalg.norm(b_inv_a-b_inv_a.T), np.linalg.norm(db_inv-db_inv.T)) > 1.e-6:
        raise ValueError("forward canonical map is too nonsymplectic")
    b_inv_a = .5*(b_inv_a+b_inv_a.T)
    db_inv = .5*(db_inv+db_inv.T)
    z1 = beam["Z_rad_m2"][index]
    normalizer = 1./(2.*np.pi*np.sqrt(abs(determinant)))
    gaussian_matrix = -1j*(z1+b_inv_a)
    center_integral = 2.*np.pi/_sqrt_determinant_positive_real(gaussian_matrix)
    coefficient = arrays["source_coefficient"] if "source_coefficient" in arrays else arrays["source_coefficient_O"]
    source_phase = coefficient/abs(coefficient)
    initial = (beam["amplitude_sqrtW_m"][index]*source_phase
               *np.exp(1j*beam["samples_relative_m"][0, index, 7]))
    action = beam["samples_relative_m"][0, -1, 7]-beam["samples_relative_m"][0, index, 7]
    transport = np.exp(beam["connection_integral"][-1]-beam["connection_integral"][index])
    propagation = np.exp(1j*action)*transport*normalizer
    branch_ratio = rx["center_amplitude"]/(initial*propagation*center_integral)
    maslov_index = int(np.rint(np.angle(branch_ratio)/(np.pi/2.)))
    maslov_factor = np.exp(1j*maslov_index*np.pi/2.)
    branch_error = float(abs(branch_ratio/maslov_factor-1.))
    if branch_error > .05:
        raise ValueError(f"forward canonical Gaussian branch mismatch {branch_error:g}")
    propagation *= maslov_factor
    transform = rx["natural_to_ground"]
    receiver_matrix = 2.*np.eye(2)/rx["radius_m"]**2-1j*transform.T@db_inv@transform
    response_matrix = (-1j*b_inv_a
        +inverse_b@transform@np.linalg.inv(receiver_matrix)@transform.T@inverse_b.T)
    receiver_norm = np.sqrt(2./(np.pi*rx["radius_m"]**2))
    factor = (propagation*rx["modal_overlap"]*receiver_norm*2.*np.pi
              /_sqrt_determinant_positive_real(receiver_matrix))
    offset = rx["receiver_offset_ground_m"]
    current = rx["carrier_current_ground_rad_m"]
    reference = rx["carrier_reference_ground_rad_m"]
    shift = -transform@offset
    l0 = 1j*(transform.T@db_inv@shift+current-reference)
    l1 = -1j*transform.T@inverse_b.T
    linear = -1j*inverse_b@shift+l1.T@np.linalg.solve(receiver_matrix, l0)
    factor *= np.exp(-1j*current@offset+.5j*shift@db_inv@shift
                     +.5*l0@np.linalg.solve(receiver_matrix, l0))
    return {"factor": factor, "matrix": .5*(response_matrix+response_matrix.T),
            "linear": linear, "initial_amplitude": initial, "initial_Z": z1,
            "map": result, "maslov_index": maslov_index,
            "center_complex_residual": branch_error, "receiver": rx}
