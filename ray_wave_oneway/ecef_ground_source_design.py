"""Construct one fixed physical ground Gaussian from an upper-beam target.

This is a source-design step, performed before the receiver or irregularity is
selected. Nine independent canonical rays supply the physical AH map. The
chosen ground source is then evaluated by its full vector vacuum spectrum.
"""
from __future__ import annotations

import json
import numpy as np
from scipy.constants import c, epsilon_0
from scipy.optimize import brentq

from .ecef_ground_source_link import (OUT, SOURCE_RADIUS_M, _low_layer_bound, _state,
                                      controlled_model, load_ground_rays)
from .ecef_natural_gaussian import _MovingPlaneSamples
from .ecef_ground_scatter_screen import _operators, _ports
from .ecef_selected_mode import selected_forward_mode
from .ground_source import VectorVacuumSource
from .ground_source_config import GroundSourceCase
from .ground_source_oblique import evaluate_at_ecef
from .local_wave import MediumSnapshot, modal_ports
from models.vector_pe_3d import ETA0_OHM, cold_plasma_dielectric_tensor, dielectric_tensor_local


def _o_spectral_polarization(source, snapshot, basis, center_tangent, branch="O"):
    """Continuous O or X polarization of each finite-source plane wave."""
    if branch not in ("O", "X"):
        raise ValueError("branch must be O or X")
    ground_k = np.stack((source.ks, source.ku, source.kv), axis=-1)
    ecef_k = ground_k@source.basis_ecef.T
    tangent = ecef_k@basis[:, 1:]
    epsilon = dielectric_tensor_local(snapshot.epsilon(), basis)
    eps_reference = dielectric_tensor_local(cold_plasma_dielectric_tensor(
        snapshot.omega, 1.e10, snapshot.B_ecef_T, snapshot.collision_s,
        plasma_coefficient=snapshot.plasma_coefficient), basis)
    tensor = (eps_reference-np.eye(3))/1.e10
    operator = _operators(np.full(source.ks.shape, snapshot.Ne_m3), tangent[..., 0],
                          tangent[..., 1], tensor, snapshot.omega)
    center = modal_ports(snapshot, basis, *center_tangent)
    scale = np.array([1., 1., ETA0_OHM, ETA0_OHM])
    references = []
    for modes in (center.forward, center.backward):
        state = np.column_stack([scale*p.state for p in modes])
        references.append(state/np.linalg.norm(state, axis=0))
    forward, _ = _ports(operator, references)
    state = forward[..., :, 0 if branch == "O" else 1]
    eu, ev, hu, hv = state[..., 0], state[..., 1], state[..., 2]/ETA0_OHM, state[..., 3]/ETA0_OHM
    es = (-epsilon[0, 1]*eu-epsilon[0, 2]*ev
          +(tangent[..., 1]*hu-tangent[..., 0]*hv)/(snapshot.omega*epsilon_0))/epsilon[0, 0]
    local_electric = np.stack((es, eu, ev), axis=-1)
    ground_electric = local_electric@basis.T@source.basis_ecef
    kt = np.hypot(source.ku, source.kv)
    te = np.zeros(source.ks.shape+(3,))
    np.divide(-source.kv, kt, out=te[..., 1], where=kt > 0.)
    np.divide(source.ku, kt, out=te[..., 2], where=kt > 0.)
    te[..., 2] = np.where(kt > 0., te[..., 2], 1.)
    tm = np.cross(source.k_hat, te)
    return np.stack((np.sum(te*ground_electric, axis=-1),
                     np.sum(tm*ground_electric, axis=-1)), axis=-1)


def design_ground_source(*, target_height_km=230., target_radius_m=1000.):
    case, model = controlled_model()
    arrays, rays = load_ground_rays()
    start, basis = arrays["start_ecef_km"], arrays["input_basis"]
    sampler = _MovingPlaneSamples(rays, start, basis, arrays["output_normal"],
                                  30., 2.e-5, 2j*np.eye(2)/target_radius_m**2)
    def height(path_m):
        return np.linalg.norm(start+sampler.splines[0](path_m)[:3]/1000.)-case.earth_radius_km
    history = rays[0]["trajectory_ecef_km"]
    h = np.linalg.norm(history, axis=1)-case.earth_radius_km
    apex = int(np.argmax(h))
    lower, upper = rays[0]["path_km"][0]*1000., rays[0]["path_km"][apex]*1000.
    if not height(lower) < target_height_km < height(upper):
        raise ValueError("target Gaussian section is not on the upgoing branch")
    location = brentq(lambda s: height(s)-target_height_km, lower, upper)
    row = sampler.get(location)
    a, b, c_block, d = row[4:8]
    target = 2j*np.eye(2)/target_radius_m**2
    z_match = np.linalg.solve(d-target@b, target@a-c_block)
    tx = np.array([case.earth_radius_km, 0., 0.])
    ground_basis = np.column_stack(([1., 0., 0.], [0., 0., 1.], [0., -1., 0.]))
    distance = np.linalg.norm(start-tx)*1000.
    k0 = 2.*np.pi*case.frequency_mhz*1.e6/c
    z_ground_normal = np.linalg.solve(np.eye(2)-distance*z_match/k0, z_match)
    transform = basis[:, 1:].T@ground_basis[:, 1:]
    z_ground = transform.T@z_ground_normal@transform
    z_ground = .5*(z_ground+z_ground.T)
    source_case = GroundSourceCase(incident=case, gaussian_radius_m=SOURCE_RADIUS_M)
    target_gradient = np.r_[np.zeros(2), arrays["source_tangent_rad_m"]]
    snapshot = MediumSnapshot.from_ah_model(model, start, case.medium_time_s)
    template = VectorVacuumSource(source_case, polarization=arrays["source_polarization"],
                                  initial_complex_hessian_rad_m2=z_ground)
    spectral_polarization = _o_spectral_polarization(template, snapshot, basis,
                                                       arrays["source_tangent_rad_m"])

    def evaluate(params):
        linear = params[:2]+1j*params[2:]
        source = VectorVacuumSource(source_case, polarization=arrays["source_polarization"],
                                    initial_complex_hessian_rad_m2=z_ground,
                                    initial_linear_rad_m=linear,
                                    spectral_polarization=spectral_polarization)
        field = evaluate_at_ecef(source, start[None], basis[:, 1:])
        gradient = np.r_[field["log_amplitude_gradient_transverse_m"][0],
                         field["phase_gradient_transverse_rad_m"][0]]
        return source, field, gradient

    params = np.zeros(4)
    for _ in range(3):
        source, field, gradient = evaluate(params)
        if np.linalg.norm(gradient-target_gradient) < 1.e-10:
            break
        step = 1.e-6
        jacobian = np.column_stack([(evaluate(params+np.eye(4)[i]*step)[2]-gradient)/step
                                    for i in range(4)])
        params -= np.linalg.solve(jacobian, gradient-target_gradient)
    source, field, gradient = evaluate(params)
    if np.linalg.norm(gradient-target_gradient) > 2.e-9:
        raise ValueError("physical ground source did not match the fixed central AH ray")
    tangent = field["phase_gradient_transverse_rad_m"][0]
    actual_z = (field["phase_hessian_transverse_rad_m2"][0]
                -1j*field["log_amplitude_hessian_transverse_m2"][0])
    o, gap = selected_forward_mode(snapshot, basis, tangent, "O")
    x, _ = selected_forward_mode(snapshot, basis, tangent, "X")
    ports = modal_ports(snapshot, basis, *tangent)
    mode_matrix = np.column_stack([_state(np.r_[p.electric_ecef, p.magnetic_ecef], basis)
                                   for p in (o, x, *ports.backward)])
    physical = np.r_[field["electric_ecef_V_m"][0], field["magnetic_ecef_A_m"][0]]
    coefficients = np.linalg.solve(mode_matrix, _state(physical, basis))
    power_o = float(abs(coefficients[0])**2*np.pi/np.sqrt(np.linalg.det(actual_z.imag)))
    fractions = abs(coefficients[:2])**2/np.sum(abs(coefficients[:2])**2)
    bound = _low_layer_bound(model, start, basis[:, 0], tx, ground_basis[:, 0],
                             basis[:, 1:], SOURCE_RADIUS_M, case.medium_time_s)
    source_radii = np.sqrt(2./np.linalg.eigvalsh(z_ground.imag))
    details = {"scope": "fixed ground Gaussian designed before selection of RX or irregularity",
        "frequency_mhz": case.frequency_mhz, "source_power_W": 1.,
        "source_spectral_power_W": source.spectral_power_W,
        "target_upgoing_height_km": target_height_km, "target_radius_m": target_radius_m,
        "design_canonical_path_m": location,
        "match_height_km": float(np.linalg.norm(start)-case.earth_radius_km),
        "source_Z_ground_real_rad_m2": z_ground.real.tolist(),
        "source_Z_ground_imag_rad_m2": z_ground.imag.tolist(),
        "source_linear_real_rad_m": params[:2].tolist(),
        "source_linear_imag_rad_m": params[2:].tolist(),
        "source_ground_radii_m": source_radii.tolist(),
        "source_polarization_policy": "O mode of each vacuum spectral plane wave at the match section",
        "source_match_O_power_W": power_o, "forward_power_fractions_O_X": fractions.tolist(),
        "backward_amplitude_relative": float(np.linalg.norm(coefficients[2:])/
                                             np.linalg.norm(coefficients[:2])),
        "source_match_gradient_residual": (gradient-target_gradient).tolist(),
        "source_match_Z_relative_error": float(np.linalg.norm(actual_z-z_match)/np.linalg.norm(z_match)),
        "mode_gap_rad_m": float(gap),
        "phase_bound_O_X_rad_at_center_and_two_radii": bound.tolist(),
        "source_polarization_TE_TM": [[float(z.real), float(z.imag)] for z in source.polarization]}
    arrays.update(source_Z=actual_z, source_coefficient_O=coefficients[0],
                  source_O_power_W=power_o, source_field_ecef=physical,
                  source_tangent_rad_m=tangent, source_Z_ground=z_ground,
                  source_linear=params[:2]+1j*params[2:],
                  source_spectral_polarization=source.spectral_polarization)
    np.savez_compressed(OUT/"source_and_rays.npz", **arrays)
    (OUT/"source_summary.json").write_text(json.dumps(details, indent=2, allow_nan=False), encoding="utf-8")
    print(f"S4r-b designed physical source: O={power_o:.6g} W; match Z error={details['source_match_Z_relative_error']:.3g}", flush=True)
    return details
