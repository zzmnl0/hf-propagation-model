"""Project a finite physical ground spectrum onto a continuous AH input port."""
from __future__ import annotations

import json
import numpy as np

from models.vector_pe_3d import ETA0_OHM, cold_plasma_dielectric_tensor, dielectric_tensor_local
from .ecef_ground_scatter_screen import _operators, _ports
from .ecef_ground_source_link import OUT, controlled_model, load_ground_rays
from .ecef_selected_mode import selected_forward_mode
from .ground_source import VectorVacuumSource
from .ground_source_config import GroundSourceCase
from .ground_source_oblique import evaluate_at_ecef
from .local_wave import MediumSnapshot, modal_ports


def sample_actual_source(*, n=31, half_width_m=4000.):
    """Sample actual O/X E/H with a fixed continuous center-mode gauge."""
    if n < 5 or n % 2 != 1 or half_width_m <= 0.:
        raise ValueError("source sampling requires an odd 2D grid")
    case, model = controlled_model()
    arrays, _ = load_ground_rays()
    center, basis = arrays["start_ecef_km"], arrays["input_basis"]
    source = VectorVacuumSource(GroundSourceCase(incident=case),
        polarization=arrays["source_polarization"],
        initial_complex_hessian_rad_m2=arrays["source_Z_ground"],
        initial_linear_rad_m=arrays["source_linear"],
        spectral_polarization=arrays.get("source_spectral_polarization"))
    axis = np.linspace(-half_width_m, half_width_m, n)
    du = axis[1]-axis[0]
    u, v = np.meshgrid(axis, axis, indexing="ij")
    q = np.stack((u, v), axis=-1)
    positions = center+q@basis[:, 1:].T/1000.
    print(f"S4r-b physical input E/H grid {n}x{n}", flush=True)
    field = evaluate_at_ecef(source, positions.reshape(-1, 3), basis[:, 1:], chunk_size=16)
    electric = field["electric_ecef_V_m"].reshape(n, n, 3)
    magnetic = field["magnetic_ecef_A_m"].reshape(n, n, 3)
    tangent = field["phase_gradient_transverse_rad_m"].reshape(n, n, 2)
    strength = abs(field["ev_V_m"].reshape(n, n))
    significant = strength > strength.max()*1.e-8
    if not np.all(field["phase_valid"].reshape(n, n)[significant]):
        raise ValueError("actual source phase is undefined in its populated aperture")
    # Avoid assigning an unstable polarization/phase to numerical tails.
    electric[~significant] = 0.
    magnetic[~significant] = 0.
    tangent[~significant] = arrays["source_tangent_rad_m"]
    snapshot = MediumSnapshot.from_ah_model(model, center, case.medium_time_s)
    eps_ref = dielectric_tensor_local(cold_plasma_dielectric_tensor(
        snapshot.omega, 1.e10, snapshot.B_ecef_T, snapshot.collision_s,
        plasma_coefficient=snapshot.plasma_coefficient), basis)
    tensor = (eps_ref-np.eye(3))/1.e10
    ne = np.array([model.provider.get_Ne_ecef(point, case.earth_radius_km, t=case.medium_time_s)
                   for point in positions.reshape(-1, 3)]).reshape(n, n)
    matrix = _operators(ne, tangent[..., 0], tangent[..., 1], tensor, snapshot.omega)
    center_kt = arrays["source_tangent_rad_m"]
    selected = [selected_forward_mode(snapshot, basis, center_kt, label)[0] for label in ("O", "X")]
    ordinary = modal_ports(snapshot, basis, *center_kt)
    scale = np.array([1., 1., ETA0_OHM, ETA0_OHM])
    reference = []
    for ports in (selected, ordinary.backward):
        state = np.column_stack([scale*port.state for port in ports])
        reference.append(state/np.linalg.norm(state, axis=0))
    forward, backward = _ports(matrix, reference)
    el, hl = electric@basis, magnetic@basis
    physical = np.concatenate((el[..., 1:], ETA0_OHM*hl[..., 1:]), axis=-1)
    ports = np.concatenate((forward, backward), axis=-1)
    coefficients = np.linalg.solve(ports, physical[..., None])[..., 0]
    # Remove one shared center carrier; all subsequent canonical maps act on
    # envelopes in the fixed natural transverse coordinates.
    carrier = np.exp(-1j*(q@center_kt))
    actual_o = coefficients[..., 0]*carrier
    actual_x = coefficients[..., 1]*carrier
    # This is the E/H difference to the locally reconstructed O field, not
    # a claim that it is a separately propagating physical X wave.  A fixed
    # center-port metric makes its squared norm positive and comparable to
    # the power-normalized port amplitudes used by the thin-window model.
    eh_difference = physical-forward[..., :, 0]*coefficients[..., 0, None]
    center_ports = ports[n//2, n//2]
    residual_ports = np.linalg.solve(center_ports, eh_difference[..., None])[..., 0]
    residual_ports *= carrier[..., None]
    residual_norm_W = float(np.sum(abs(residual_ports)**2)*du**2)
    gaussian = arrays["source_coefficient_O"]*np.exp(.5j*np.einsum(
        "...i,ij,...j->...", q, arrays["source_Z"], q))
    center_error = abs(actual_o[n//2, n//2]-arrays["source_coefficient_O"])/abs(arrays["source_coefficient_O"])
    o_mode = forward[..., :, 0]
    normalized = o_mode/np.linalg.norm(o_mode, axis=-1, keepdims=True)
    overlap = abs(np.einsum("i,...i->...", reference[0][:, 0].conj(), normalized))
    o_power = float(np.sum(abs(actual_o)**2)*du**2)
    x_power = float(np.sum(abs(actual_x)**2)*du**2)
    back_power = float(np.sum(abs(coefficients[..., 2:])**2)*du**2)
    relative = float(np.linalg.norm(actual_o-gaussian)/np.linalg.norm(actual_o))
    if center_error > 1.e-6 or np.min(overlap[significant]) < .99:
        raise ValueError("actual source O-mode gauge is not continuous")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT/f"source_actual_{n}.npz", coordinates_m=q,
        O_envelope=actual_o, X_envelope=actual_x, gaussian_envelope=gaussian,
        electric_ecef=electric, magnetic_ecef=magnetic, tangent_rad_m=tangent,
        Ne_m3=ne, mode_overlap=overlap, source_normal_ecef=basis[:, 0],
        local_O_eh_difference_scaled=eh_difference,
        local_O_eh_difference_center_port_envelope=residual_ports)
    result = {"n": n, "half_width_m": half_width_m, "spacing_m": du,
        "O_power_W": o_power, "X_power_W": x_power, "back_power_W": back_power,
        "local_O_eh_difference_center_port_norm_W": residual_norm_W,
        "local_O_eh_difference_definition": "E/H minus pointwise O reconstruction; positive fixed-center-port norm, not physical X power",
              "gaussian_O_field_relative_l2": relative,
              "center_gauge_complex_relative_error": float(center_error),
              "min_normalized_O_gauge_overlap": float(np.min(overlap[significant])),
              "field_tail_cutoff_relative": 1.e-8,
              "field_tail_points": int(np.count_nonzero(~significant))}
    (OUT/f"source_actual_{n}.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(f"S4r-b source O={o_power:.8g} W, X={x_power:.3g} W, Gaussian residual={relative:.3g}", flush=True)
    return result


def project_sampled_source_spectrum(source, arrays, case, model):
    """Project the sampled physical E/H, independently for each transverse k.

    The port medium is frozen at the source matching-plane center.  The
    resulting O envelope and positive non-O power use one shared carrier and
    a fixed, power-normalized center-port gauge.  This is distinct from the
    pointwise local-k projection in ``sample_actual_source``.
    """
    q = source["coordinates_m"]
    n = q.shape[0]
    dx = float(q[1, 0, 0]-q[0, 0, 0])
    if q.shape != (n, n, 2) or n < 5 or dx <= 0.:
        raise ValueError("invalid sampled physical source grid")
    basis, center = arrays["input_basis"], arrays["start_ecef_km"]
    kt0 = arrays["source_tangent_rad_m"]
    snapshot = MediumSnapshot.from_ah_model(model, center, case.medium_time_s)
    e = source["electric_ecef"]@basis
    h = source["magnetic_ecef"]@basis
    physical = np.concatenate((e[..., 1:], ETA0_OHM*h[..., 1:]), axis=-1)
    physical *= np.exp(-1j*(q@kt0))[..., None]
    spectrum = np.fft.fft2(physical, axes=(0, 1))
    k = 2.*np.pi*np.fft.fftfreq(n, d=dx)
    ku, kv = np.meshgrid(k, k, indexing="ij")
    eps_ref = dielectric_tensor_local(cold_plasma_dielectric_tensor(
        snapshot.omega, 1.e10, snapshot.B_ecef_T, snapshot.collision_s,
        plasma_coefficient=snapshot.plasma_coefficient), basis)
    tensor = (eps_ref-np.eye(3))/1.e10
    operator = _operators(np.full((n, n), snapshot.Ne_m3), kt0[0]+ku, kt0[1]+kv,
                          tensor, snapshot.omega)
    selected = [selected_forward_mode(snapshot, basis, kt0, label)[0] for label in ("O", "X")]
    backward = modal_ports(snapshot, basis, *kt0).backward
    scale = np.array([1., 1., ETA0_OHM, ETA0_OHM])
    references = []
    for ports in (selected, backward):
        states = np.column_stack([scale*port.state for port in ports])
        references.append(states/np.linalg.norm(states, axis=0))
    forward, reverse = _ports(operator, references)
    ports = np.concatenate((forward, reverse), axis=-1)
    coefficients = np.linalg.solve(ports, spectrum[..., None])[..., 0]
    power = np.sum(abs(coefficients)**2, axis=(0, 1))*dx**2/n**2
    reconstructed = np.einsum("...ij,...j->...i", ports, coefficients)
    reconstruction_error = float(np.linalg.norm(reconstructed-spectrum)/max(np.linalg.norm(spectrum), 1.e-300))
    sampled_flux = float(.5/ETA0_OHM*np.sum(np.real(
        physical[..., 0]*physical[..., 3].conj()-physical[..., 1]*physical[..., 2].conj()))*dx**2)
    net_port_power = float(power[0]+power[1]-power[2]-power[3])
    o_envelope = np.fft.ifft2(coefficients[..., 0])
    return {"O_envelope": o_envelope, "port_power_W": power,
            "non_O_positive_power_W": float(np.sum(power[1:])),
            "sampled_normal_flux_W": sampled_flux, "net_port_power_W": net_port_power,
            "spectrum_state_reconstruction_relative": reconstruction_error,
            "relative_to_local_O_l2": float(np.linalg.norm(o_envelope-source["O_envelope"])
                                             /max(np.linalg.norm(o_envelope), 1.e-300)),
            "frozen_source_Ne_m3": float(snapshot.Ne_m3),
            "sampled_source_Ne_range_m3": [float(np.min(source["Ne_m3"])),
                                             float(np.max(source["Ne_m3"]))]}
