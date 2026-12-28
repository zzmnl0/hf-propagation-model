"""Finite-plane AH ray-bundle transport of a coherent local Maxwell mode.

The phase convention is exp(i*k.r-i*omega*t).  A bundle consists of five
on-shell rays launched from one physical plane with a common tangential k.
Its transverse Jacobian is an actual plane-to-plane map, not a ray-frame
coordinate Jacobian.  All Maxwell derivatives are taken in a fixed ECEF
Cartesian basis.  This module is isolated from the production AH interface.
"""
from __future__ import annotations

import numpy as np
from scipy.constants import c, epsilon_0, mu_0
from scipy.interpolate import CubicSpline

from .ah_adapter import trace_to_plane
from .local_wave import MediumSnapshot, modal_ports

ETA0 = float(np.sqrt(mu_0 / epsilon_0))


def _cross_matrix(v):
    x, y, z = np.asarray(v, dtype=float)
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def maxwell_derivative(direction):
    """Hermitian dD/dk for D=omega*diag(epsilon_0*epsilon_r,mu_0)+C.k."""
    k = _cross_matrix(direction)
    zero = np.zeros((3, 3))
    return np.block([[zero, k], [-k, zero]])


def field_vector(port):
    return np.r_[port.electric_ecef, port.magnetic_ecef]


def normal_poynting(field_ecef, normal_ecef):
    """Time-averaged Poynting normal component of E/H, in W m^-2."""
    field = np.asarray(field_ecef)
    normal = np.asarray(normal_ecef, dtype=float)
    poynting = .5*np.real(np.cross(field[..., :3], np.conj(field[..., 3:])))
    return np.einsum("...i,...i->...", poynting, normal)


def _scaled(vector):
    return np.r_[vector[:3], ETA0 * vector[3:]]


def align_phase(reference, candidate):
    """Fix an arbitrary eigenvector phase using E and impedance-scaled H."""
    overlap = np.vdot(_scaled(reference), _scaled(candidate))
    if abs(overlap) < 1e-12:
        raise ValueError("local mode overlap is too small for a continuous gauge")
    return np.exp(-1j * np.angle(overlap))


def state_matrix(ports, direction):
    """Four tangential components, scaled to a well-conditioned SI basis."""
    modes = getattr(ports, direction)
    return np.column_stack([np.r_[p.electric_suv[1:], ETA0*p.magnetic_suv[1:]]
                            for p in modes])


def select_mode(ports, label):
    return next(p for p in ports.forward if p.label == label)


def _sample_at_planes(ray, start, basis, planes_m):
    position = ray["trajectory_ecef_km"]
    distance = 1000. * (position-start) @ basis[:, 0]
    if np.any(np.diff(distance) <= 0) or abs(distance[-1]-planes_m[-1]) > 1e-4:
        raise ValueError("ray does not cross the ordered planes in the forward direction")
    # Interpolate offsets rather than large absolute ECEF coordinates.
    data = np.column_stack((1000.*(position-start),
                            ray["wavevector_ecef_rad_km"]/1000.,
                            ray["group_time_s"], ray["action_rad"]))
    result = CubicSpline(distance, data, axis=0)(planes_m)
    result[:, :3] = start + result[:, :3]/1000.
    return result


def polarization_connection(psi, neighbor_psi, neighbor_uv_m, center_uv_m,
                            planes_m, basis):
    """Return WKB connection, Jacobians, and complete fixed-ECEF derivatives.

    psi has shape (plane,6); neighbor_psi has shape (plane,4,6) and the
    neighbor order is +u,-u,+v,-v.  The source interval is intentionally
    canceled in both the position and field derivatives.
    """
    ns = len(planes_m)
    flow = np.gradient(center_uv_m, planes_m, axis=0, edge_order=2)
    along = np.gradient(psi, planes_m, axis=0, edge_order=2)
    C = np.array([maxwell_derivative(basis[:, j]) for j in range(3)])
    connection = np.empty(ns)
    velocity = np.empty((ns, 3))
    maps = np.empty((ns, 2, 2))
    gradients = np.empty((ns, 3, 6), complex)
    for i in range(ns):
        dp = np.column_stack((neighbor_uv_m[i, 0]-neighbor_uv_m[i, 1],
                              neighbor_uv_m[i, 2]-neighbor_uv_m[i, 3]))
        df = np.column_stack((neighbor_psi[i, 0]-neighbor_psi[i, 1],
                              neighbor_psi[i, 2]-neighbor_psi[i, 3]))
        if abs(np.linalg.det(dp)) < 1e-12:
            raise ValueError("ray bundle is singular or too close to a caustic")
        transverse = df @ np.linalg.inv(dp)
        maps[i] = dp
        gradients[i, 1:] = transverse.T
        gradients[i, 0] = along[i] - transverse @ flow[i]
        velocity[i] = [np.real(np.vdot(psi[i], C[j] @ psi[i])) for j in range(3)]
        if abs(velocity[i, 0]) < 1e-12:
            raise ValueError("zero normal flux in WKB connection")
        B = sum(np.vdot(psi[i], C[j] @ gradients[i, j]) for j in range(3))
        connection[i] = -float(B.imag)/velocity[i, 0]
    return connection, velocity, maps, gradients


def _cumulative_trapezoid(values, coordinates):
    return np.r_[0., np.cumsum(.5*(values[1:]+values[:-1])*np.diff(coordinates))]


def trace_bundle(model, start_ecef_km, basis, tangent_k_rad_m, label,
                 distance_m, *, medium_time_s=0., neighbor_m=30.,
                 plane_samples=11, max_step_km=.03,
                 initial_hessian_rad_m2=None, selected_mode_solver=None):
    """Trace a five-ray bundle and reconstruct coherent transport diagnostics."""
    if model.collision_s != 0:
        raise ValueError("S4m Hermitian ray-bundle transport requires a lossless medium")
    if plane_samples < 3 or neighbor_m <= 0 or distance_m <= 0:
        raise ValueError("invalid bundle sampling")
    start = np.asarray(start_ecef_km, float)
    basis = np.asarray(basis, float)
    tangent = np.asarray(tangent_k_rad_m, float)
    initial_hessian = None if initial_hessian_rad_m2 is None else np.asarray(initial_hessian_rad_m2, float)
    if initial_hessian is not None and (initial_hessian.shape != (2, 2)
            or not np.all(np.isfinite(initial_hessian))
            or not np.allclose(initial_hessian, initial_hessian.T, atol=1e-12, rtol=0.)):
        raise ValueError("initial wavefront Hessian must be finite and symmetric")
    planes = np.linspace(0., distance_m, plane_samples)
    offsets = np.array([[0., 0.], [neighbor_m, 0.], [-neighbor_m, 0.],
                        [0., neighbor_m], [0., -neighbor_m]])
    target = start + basis[:, 0]*distance_m/1000.
    rays, raw = [], []
    for uv in offsets:
        point = start + basis[:, 1:] @ uv/1000.
        snapshot = MediumSnapshot.from_ah_model(model, point, medium_time_s)
        local_tangent = tangent if initial_hessian is None else tangent + initial_hessian @ uv
        mode = (select_mode(modal_ports(snapshot, basis, *local_tangent), label)
                if selected_mode_solver is None else
                selected_mode_solver(snapshot, basis, local_tangent, label)[0])
        ray = trace_to_plane(model, point, mode.k_ecef_rad_km, target, basis[:, 0],
                             max_path_km=3.*distance_m/1000.+.1, direction=1,
                             medium_time_s=medium_time_s, max_step_km=max_step_km)
        if ray["termination_status"] != "receiver_plane_crossed":
            raise RuntimeError("AH bundle ray did not reach receiver plane")
        rays.append(ray)
        raw.append(_sample_at_planes(ray, start, basis, planes))
    samples = np.asarray(raw)  # ray, plane, (position km, k rad/m, delay s, action rad)
    uv = np.einsum("dk,rnd->rnk", basis[:, 1:], 1000.*(samples[:, :, :3]-start))
    fields = np.empty((5, plane_samples, 6), complex)
    gauge = np.empty((5, plane_samples), complex)
    gap = np.empty(plane_samples)
    for i in range(plane_samples):
        for r in range(5):
            position = samples[r, i, :3]
            local_kt = basis[:, 1:].T @ samples[r, i, 3:6]
            snapshot = MediumSnapshot.from_ah_model(model, position, medium_time_s)
            if selected_mode_solver is None:
                ports = modal_ports(snapshot, basis, *local_kt)
                mode = select_mode(ports, label)
                local_gap = abs(ports.forward[0].k_suv_rad_m[0]-ports.forward[1].k_suv_rad_m[0])
            else:
                mode, local_gap = selected_mode_solver(snapshot, basis, local_kt, label)
            wave_error = np.linalg.norm(mode.k_ecef_rad_km/1000.-samples[r, i, 3:6])
            if wave_error > 2e-6:
                raise ValueError(f"AH and local Maxwell wavevectors disagree: {wave_error:g} rad/m")
            vec = field_vector(mode)
            reference = fields[0, i-1] if r == 0 and i else (fields[0, i] if r else vec)
            gauge[r, i] = align_phase(reference, vec)
            fields[r, i] = vec*gauge[r, i]
            if r == 0:
                gap[i] = local_gap
    connection, velocity, pairs, gradients = polarization_connection(
        fields[0], np.moveaxis(fields[1:], 0, 1), np.moveaxis(uv[1:], 0, 1),
        uv[0], planes, basis)
    phase = _cumulative_trapezoid(connection, planes)
    # First-order transverse variation of Berry phase.  The center's common-
    # plane transverse derivative is reused at the four neighboring paths;
    # its error is checked by rerunning selected bundles at half spacing.
    all_phase = np.empty((5, plane_samples))
    all_phase[0] = phase
    C = np.array([maxwell_derivative(basis[:, j]) for j in range(3)])
    for r in range(1, 5):
        along = np.gradient(fields[r], planes, axis=0, edge_order=2)
        flow = np.gradient(uv[r], planes, axis=0, edge_order=2)
        rates = np.empty(plane_samples)
        for i in range(plane_samples):
            grad = gradients[i].copy()
            grad[0] = along[i] - flow[i] @ grad[1:]
            V0 = np.real(np.vdot(fields[r, i], C[0] @ fields[r, i]))
            B = sum(np.vdot(fields[r, i], C[j] @ grad[j]) for j in range(3))
            rates[i] = -B.imag/V0
        all_phase[r] = _cumulative_trapezoid(rates, planes)
    jacobians = pairs/(2.*neighbor_m)
    determinant = np.linalg.det(jacobians)
    if np.any(determinant <= 1e-8):
        raise ValueError("bundle crosses or approaches a caustic")
    kt = np.einsum("dk,rnd->rnk", basis[:, 1:], samples[:, :, 3:6])
    hessians = np.empty((plane_samples, 2, 2))
    symmetry = np.empty(plane_samples)
    phase_error = np.empty((plane_samples, 4))
    for i in range(plane_samples):
        dkt = np.column_stack((kt[1, i]-kt[2, i], kt[3, i]-kt[4, i]))/(2.*neighbor_m)
        raw_hessian = dkt @ np.linalg.inv(jacobians[i])
        symmetry[i] = np.linalg.norm(raw_hessian-raw_hessian.T)
        hessians[i] = .5*(raw_hessian+raw_hessian.T)
        for r in range(1, 5):
            delta = uv[r, i]-uv[0, i]
            true_phase = samples[r, i, 7] + tangent @ offsets[r]
            if initial_hessian is not None:
                true_phase += .5 * offsets[r] @ initial_hessian @ offsets[r]
            predicted = samples[0, i, 7] + kt[0, i] @ delta + .5*delta @ hessians[i] @ delta
            phase_error[i, r-1] = true_phase-predicted
    # A local heuristic for adiabatic separation: relative variation of
    # power-normalized eigenvectors per wavelength of O/X mode splitting.
    state = np.column_stack((fields[0, :, :3], ETA0*fields[0, :, 3:]))
    rate = np.linalg.norm(np.gradient(state, planes, axis=0, edge_order=2), axis=1)
    adiabatic = rate/(np.maximum(np.linalg.norm(state, axis=1)*gap, 1e-30))
    lengths = np.array([len(r["path_km"]) for r in rays], int)
    trajectory = np.full((5, int(lengths.max()), 9), np.nan)
    for r, ray in enumerate(rays):
        trajectory[r, :lengths[r]] = np.column_stack((
            ray["trajectory_ecef_km"], ray["wavevector_ecef_rad_km"],
            ray["group_time_s"], ray["action_rad"], ray["path_km"]))
    return {"samples": samples, "uv_m": uv, "fields_ecef": fields, "gauge": gauge,
            "planes_m": planes, "jacobian": jacobians, "determinant": determinant,
            "hessian_rad_m2": hessians, "hessian_antisymmetry": symmetry,
            "eikonal_neighbor_error_rad": phase_error, "polarization_phase_rad": phase,
            "neighbor_polarization_phase_rad": all_phase,
            "polarization_connection_rad_m": connection, "maxwell_velocity": velocity,
            "field_gradients_ecef": gradients, "mode_gap_rad_m": gap,
            "adiabatic_indicator": adiabatic, "trajectory": trajectory,
            "trajectory_lengths": lengths,
            "max_ray_shell_residual": max(r["max_normalized_dispersion_residual"] for r in rays)}


def affine_values(values, uv, center_uv, jacobian, neighbor_m, query_uv):
    """First-order slowly varying value on a physical receiver plane."""
    derivative = np.column_stack((values[1]-values[2], values[3]-values[4]))/(2.*neighbor_m)
    gradient = derivative @ np.linalg.inv(jacobian)
    delta = np.asarray(query_uv)-center_uv
    return values[0] + np.einsum("...j,ij->...i", delta, gradient)
