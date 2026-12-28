"""Canonical finite Gaussian beam transport along one real AH branch.

The complex curvature follows a nine-ray Poincare map; real source-position
caustics therefore do not require taking the absolute value of a Jacobian.
This component does not itself include a scattering window or a ground RX.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from .ah_adapter import trace_to_plane
from .ecef_selected_mode import selected_forward_mode
from .local_wave import MediumSnapshot
from .ray_bundle_transport import (
    _cumulative_trapezoid, _sample_at_planes, align_phase, field_vector, maxwell_derivative,
    normal_poynting,
)


def trace_canonical_gaussian(model, start_ecef_km, basis, tangent_k_rad_m, label,
                             distance_m, *, waist_m=8000., power_W=1.,
                             initial_hessian_rad_m2=None, neighbor_m=30.,
                             momentum_step_rad_m=1.e-6, plane_samples=101,
                             max_step_km=.5, medium_time_s=0.,
                             ray_history=None, plane_positions_m=None):
    """Transport a Gaussian on fixed parallel ECEF planes with canonical rays."""
    if model.collision_s != 0. or waist_m <= 0. or power_W <= 0. or neighbor_m <= 0.:
        raise ValueError("canonical Gaussian requires positive dimensions and a lossless medium")
    if momentum_step_rad_m <= 0. or distance_m <= 0. or plane_samples < 5:
        raise ValueError("invalid canonical ray perturbations or planes")
    start = np.asarray(start_ecef_km, dtype=float)
    basis = np.asarray(basis, dtype=float)
    p0 = np.asarray(tangent_k_rad_m, dtype=float)
    real_hessian = (np.zeros((2, 2)) if initial_hessian_rad_m2 is None else
                    np.asarray(initial_hessian_rad_m2, dtype=float))
    if (start.shape != (3,) or basis.shape != (3, 3) or p0.shape != (2,) or
            real_hessian.shape != (2, 2) or
            not np.allclose(real_hessian, real_hessian.T, rtol=0., atol=1.e-12)):
        raise ValueError("invalid canonical beam geometry or initial curvature")
    z0 = real_hessian.astype(complex)+2j*np.eye(2)/float(waist_m)**2
    offsets = np.array([[0., 0.], [neighbor_m, 0.], [-neighbor_m, 0.],
                        [0., neighbor_m], [0., -neighbor_m],
                        [0., 0.], [0., 0.], [0., 0.], [0., 0.]])
    dp = float(momentum_step_rad_m)
    momenta = np.array([[0., 0.], [0., 0.], [0., 0.], [0., 0.], [0., 0.],
                        [dp, 0.], [-dp, 0.], [0., dp], [0., -dp]])
    if plane_positions_m is None:
        planes = np.linspace(0., distance_m, plane_samples)
    else:
        planes = np.asarray(plane_positions_m, dtype=float)
        if (planes.ndim != 1 or len(planes) < 5 or not np.all(np.isfinite(planes))
                or np.any(np.diff(planes) <= 0.) or abs(planes[0]) > 1.e-8
                or abs(planes[-1]-distance_m) > 1.e-6):
            raise ValueError("planes must span the ordered propagation segment")
        plane_samples = len(planes)
    target = start+basis[:, 0]*distance_m/1000.
    rays, raw = [], []
    if ray_history is not None and len(ray_history) != 9:
        raise ValueError("canonical ray history must contain nine rays")
    for i, (offset, delta_p) in enumerate(zip(offsets, momenta)):
        point = start+basis[:, 1:]@offset/1000.
        if ray_history is None:
            snapshot = MediumSnapshot.from_ah_model(model, point, medium_time_s)
            port, _ = selected_forward_mode(snapshot, basis, p0+delta_p, label)
            ray = trace_to_plane(model, point, port.k_ecef_rad_km, target, basis[:, 0],
                                 max_path_km=3.*distance_m/1000.+.1, direction=1,
                                 medium_time_s=medium_time_s, max_step_km=max_step_km)
            print(f"canonical rays {i+1}/9", flush=True)
        else:
            ray = ray_history[i]
            initial_p = basis[:, 1:].T@ray["wavevector_ecef_rad_km"][0]/1000.
            if (np.linalg.norm(ray["trajectory_ecef_km"][0]-point) > 1.e-8
                    or np.linalg.norm(initial_p-p0-delta_p) > 1.e-10):
                raise ValueError("ray history does not match the canonical source")
        if ray["termination_status"] != "receiver_plane_crossed":
            raise RuntimeError(f"canonical ray {i} did not reach its output plane")
        rays.append(ray)
        raw.append(_sample_at_planes(ray, start, basis, planes))
    samples = np.asarray(raw)
    q = np.einsum("dk,rnd->rnk", basis[:, 1:], 1000.*(samples[:, :, :3]-start))
    p = np.einsum("dk,rnd->rnk", basis[:, 1:], samples[:, :, 3:6])
    fields = np.empty((9, plane_samples, 6), dtype=complex)
    gaps = np.empty(plane_samples)
    wave_error = 0.
    for plane in range(plane_samples):
        for ray_index in range(9):
            point = samples[ray_index, plane, :3]
            snapshot = MediumSnapshot.from_ah_model(model, point, medium_time_s)
            port, gap = selected_forward_mode(snapshot, basis, p[ray_index, plane], label)
            wave_error = max(wave_error, float(np.linalg.norm(
                port.k_ecef_rad_km/1000.-samples[ray_index, plane, 3:6])))
            vector = field_vector(port)
            reference = (fields[0, plane-1] if ray_index == 0 and plane else
                         fields[0, plane] if ray_index else vector)
            fields[ray_index, plane] = vector*align_phase(reference, vector)
            if ray_index == 0:
                gaps[plane] = gap
    if wave_error > 2.e-6:
        raise ValueError(f"canonical AH/Maxwell wavevector mismatch: {wave_error:g} rad/m")

    def derivatives(values):
        dq = np.stack(((values[1]-values[2])/(2.*neighbor_m),
                       (values[3]-values[4])/(2.*neighbor_m)), axis=-1)
        dk = np.stack(((values[5]-values[6])/(2.*dp),
                       (values[7]-values[8])/(2.*dp)), axis=-1)
        return dq, dk

    a, b = derivatives(q)
    c_block, d = derivatives(p)
    q_complex = a+b@z0
    p_complex = c_block+d@z0
    determinant = np.linalg.det(q_complex)
    if np.any(abs(determinant) < 1.e-12):
        raise ValueError("complex Gaussian map is singular")
    logdet = np.log(abs(determinant))+1j*np.unwrap(np.angle(determinant))
    inverse_q = np.linalg.inv(q_complex)
    curvature = p_complex@inverse_q
    imaginary = .5*(curvature.imag+np.swapaxes(curvature.imag, -1, -2))
    if np.any(np.linalg.eigvalsh(imaginary) <= 0.):
        raise ValueError("Gaussian curvature is not positive imaginary")

    # Complexified polarization derivatives use both independent q and p rays.
    # This avoids inversion of the real-position map at its focal point.
    field_q, field_p = derivatives(fields)
    gradient = (field_q+field_p@z0)@inverse_q
    center = fields[0]
    along = np.gradient(center, planes, axis=0, edge_order=2)
    flow = np.gradient(q[0], planes, axis=0, edge_order=2)
    matrices = np.array([maxwell_derivative(basis[:, j]) for j in range(3)])
    qdot = np.gradient(q_complex, planes, axis=0, edge_order=2)
    connection = np.empty(plane_samples, dtype=complex)
    bilinear_flux = np.empty(plane_samples)
    for i in range(plane_samples):
        grad_s = along[i]-gradient[i]@flow[i]
        derivatives_ecef = (grad_s, gradient[i, :, 0], gradient[i, :, 1])
        bilinear_flux[i] = float(np.real(np.vdot(center[i], matrices[0]@center[i])))
        if abs(bilinear_flux[i]) < 1.e-12:
            raise ValueError("canonical beam encounters zero normal flux")
        contraction = sum(np.vdot(center[i], matrices[j]@derivatives_ecef[j]) for j in range(3))
        connection[i] = (-contraction/bilinear_flux[i]
                         + .5*np.trace(qdot[i]@inverse_q[i]))
    integral = _cumulative_trapezoid(connection, planes)
    initial_amplitude = np.sqrt(power_W*np.sqrt(np.linalg.det(z0.imag))/np.pi)
    amplitude = initial_amplitude*np.exp(-.5*(logdet-logdet[0])+integral)
    beam_power = abs(amplitude)**2*np.pi/np.sqrt(np.linalg.det(imaginary))

    canonical = np.block([[a, b], [c_block, d]])
    scaling = np.diag([waist_m, waist_m, 1./waist_m, 1./waist_m])
    scaled = np.linalg.inv(scaling)@canonical@scaling
    symplectic_form = np.block([[np.zeros((2, 2)), np.eye(2)], [-np.eye(2), np.zeros((2, 2))]])
    residual = np.linalg.norm(np.swapaxes(scaled, -1, -2)@symplectic_form@scaled
                              - symplectic_form, axis=(-2, -1))
    result = {"planes_m": planes, "samples": samples, "q_m": q, "p_rad_m": p,
            "fields_ecef": fields, "A": a, "B": b, "C": c_block, "D": d,
            "Q": q_complex, "Z_rad_m2": curvature, "det_A": np.linalg.det(a),
            "singular_A": np.linalg.svd(a, compute_uv=False), "log_det_Q": logdet,
            "connection_rad_m": connection, "connection_integral": integral,
            "amplitude_sqrtW_m": amplitude, "beam_power_W": beam_power,
            "symplectic_residual": residual, "mode_gap_rad_m": gaps,
            "normal_flux": normal_poynting(center, basis[:, 0]),
            "maxwell_bilinear_flux": bilinear_flux, "max_mode_wave_error_rad_m": wave_error,
            "max_ray_shell_residual": max(ray["max_normalized_dispersion_residual"] for ray in rays)}
    for i, ray in enumerate(rays):
        for name in ("trajectory_ecef_km", "wavevector_ecef_rad_km", "group_time_s", "action_rad"):
            result[f"raw_ray_{i}_{name}"] = ray[name]
        result[f"raw_ray_{i}_shell_residual"] = ray["max_normalized_dispersion_residual"]
    return result


def recover_ray_history(saved):
    """Recover the nine interpolation histories without pickle from a beam archive."""
    names = ("trajectory_ecef_km", "wavevector_ecef_rad_km", "group_time_s", "action_rad")
    rays = []
    for i in range(9):
        ray = {name: np.asarray(saved[f"raw_ray_{i}_{name}"]) for name in names}
        ray["max_normalized_dispersion_residual"] = float(saved[f"raw_ray_{i}_shell_residual"])
        ray["termination_status"] = "receiver_plane_crossed"
        rays.append(ray)
    return rays


def phase_resolved_planes(rays, start, basis, distance_m, *, waist_m,
                          neighbor_m, momentum_step_rad_m,
                          initial_hessian_rad_m2=None, max_phase_step=.06,
                          max_plane_spacing_m=300.):
    """Resolve complex beam determinant through a focus before evaluating E/H.

    A densely sampled ray map locates the narrow Gouy transition.  It is then
    decimated by accumulated phase variation and distance to limit costly local
    modal solves.  High-phase-change probe intervals are bisected until
    resolved; the final selected planes include both endpoints.
    """
    start, basis = np.asarray(start, float), np.asarray(basis, float)
    real_hessian = (np.zeros((2, 2)) if initial_hessian_rad_m2 is None
                    else np.asarray(initial_hessian_rad_m2, float))
    z0 = real_hessian.astype(complex)+2j*np.eye(2)/float(waist_m)**2
    splines = []
    for ray in rays:
        relative_m = 1000.*(ray["trajectory_ecef_km"]-start)
        abscissa = relative_m@basis[:, 0]
        if np.any(np.diff(abscissa) <= 0.) or abs(abscissa[-1]-distance_m) > 1.e-4:
            raise ValueError("ray does not span the ordered phase probe planes")
        splines.append(CubicSpline(abscissa, relative_m@basis[:, 1:], axis=0))

    def determinant(points):
        q = np.array([spline(points) for spline in splines])
        a = np.stack(((q[1]-q[2])/(2.*neighbor_m),
                      (q[3]-q[4])/(2.*neighbor_m)), axis=-1)
        b = np.stack(((q[5]-q[6])/(2.*momentum_step_rad_m),
                      (q[7]-q[8])/(2.*momentum_step_rad_m)), axis=-1)
        return np.linalg.det(a+b@z0)

    probe = np.linspace(0., distance_m, 20001)
    values = determinant(probe)
    for _ in range(30):
        if np.min(abs(values)) < 1.e-14:
            raise ValueError("complex Gaussian map is singular in phase probe")
        increments = abs(np.angle(values[1:]/values[:-1]))
        split = increments > max_phase_step/2.
        if not np.any(split):
            break
        mid = .5*(probe[:-1][split]+probe[1:][split])
        probe = np.r_[probe, mid]
        values = np.r_[values, determinant(mid)]
        order = np.argsort(probe)
        probe, values = probe[order], values[order]
    else:
        raise ValueError("could not resolve the Gaussian caustic phase")
    keep = [0]
    accumulated = 0.
    for i, increment in enumerate(increments, start=1):
        accumulated += increment
        if accumulated >= max_phase_step/2. or probe[i]-probe[keep[-1]] >= max_plane_spacing_m:
            keep.append(i)
            accumulated = 0.
    if keep[-1] != len(probe)-1:
        keep.append(len(probe)-1)
    return probe[keep]
