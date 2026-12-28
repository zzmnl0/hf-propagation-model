"""Nine-ray common-plane polarization derivative refinement for S4m.

Four real corner rays augment the saved center and axial rays.  No full-wave
reference or original bundle is changed.  The fitted fields are fixed-ECEF,
power-normalized E/H with a common continuous local phase gauge.
"""
from __future__ import annotations

import numpy as np

from .ah_adapter import trace_to_plane
from .local_wave import MediumSnapshot, modal_ports
from .ray_bundle_transport import (
    _cumulative_trapezoid, _sample_at_planes, align_phase, field_vector,
    maxwell_derivative, select_mode,
)


def quadratic_derivatives(uv, fields, reference_uv, scale):
    """Fit ECEF field through nine points; return gradients at the first five."""
    relative = (np.asarray(uv)-reference_uv)/scale
    x, y = relative[:, 0], relative[:, 1]
    design = np.column_stack((np.ones(len(x)), x, y, .5*x*x, x*y, .5*y*y))
    coeff, _, rank, singular = np.linalg.lstsq(design, fields, rcond=None)
    if rank != 6 or singular[-1] < 1e-8*singular[0]:
        raise ValueError("nine-ray physical-plane field fit is rank deficient")
    gradients = np.empty((5, 2, 6), complex)
    for j in range(5):
        gradients[j, 0] = (coeff[1] + x[j]*coeff[3] + y[j]*coeff[4])/scale
        gradients[j, 1] = (coeff[2] + x[j]*coeff[4] + y[j]*coeff[5])/scale
    residual = np.linalg.norm(design @ coeff-fields)/max(np.linalg.norm(fields), 1e-30)
    return gradients, float(residual), float(singular[0]/singular[-1])


def refine_polarization(model, start, basis, tangent, label, bundle, *,
                        medium_time_s=0., neighbor_m=30., max_step_km=.03,
                        initial_hessian_rad_m2=None):
    """Add four corner rays and calculate each axial ray's WKB phase."""
    if model.collision_s != 0:
        raise ValueError("S4m Hermitian polarization refinement requires a lossless medium")
    planes = np.asarray(bundle["planes_m"])
    initial_hessian = None if initial_hessian_rad_m2 is None else np.asarray(initial_hessian_rad_m2, float)
    if initial_hessian is not None and (initial_hessian.shape != (2, 2)
            or not np.all(np.isfinite(initial_hessian))
            or not np.allclose(initial_hessian, initial_hessian.T, atol=1e-12, rtol=0.)):
        raise ValueError("initial wavefront Hessian must be finite and symmetric")
    target = np.asarray(start)+basis[:, 0]*planes[-1]/1000.
    offsets = neighbor_m*np.array([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])
    samples, rays = [], []
    for q in offsets:
        point = start+basis[:, 1:] @ q/1000.
        medium = MediumSnapshot.from_ah_model(model, point, medium_time_s)
        local_tangent = tangent if initial_hessian is None else tangent + initial_hessian @ q
        mode = select_mode(modal_ports(medium, basis, *local_tangent), label)
        ray = trace_to_plane(model, point, mode.k_ecef_rad_km, target, basis[:, 0],
                             max_path_km=3.*planes[-1]/1000.+.1, direction=1,
                             medium_time_s=medium_time_s, max_step_km=max_step_km)
        if ray["termination_status"] != "receiver_plane_crossed":
            raise RuntimeError("corner AH ray did not reach receiver plane")
        samples.append(_sample_at_planes(ray, start, basis, planes))
        rays.append(ray)
    samples = np.concatenate((bundle["samples"], np.asarray(samples)), axis=0)
    uv = np.einsum("dk,rnd->rnk", basis[:, 1:], 1000.*(samples[:, :, :3]-start))
    fields = np.empty((9, len(planes), 6), complex)
    fields[:5] = bundle["fields_ecef"]
    for j in range(len(planes)):
        for r in range(5, 9):
            medium = MediumSnapshot.from_ah_model(model, samples[r, j, :3], medium_time_s)
            kt = basis[:, 1:].T @ samples[r, j, 3:6]
            mode = select_mode(modal_ports(medium, basis, *kt), label)
            vector = field_vector(mode)
            fields[r, j] = vector*align_phase(fields[0, j], vector)
    gradient = np.empty((5, len(planes), 2, 6), complex)
    residual, condition = 0., 0.
    for j in range(len(planes)):
        gradient[:, j], err, cond = quadratic_derivatives(uv[:, j], fields[:, j],
                                                            uv[0, j], neighbor_m)
        residual, condition = max(residual, err), max(condition, cond)
    C = np.array([maxwell_derivative(basis[:, j]) for j in range(3)])
    phases = np.empty((5, len(planes)))
    for r in range(5):
        flow = np.gradient(uv[r], planes, axis=0, edge_order=2)
        along = np.gradient(fields[r], planes, axis=0, edge_order=2)
        rate = np.empty(len(planes))
        for j in range(len(planes)):
            transverse = gradient[r, j]
            spatial = np.vstack((along[j]-flow[j] @ transverse, transverse))
            velocity = float(np.real(np.vdot(fields[r, j], C[0] @ fields[r, j])))
            B = sum(np.vdot(fields[r, j], C[i] @ spatial[i]) for i in range(3))
            rate[j] = -B.imag/velocity
        phases[r] = _cumulative_trapezoid(rate, planes)
    lengths = np.array([len(r["path_km"]) for r in rays], int)
    trajectory = np.full((4, int(lengths.max()), 9), np.nan)
    for r, ray in enumerate(rays):
        trajectory[r, :lengths[r]] = np.column_stack((ray["trajectory_ecef_km"],
            ray["wavevector_ecef_rad_km"], ray["group_time_s"], ray["action_rad"], ray["path_km"]))
    return {"neighbor_polarization_phase_rad": phases,
            "corner_samples": samples[5:], "corner_fields_ecef": fields[5:],
            "corner_trajectory": trajectory, "corner_trajectory_lengths": lengths,
            "gradient_fit_max_relative_residual": np.array(residual),
            "gradient_fit_max_condition": np.array(condition),
            "old_neighbor_phase_rad": bundle["neighbor_polarization_phase_rad"].copy()}
