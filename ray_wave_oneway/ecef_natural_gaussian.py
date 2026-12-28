"""Local canonical Gaussian on group-normal sections of an AH ray.

This is a lossless, one-branch paraxial transport component.  The source is
defined on the input plane, and the output is a plane through the requested
point with its own normal.  It does not by itself solve a scattering link.
"""

from __future__ import annotations
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from .ah_adapter import trace_to_plane
from .ecef_selected_mode import selected_forward_mode
from .local_wave import MediumSnapshot
from .ray_bundle_transport import (_cumulative_trapezoid, align_phase,
                                   field_vector, maxwell_derivative, normal_poynting)


def trace_natural_rays(model, start, input_basis, tangent, target, output_normal,
                       label, *, neighbor_m=30., momentum_step_rad_m=1.e-6,
                       max_path_km=600., max_step_km=.5, medium_time_s=0.):
    """Launch nine on-shell rays on the actual input plane."""
    start, basis, tangent = np.asarray(start, float), np.asarray(input_basis, float), np.asarray(tangent, float)
    target, output_normal = np.asarray(target, float), np.asarray(output_normal, float)
    if (start.shape != (3,) or target.shape != (3,) or output_normal.shape != (3,)
            or basis.shape != (3, 3) or tangent.shape != (2,)
            or not all(np.all(np.isfinite(x)) for x in (start, target, output_normal, basis, tangent))
            or not np.allclose(basis.T@basis, np.eye(3), atol=1.e-10)
            or np.linalg.det(basis) < .999999 or np.linalg.norm(output_normal) < 1.e-12):
        raise ValueError("invalid natural ray source or output plane")
    if neighbor_m <= 0. or momentum_step_rad_m <= 0. or max_path_km <= 0. or max_step_km <= 0.:
        raise ValueError("natural ray steps and path must be positive")
    offsets = np.array([[0., 0.], [neighbor_m, 0.], [-neighbor_m, 0.],
                        [0., neighbor_m], [0., -neighbor_m],
                        [0., 0.], [0., 0.], [0., 0.], [0., 0.]])
    d = float(momentum_step_rad_m)
    momenta = np.array([[0., 0.], [0., 0.], [0., 0.], [0., 0.], [0., 0.],
                        [d, 0.], [-d, 0.], [0., d], [0., -d]])
    rays = []
    for i, (offset, delta) in enumerate(zip(offsets, momenta)):
        point = start+basis[:, 1:]@offset/1000.
        snapshot = MediumSnapshot.from_ah_model(model, point, medium_time_s)
        port, _ = selected_forward_mode(snapshot, basis, tangent+delta, label)
        ray = trace_to_plane(model, point, port.k_ecef_rad_km, target, output_normal,
                             max_path_km=max_path_km, direction=1,
                             max_step_km=max_step_km, medium_time_s=medium_time_s)
        if ray["termination_status"] != "receiver_plane_crossed":
            raise RuntimeError(f"natural ray {i} did not reach the output plane")
        rays.append(ray)
        print(f"natural rays {i+1}/9", flush=True)
    return rays


class _MovingPlaneSamples:
    """Intersect saved ray curves with sections normal to the center ray."""
    def __init__(self, rays, start, input_basis, output_normal, neighbor_m, dp, z0,
                 output_direction_cos_min=.999, transported_frame=False):
        if len(rays) != 9:
            raise ValueError("natural ray map requires nine histories")
        self.rays = rays
        self.start = np.asarray(start, float)
        self.input_normal = np.asarray(input_basis, float)[:, 0]
        self.u_reference = np.asarray(input_basis, float)[:, 1]
        self.transported_frame = bool(transported_frame)
        self.output_normal = np.asarray(output_normal, float)
        self.output_direction_cos_min = float(output_direction_cos_min)
        if not 0. < self.output_direction_cos_min <= 1.:
            raise ValueError("invalid minimum output direction cosine")
        self.neighbor = float(neighbor_m)
        self.dp = float(dp)
        self.z0 = z0
        self.splines = []
        for ray in rays:
            if (ray["termination_status"] != "receiver_plane_crossed"
                    or np.any(np.diff(ray["path_km"]) <= 0.)):
                raise ValueError("natural ray history is incomplete or unordered")
            data = np.column_stack((1000.*(ray["trajectory_ecef_km"]-self.start),
                                    ray["wavevector_ecef_rad_km"]/1000.,
                                    ray["group_time_s"], ray["action_rad"]))
            self.splines.append(CubicSpline(ray["path_km"]*1000., data, axis=0))
        for ray in rays:
            source_error = abs((ray["trajectory_ecef_km"][0]-self.start)@self.input_normal)*1000.
            output_error = abs((ray["trajectory_ecef_km"][-1]-rays[0]["trajectory_ecef_km"][-1])
                               @self.output_normal)*1000.
            if max(source_error, output_error) > .05:
                raise ValueError("natural ray history does not match its physical endpoint planes")
        self.length = float(rays[0]["path_km"][-1]*1000.)
        self.cache = {}

    def get(self, s):
        s = float(s)
        if s in self.cache:
            return self.cache[s]
        center = self.splines[0](s)
        normal = np.asarray(self.splines[0](s, 1)[:3], float)
        normal /= np.linalg.norm(normal)
        if s == 0.:
            normal = self.input_normal
        elif s == self.length:
            if np.dot(normal, self.output_normal) < self.output_direction_cos_min:
                raise ValueError("output plane is too oblique to the outgoing ray")
            normal = self.output_normal/np.linalg.norm(self.output_normal)
        if self.transported_frame:
            cosine = float(np.dot(self.input_normal, normal))
            if cosine <= -1.+1.e-8:
                raise ValueError("moving normal is antiparallel to the source-plane normal")
            rotation_axis = np.cross(self.input_normal, normal)
            u = (self.u_reference + np.cross(rotation_axis, self.u_reference)
                 + np.cross(rotation_axis, np.cross(rotation_axis, self.u_reference))/(1.+cosine))
        else:
            u = self.u_reference-normal*np.dot(normal, self.u_reference)
        if np.linalg.norm(u) < .1:
            raise ValueError("moving transverse basis is singular")
        u /= np.linalg.norm(u)
        basis = np.column_stack((normal, u, np.cross(normal, u)))
        samples = [center]
        for ray, spline in zip(self.rays[1:], self.splines[1:]):
            if s == 0.:
                value = spline(0.)
            elif s == self.length:
                value = spline(ray["path_km"][-1]*1000.)
            else:
                signed = 1000.*(ray["trajectory_ecef_km"]-self.start)@normal-center[:3]@normal
                candidates = np.flatnonzero(signed[:-1]*signed[1:] <= 0.)
                if not len(candidates):
                    raise ValueError("neighboring AH ray misses a moving section")
                path = ray["path_km"]*1000.
                index = int(candidates[np.argmin(abs(.5*(path[candidates]+path[candidates+1])-s))])
                def plane_residual(path_m):
                    return float((spline(path_m)[:3]-center[:3])@normal)
                root = brentq(plane_residual, path[index], path[index+1], xtol=1.e-8)
                value = spline(root)
            samples.append(value)
        samples = np.asarray(samples)
        q = (samples[:, :3]-center[:3])@basis[:, 1:]
        p = samples[:, 3:6]@basis[:, 1:]
        a = np.stack(((q[1]-q[2])/(2.*self.neighbor), (q[3]-q[4])/(2.*self.neighbor)), axis=-1)
        b = np.stack(((q[5]-q[6])/(2.*self.dp), (q[7]-q[8])/(2.*self.dp)), axis=-1)
        c = np.stack(((p[1]-p[2])/(2.*self.neighbor), (p[3]-p[4])/(2.*self.neighbor)), axis=-1)
        d = np.stack(((p[5]-p[6])/(2.*self.dp), (p[7]-p[8])/(2.*self.dp)), axis=-1)
        result = (basis, samples, q, p, a, b, c, d, np.linalg.det(a+b@self.z0))
        self.cache[s] = result
        return result

    def planes(self, max_phase_step=.04, max_spacing_m=200.):
        count = max(5, int(np.ceil(self.length/max_spacing_m))+1)
        positions = list(np.linspace(0., self.length, count))
        for _ in range(30):
            values = np.array([self.get(s)[-1] for s in positions])
            if np.min(abs(values)) < 1.e-14:
                raise ValueError("moving Gaussian map is singular")
            increments = abs(np.angle(values[1:]/values[:-1]))
            indices = np.flatnonzero(increments > max_phase_step/2.)
            if not len(indices):
                return np.asarray(positions)
            positions = sorted(positions+[.5*(positions[i]+positions[i+1]) for i in indices])
        raise ValueError("could not resolve moving-section Gaussian phase")


def sample_natural_gaussian(model, rays, start, input_basis, output_normal, label,
                            *, waist_m=8000., power_W=1., neighbor_m=30.,
                            momentum_step_rad_m=1.e-6, initial_hessian_rad_m2=None,
                            initial_imaginary_hessian_rad_m2=None,
                            max_phase_step=.04, max_spacing_m=200., medium_time_s=0.,
                            output_direction_cos_min=.999, transported_frame=False,
                            field_sampler=None):
    """Compute E/H, curvature, phase and power on the moving sections."""
    real_hessian = (np.zeros((2, 2)) if initial_hessian_rad_m2 is None
                    else np.asarray(initial_hessian_rad_m2, float))
    if model.collision_s != 0. or waist_m <= 0. or power_W <= 0.:
        raise ValueError("natural Gaussian requires a lossless positive-power source")
    if neighbor_m <= 0. or momentum_step_rad_m <= 0. or max_phase_step <= 0. or max_spacing_m <= 0.:
        raise ValueError("natural Gaussian sampling intervals must be positive")
    if real_hessian.shape != (2, 2) or not np.allclose(real_hessian, real_hessian.T):
        raise ValueError("invalid initial real wavefront curvature")
    imaginary_hessian = (2.*np.eye(2)/waist_m**2 if initial_imaginary_hessian_rad_m2 is None
                         else np.asarray(initial_imaginary_hessian_rad_m2, float))
    if (imaginary_hessian.shape != (2, 2) or not np.all(np.isfinite(imaginary_hessian))
            or not np.allclose(imaginary_hessian, imaginary_hessian.T)
            or np.min(np.linalg.eigvalsh(imaginary_hessian)) <= 0.):
        raise ValueError("initial imaginary Gaussian curvature must be positive definite")
    z0 = real_hessian.astype(complex)+1j*imaginary_hessian
    sampler = _MovingPlaneSamples(rays, start, input_basis, output_normal,
                                  neighbor_m, momentum_step_rad_m, z0,
                                  output_direction_cos_min=output_direction_cos_min,
                                  transported_frame=transported_frame)
    planes = sampler.planes(max_phase_step=max_phase_step, max_spacing_m=max_spacing_m)
    rows = [sampler.get(s) for s in planes]
    basis = np.array([row[0] for row in rows])
    samples = np.array([row[1] for row in rows]).transpose(1, 0, 2)
    q = np.array([row[2] for row in rows]).transpose(1, 0, 2)
    p = np.array([row[3] for row in rows]).transpose(1, 0, 2)
    a, b, c, d = (np.array([row[k] for row in rows]) for k in range(4, 8))
    qmap, pmap = a+b@z0, c+d@z0
    det = np.linalg.det(qmap)
    logdet = np.log(abs(det))+1j*np.unwrap(np.angle(det))
    inverse_q = np.linalg.inv(qmap)
    z = pmap@inverse_q
    imaginary = .5*(z.imag+np.swapaxes(z.imag, -1, -2))
    if np.any(np.linalg.eigvalsh(imaginary) <= 0.):
        raise ValueError("natural Gaussian curvature has non-positive imaginary part")
    if field_sampler is not None:
        fields, gap, wave_error = field_sampler(model, np.asarray(start), basis, samples,
                                                p, label, medium_time_s)
    else:
        fields = np.empty((9, len(planes), 6), complex)
        gap = np.empty(len(planes))
        wave_error = 0.
        for j in range(len(planes)):
            for r in range(9):
                point = np.asarray(start)+samples[r, j, :3]/1000.
                snapshot = MediumSnapshot.from_ah_model(model, point, medium_time_s)
                port, this_gap = selected_forward_mode(snapshot, basis[j], p[r, j], label)
                wave_error = max(wave_error, float(np.linalg.norm(port.k_ecef_rad_km/1000.-samples[r, j, 3:6])))
                vector = field_vector(port)
                reference = fields[0, j-1] if r == 0 and j else fields[0, j] if r else vector
                fields[r, j] = vector*align_phase(reference, vector)
                if r == 0:
                    gap[j] = this_gap
    if wave_error > 2.e-6:
        raise ValueError(f"natural AH/Maxwell wavevector mismatch: {wave_error:g} rad/m")
    fq = np.stack(((fields[1]-fields[2])/(2.*neighbor_m),
                   (fields[3]-fields[4])/(2.*neighbor_m)), axis=-1)
    fp = np.stack(((fields[5]-fields[6])/(2.*momentum_step_rad_m),
                   (fields[7]-fields[8])/(2.*momentum_step_rad_m)), axis=-1)
    gradient = (fq+fp@z0)@inverse_q
    center = fields[0]
    along = np.gradient(center, planes, axis=0, edge_order=2)
    qdot = np.gradient(qmap, planes, axis=0, edge_order=2)
    connection = np.empty(len(planes), complex)
    bilinear_flux = np.empty(len(planes))
    for i in range(len(planes)):
        matrices = [maxwell_derivative(basis[i, :, j]) for j in range(3)]
        bilinear_flux[i] = float(np.real(np.vdot(center[i], matrices[0]@center[i])))
        if abs(bilinear_flux[i]) < 1.e-12:
            raise ValueError("natural Gaussian encounters zero normal flux")
        derivatives = (along[i], gradient[i, :, 0], gradient[i, :, 1])
        contraction = sum(np.vdot(center[i], matrices[j]@derivatives[j]) for j in range(3))
        connection[i] = -contraction/bilinear_flux[i]+.5*np.trace(qdot[i]@inverse_q[i])
    integral = _cumulative_trapezoid(connection, planes)
    initial_amplitude = np.sqrt(power_W*np.sqrt(np.linalg.det(z0.imag))/np.pi)
    amplitude = initial_amplitude*np.exp(-.5*(logdet-logdet[0])+integral)
    beam_power = abs(amplitude)**2*np.pi/np.sqrt(np.linalg.det(imaginary))
    matrix = np.block([[a, b], [c, d]])
    scaling = np.diag([waist_m, waist_m, 1./waist_m, 1./waist_m])
    scaled = np.linalg.inv(scaling)@matrix@scaling
    omega = np.block([[np.zeros((2, 2)), np.eye(2)], [-np.eye(2), np.zeros((2, 2))]])
    residual = np.linalg.norm(np.swapaxes(scaled, -1, -2)@omega@scaled-omega, axis=(-2, -1))
    return {"planes_m": planes, "basis_suv_ecef": basis, "samples_relative_m": samples,
            "q_m": q, "p_rad_m": p, "fields_ecef": fields, "A": a, "B": b,
            "C": c, "D": d, "Q": qmap, "Z_rad_m2": z, "log_det_Q": logdet,
            "det_A": np.linalg.det(a), "connection_integral": integral,
            "amplitude_sqrtW_m": amplitude, "beam_power_W": beam_power,
            "symplectic_residual": residual, "mode_gap_rad_m": gap,
            "normal_flux": normal_poynting(center, basis[:, :, 0]),
            "maxwell_bilinear_flux": bilinear_flux, "max_mode_wave_error_rad_m": wave_error,
            "max_ray_shell_residual": max(ray["max_normalized_dispersion_residual"] for ray in rays)}
