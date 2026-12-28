"""Power-normalized Gaussian optics and fixed receiver projection for AH3D.

The transverse phase-space state is (u, v, k_u, k_v), in m and rad/m.
Each plane uses a right-handed (u, v, forward) basis. The phasor convention
is exp(-i omega t); the central ray contributes exp(+i action).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import fft2, fftfreq, fftshift, next_fast_len
from scipy.interpolate import CubicHermiteSpline, CubicSpline


_I = np.eye(2)
_J = np.block([[np.zeros((2, 2)), _I], [-_I, np.zeros((2, 2))]])
_PROBE_Z = 2j * _I / 2000.0**2
_MI_SCALE = np.array([1e3, 1e3, 1e-3, 1e-3])


def _vector(pair):
    array = np.asarray(pair, dtype=float)
    if array.shape != (2,) or not np.all(np.isfinite(array)):
        raise ValueError("a plane coordinate or wavevector must have two finite components")
    return array


def _curvature(matrix):
    z = np.asarray(matrix, dtype=complex)
    if (
        z.shape != (2, 2)
        or not np.all(np.isfinite(z))
        or not np.allclose(z, z.T, atol=1e-14, rtol=1e-6)
        or np.min(np.linalg.eigvalsh(z.imag)) <= 0.0
    ):
        raise ValueError("Gaussian curvature must be complex symmetric with positive imaginary part")
    return (z + z.T) / 2.0


@dataclass(frozen=True)
class Gaussian:
    center_m: np.ndarray
    tangent_rad_m: np.ndarray
    curvature_rad_m2: np.ndarray
    amplitude_sqrtW_m: complex

    def __post_init__(self):
        object.__setattr__(self, "center_m", _vector(self.center_m))
        object.__setattr__(self, "tangent_rad_m", _vector(self.tangent_rad_m))
        object.__setattr__(self, "curvature_rad_m2", _curvature(self.curvature_rad_m2))
        if not np.isfinite(self.amplitude_sqrtW_m):
            raise ValueError("non-finite Gaussian peak amplitude")

    @property
    def power_W(self):
        area = np.pi / np.sqrt(np.linalg.det(self.curvature_rad_m2.imag))
        return float(abs(self.amplitude_sqrtW_m)**2 * area)

    def sample(self, uv_m, carrier_rad_m=(0.0, 0.0)):
        """Return the envelope after removing exp(i carrier dot uv_m)."""
        q = np.asarray(uv_m, dtype=float) - self.center_m
        carrier = _vector(carrier_rad_m)
        phase = (
            0.5 * np.einsum("...i,ij,...j->...", q, self.curvature_rad_m2, q)
            + q @ (self.tangent_rad_m - carrier)
            - self.center_m @ carrier
        )
        return self.amplitude_sqrtW_m * np.exp(1j * phase)


def waist(radius_m, power_W=1.0, center_m=(0.0, 0.0), tangent_rad_m=(0.0, 0.0)):
    """Gaussian with the requested 1/e field radius, in one or both axes."""
    radii = np.broadcast_to(np.asarray(radius_m, dtype=float), (2,))
    if (
        np.any(~np.isfinite(radii)) or np.any(radii <= 0.0)
        or not np.isfinite(power_W) or power_W < 0.0
    ):
        raise ValueError("Gaussian radii must be positive and power nonnegative")
    amplitude = np.sqrt(2.0 * power_W / (np.pi * np.prod(radii)))
    return Gaussian(center_m, tangent_rad_m, 2j * np.diag(radii**-2), amplitude)


def _matrix_blocks(matrix):
    return matrix[:2, :2], matrix[:2, 2:], matrix[2:, :2], matrix[2:, 2:]


def symplectic_matrix(matrix, *, scale_m=2000.0, max_defect=2e-3):
    """Project a small, measured finite-difference defect near Sp(4,R)."""
    m = np.asarray(matrix, dtype=float)
    if m.shape != (4, 4) or not np.all(np.isfinite(m)) or scale_m <= 0.0:
        raise ValueError("invalid canonical map")
    scale = np.array([scale_m, scale_m, 1.0 / scale_m, 1.0 / scale_m])
    balanced = m * scale / scale[:, None]
    defect = float(np.linalg.norm(balanced.T @ _J @ balanced - _J, ord=2))
    if defect > max_defect:
        raise ValueError(f"ray map symplectic defect {defect:.4g} exceeds {max_defect:.4g}")
    corrected = balanced
    if defect > 5e-14:
        for _ in range(5):
            corrected = 0.5 * (corrected - _J @ np.linalg.inv(corrected).T @ _J)
            if np.linalg.norm(corrected.T @ _J @ corrected - _J, ord=2) < 5e-13:
                break
        else:
            raise ValueError("symplectic projection failed")
    return corrected * scale[:, None] / scale, defect


def pullback_curvature(matrix, target_z):
    """Choose TX curvature for a prescribed wavefront on a reference plane."""
    target = _curvature(target_z)
    a, b, c, d = _matrix_blocks(symplectic_matrix(matrix)[0])
    return _curvature(np.linalg.solve(d - target @ b, target @ a - c))


@dataclass(frozen=True)
class MetaplecticLift:
    curvature_rad_m2: np.ndarray
    determinant_phase_rad: float

    def __post_init__(self):
        object.__setattr__(self, "curvature_rad_m2", _curvature(self.curvature_rad_m2))
        if not np.isfinite(self.determinant_phase_rad):
            raise ValueError("non-finite wavefront determinant phase")


def matrix_in_metres(matrix_km):
    """Change (km, rad/km) coordinate units to (m, rad/m)."""
    return np.asarray(matrix_km) * (_MI_SCALE[:, None] / _MI_SCALE)


def map_path_from_bundle(center, final_matrix_km, initial_basis, *, step_km=5.0):
    """Use the nine AH3D trajectories to sample a continuous Gaussian phase lift."""
    if step_km <= 0.0:
        raise ValueError("phase lift sampling step must be positive")

    def curve(ray):
        speed = ray["group_velocity_ecef_km_s"]
        slope = speed / np.linalg.norm(speed, axis=-1, keepdims=True)
        return CubicHermiteSpline(ray["path_km"], ray["trajectory_ecef_km"], slope, extrapolate=False)

    initial_basis = np.asarray(initial_basis, dtype=float)
    if (
        initial_basis.shape != (3, 3)
        or not np.allclose(initial_basis @ initial_basis.T, np.eye(3), atol=1e-10)
        or np.linalg.det(initial_basis) <= 0.0
        or initial_basis[2] @ center["group_velocity_ecef_km_s"][0] <= 0.0
    ):
        raise ValueError("phase lift initial basis must be right-handed and point forward")
    neighbors = center["beam_neighbors"]
    offsets = np.asarray(center["beam_initial_offsets"], dtype=float)
    if len(neighbors) != 8 or offsets.shape != (8, 4):
        raise ValueError("phase lift requires the eight canonical neighbor rays")
    widths = offsets[1::2] - offsets[::2]
    if not np.allclose(widths, np.diag(np.diag(widths))) or np.min(np.diag(widths)) <= 0.0:
        raise ValueError("unexpected phase lift neighbor order")
    full_length = float(center["path_km"][-1])
    s = np.linspace(0.0, full_length, max(3, int(np.ceil(full_length / step_km)) + 1))[1:-1]
    # A tilted terminal plane can intercept neighbours before the last normal section.
    s = s[s < full_length-min(.1*full_length, 2.)]
    central_curve = curve(center)
    positions = central_curve(s)
    normals = central_curve(s, 1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    axes = np.empty((len(s), 2, 3))
    previous_u = initial_basis[0]
    for i, normal in enumerate(normals):
        u = previous_u - (previous_u @ normal) * normal
        size = np.linalg.norm(u)
        if size <= 1e-6:
            raise ValueError("refine phase lift sampling to follow the moving frame")
        previous_u = u / size
        axes[i] = previous_u, np.cross(normal, previous_u)

    states = []
    for ray in neighbors:
        neighbor_curve = curve(ray)
        t_max = float(ray["path_km"][-1])
        t = s * (t_max / full_length)
        for _ in range(7):
            distance = np.sum((neighbor_curve(t) - positions) * normals, axis=1)
            if np.max(abs(distance)) <= 2e-10:
                break
            slope = np.sum(neighbor_curve(t, 1) * normals, axis=1)
            if np.min(slope) <= 0.3:
                raise ValueError("phase lift failed to locate a forward neighbor intersection")
            t = np.clip(t - distance / slope, 0.0, t_max)
        else:
            raise ValueError("phase lift neighbor missed a reference section")
        wavevectors = CubicSpline(ray["path_km"], ray["wavevector_ecef_rad_km"])(t)
        q = np.einsum("nij,nj->ni", axes, neighbor_curve(t) - positions)
        p = np.einsum("nij,nj->ni", axes, wavevectors)
        states.append(np.column_stack((q, p)))
    states = np.asarray(states)
    derivatives = (states[1::2] - states[::2]) / np.diag(widths)[:, None, None]
    maps = np.moveaxis(derivatives, 0, -1)
    return matrix_in_metres(np.concatenate(([np.eye(4)], maps, [final_matrix_km])))


def lift_from_path(matrix_path, curvature_rad_m2=_PROBE_Z):
    """Continue arg det(A+B Z) from identity along sampled ray maps."""
    path = np.asarray(matrix_path, dtype=float)
    if (
        path.ndim != 3 or path.shape[1:] != (4, 4) or len(path) < 2
        or not np.all(np.isfinite(path)) or not np.allclose(path[0], np.eye(4), atol=1e-12)
    ):
        raise ValueError("canonical map sequence must start at identity")
    z = _curvature(curvature_rad_m2)
    q = path[:, :2, :2] + path[:, :2, 2:] @ z
    if np.min(np.linalg.svd(q, compute_uv=False)) < 1e-11:
        raise ValueError("singular sampled Gaussian wavefront map")
    angles = np.unwrap(np.angle(np.linalg.det(q)))
    if np.max(np.abs(np.diff(angles))) >= np.pi / 2.0:
        raise ValueError("refine the path sampling to track the Gaussian determinant through focus")
    return MetaplecticLift(z, float(angles[-1]))


def _phase_for(matrix, z, lift):
    a, b = matrix[:2, :2], matrix[:2, 2:]
    q0 = a + b @ lift.curvature_rad_m2
    q1 = a + b @ z
    # On the straight path in the Siegel upper half-space, each eigenvalue
    # of Q0^-1 Q1 is connected by a straight segment from 1 that misses zero.
    ratios = np.linalg.eigvals(np.linalg.solve(q0, q1))
    phase = lift.determinant_phase_rad + np.angle(ratios).sum()
    return np.log(abs(np.linalg.det(q1))) + 1j * phase


@dataclass
class RayMap:
    """Paraxial map about a physical ray, with finite-angle carrier coordinates.

    Supply a MetaplecticLift, a lifted phase at the 2 km probe curvature, or a
    sampled matrix path. An omitted lift uses the principal phase at the probe
    and is appropriate only when its determinant has no full winding.
    """
    matrix: np.ndarray
    q_in_m: np.ndarray
    p_in_rad_m: np.ndarray
    q_out_m: np.ndarray
    p_out_rad_m: np.ndarray
    action_rad: float
    absorption_dB: float = 0.0
    lift: MetaplecticLift | float | np.ndarray | None = None
    mode_factor: complex = 1.0

    def __post_init__(self):
        self.matrix, self.symplectic_defect = symplectic_matrix(self.matrix)
        for name in ("q_in_m", "p_in_rad_m", "q_out_m", "p_out_rad_m"):
            setattr(self, name, _vector(getattr(self, name)))
        if (
            not np.isfinite(self.action_rad) or not np.isfinite(self.absorption_dB)
            or self.absorption_dB < -1e-12 or not np.isfinite(self.mode_factor)
        ):
            raise ValueError("invalid central action, absorption or modal factor")
        self.phase_lift_is_tracked = self.lift is not None
        if isinstance(self.lift, MetaplecticLift):
            pass
        elif self.lift is None:
            q = self.matrix[:2, :2] + self.matrix[:2, 2:] @ _PROBE_Z
            self.lift = MetaplecticLift(_PROBE_Z, np.angle(np.linalg.det(q)))
        elif np.ndim(self.lift) == 0:
            self.lift = MetaplecticLift(_PROBE_Z, float(self.lift))
        else:
            path = np.asarray(self.lift, dtype=float).copy()
            if not np.allclose(path[-1], self.matrix, atol=1e-7, rtol=1e-3):
                last = symplectic_matrix(path[-1])[0]
                if not np.allclose(last, self.matrix, atol=1e-8, rtol=1e-6):
                    raise ValueError("lift path ends at a different canonical map")
            path[-1] = self.matrix
            self.lift = lift_from_path(path)
        # Snap a raw finite-difference lift to the projected map's determinant.
        q = self.matrix[:2, :2] + self.matrix[:2, 2:] @ self.lift.curvature_rad_m2
        angle = np.angle(np.linalg.det(q))
        turn = round((self.lift.determinant_phase_rad - angle) / (2.0 * np.pi))
        self.lift = MetaplecticLift(self.lift.curvature_rad_m2, angle + 2.0 * np.pi * turn)

    @property
    def gain(self):
        return self.mode_factor * 10.0**(-max(0.0, self.absorption_dB) / 20.0)

    def forward(self, beam):
        a, b, c, d = _matrix_blocks(self.matrix)
        z = beam.curvature_rad_m2
        q = a + b @ z
        new_z = np.linalg.solve(q.T, (c + d @ z).T).T
        x = beam.center_m - self.q_in_m
        p = beam.tangent_rad_m - self.p_in_rad_m
        new_x, new_p = (self.matrix @ np.r_[x, p]).reshape(2, 2)
        # Translation of the envelope carries a Weyl phase for a general beam center.
        phase = (
            self.action_rad - self.p_in_rad_m @ x + self.p_out_rad_m @ new_x
            + 0.5 * (new_p @ new_x - p @ x)
        )
        amplitude = beam.amplitude_sqrtW_m * self.gain * np.exp(
            1j * phase - 0.5 * _phase_for(self.matrix, z, self.lift)
        )
        return Gaussian(
            self.q_out_m + new_x, self.p_out_rad_m + new_p, new_z, amplitude,
        )

    def receiver_kernel(self, receiver):
        """Adjoint pullback of the fixed RX template, including forward path loss."""
        z = self.lift.curvature_rad_m2
        a, b, c, d = _matrix_blocks(self.matrix)
        probe_z_out = _curvature(np.linalg.solve((a + b @ z).T, (c + d @ z).T).T)
        inverse_lift = MetaplecticLift(probe_z_out, -self.lift.determinant_phase_rad)
        adjoint = RayMap(
            -_J @ self.matrix.T @ _J,
            self.q_out_m, self.p_out_rad_m, self.q_in_m, self.p_in_rad_m,
            -self.action_rad, self.absorption_dB, inverse_lift,
            complex(self.mode_factor).conjugate(),
        )
        return ReceiverKernel(adjoint.forward(receiver))

    def forward_sampled(self, u_m, v_m, field, output_uv_m, *,
                        input_carrier=(0.0, 0.0), output_carrier=(0.0, 0.0),
                        block=512):
        """Propagate arbitrary sampled fields using the Collins integral.

        Use Gaussian .forward for direct propagation at a singular B plane.
        Here both the field envelope and chirp must be resolved on the supplied
        input grid. The output is the envelope in output_carrier.
        """
        u, v, field = _regular_grid(u_m, v_m, field)
        a, b, _, d = _matrix_blocks(self.matrix)
        if np.linalg.cond(b) > 1e8 or np.linalg.norm(b, ord=2) < 1e-12:
            raise ValueError("arbitrary wavefront propagation needs a regular B block")
        inverse_b = np.linalg.inv(b)
        x_chirp = inverse_b @ a
        y_chirp = d @ inverse_b
        x_u, x_v = u - self.q_in_m[0], v - self.q_in_m[1]
        x = np.stack(np.meshgrid(x_u, x_v, indexing="ij"), axis=-1)
        input_carrier = _vector(input_carrier)
        chirped = field * np.exp(1j * (
            0.5 * np.einsum("...i,ij,...j->...", x, x_chirp, x)
            + x @ (input_carrier - self.p_in_rad_m) + input_carrier @ self.q_in_m
        ))
        shape = np.shape(output_uv_m)
        if not shape or shape[-1] != 2 or block <= 0:
            raise ValueError("output coordinates must have shape (..., 2), and block must be positive")
        y = np.asarray(output_uv_m, dtype=float).reshape(-1, 2) - self.q_out_m
        k = y @ inverse_b.T
        nyquist = np.pi / np.array([u[1] - u[0], v[1] - v[0]])
        if not np.all(np.isfinite(y)) or np.any(abs(k) >= nyquist):
            raise ValueError("requested spatial sample exceeds sampled Collins bandwidth")
        area = (u[1] - u[0]) * (v[1] - v[0])
        result = np.empty(len(y), dtype=complex)
        z = self.lift.curvature_rad_m2
        integral = 2.0 * np.pi / _positive_root(-1j * (z + x_chirp))
        prefactor = area * self.gain * np.exp(
            1j * self.action_rad - 0.5 * _phase_for(self.matrix, z, self.lift)
        ) / integral
        output_carrier = _vector(output_carrier)
        for start in range(0, len(y), block):
            section = slice(start, start + block)
            k_u, k_v = k[section].T
            ph_u = np.exp(-1j * np.outer(k_u, x_u))
            ph_v = np.exp(-1j * np.outer(k_v, x_v))
            yy = y[section]
            phase = (
                0.5 * np.einsum("ni,ij,nj->n", yy, y_chirp, yy)
                + yy @ (self.p_out_rad_m - output_carrier) - output_carrier @ self.q_out_m
            )
            result[section] = prefactor * np.sum((ph_u @ chirped) * ph_v, axis=-1) * np.exp(1j * phase)
        return result.reshape(shape[:-1])


def _positive_root(matrix):
    eig = np.linalg.eigvals(matrix)
    if np.min(eig.real) <= 0.0:
        raise ValueError("Gaussian integral does not have strictly positive real curvature")
    return np.exp(0.5 * np.log(eig).sum())


def gaussian_overlap(template, beam):
    """Exact integral of conj(template) times beam on the same plane."""
    displacement = beam.center_m - template.center_m
    z1 = beam.curvature_rad_m2
    z2 = template.curvature_rad_m2.conj()
    matrix = -1j * (z1 - z2)
    linear = 1j * (beam.tangent_rad_m - template.tangent_rad_m - z1 @ displacement)
    constant = 1j * (0.5 * displacement @ z1 @ displacement - beam.tangent_rad_m @ displacement)
    amplitude = beam.amplitude_sqrtW_m * complex(template.amplitude_sqrtW_m).conjugate()
    return amplitude * 2.0 * np.pi / _positive_root(matrix) * np.exp(
        constant + 0.5 * linear @ np.linalg.solve(matrix, linear)
    )


@dataclass(frozen=True)
class ReceiverKernel:
    template_on_exit: Gaussian

    def sample(self, uv_m, carrier_rad_m=(0.0, 0.0)):
        """Bilinear kernel K(q) such that H = integral K(q) * E_env(q) dq."""
        return self.template_on_exit.sample(uv_m, carrier_rad_m).conj()

    def overlap(self, beam):
        return gaussian_overlap(self.template_on_exit, beam)

    def project(self, uv_m, field, area_m2, carrier_rad_m=(0.0, 0.0)):
        kernel = self.sample(uv_m, carrier_rad_m)
        area = np.asarray(area_m2, dtype=float)
        if (
            np.shape(field) != kernel.shape or not np.all(np.isfinite(field))
            or np.any(area <= 0.0) or not np.all(np.isfinite(area))
        ):
            raise ValueError("field and integration grid must match with positive weights")
        return np.sum(kernel * field * area)

    def spectral_contributions(self, u_m, v_m, field, carrier_rad_m=(0.0, 0.0)):
        """Return tangential wavevector axes and complex RX contributions per bin."""
        u, v, field = _regular_grid(u_m, v_m, field)
        uv = np.stack(np.meshgrid(u, v, indexing="ij"), axis=-1)
        carrier = _vector(carrier_rad_m)
        aperture = self.template_on_exit.sample(uv, carrier)
        du, dv = u[1] - u[0], v[1] - v[0]
        weights = du * dv * fft2(aperture, norm="ortho").conj() * fft2(field, norm="ortho")
        return (
            carrier[0] + 2.0 * np.pi * fftshift(fftfreq(len(u), d=du)),
            carrier[1] + 2.0 * np.pi * fftshift(fftfreq(len(v), d=dv)),
            fftshift(weights),
        )


def _regular_grid(u_m, v_m, field):
    u, v = np.asarray(u_m, dtype=float), np.asarray(v_m, dtype=float)
    data = np.asarray(field, dtype=complex)
    for axis in (u, v):
        if axis.ndim != 1 or len(axis) < 3 or not np.all(np.isfinite(axis)):
            raise ValueError("sampled optics requires regular increasing rectangular axes")
        delta = np.diff(axis)
        if delta[0] <= 0.0 or not np.allclose(delta, delta[0], rtol=1e-9, atol=1e-10):
            raise ValueError("sampled optics requires regular increasing rectangular axes")
    if data.shape != (len(u), len(v)) or not np.all(np.isfinite(data)):
        raise ValueError("invalid complex plane field")
    return u, v, data


def wave_normal_peak(u_m, v_m, field, carrier_rad_m=(0.0, 0.0), *,
                     apodization=None, pad=4):
    """Peak tangential wavevector of the receive-plane field's angular spectrum.

    Power density is per d(k_u) d(k_v). The carrier is added back after
    estimation. Supply the same real-valued, dimensionless
    apodization to compare finite RX surfaces. The magnetoionic normal root
    and geographic arrival angles should be evaluated with the ray medium.
    """
    u, v, field = _regular_grid(u_m, v_m, field)
    if apodization is not None:
        field = field * np.asarray(apodization, dtype=float)
    if not np.all(np.isfinite(field)) or np.linalg.norm(field) <= 1e-30 or pad < 1:
        raise ValueError("undefined receive angular spectrum")
    sampling = np.array([u[1] - u[0], v[1] - v[0]])
    shape = tuple(next_fast_len(int(pad * n)) for n in field.shape)
    spectrum = fftshift(abs(fft2(field, s=shape))**2)
    peak = np.array(np.unravel_index(np.argmax(spectrum), shape))
    if np.any(peak <= 0) or np.any(peak >= np.array(shape) - 1):
        raise ValueError("receive angular peak is at the transverse Nyquist edge")
    i, j = peak
    uv = np.array([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)])
    x, y = uv.T
    fit = np.column_stack((np.ones(9), x, y, x*x/2.0, x*y, y*y/2.0))
    region = np.log(np.maximum(spectrum[i-1:i+2, j-1:j+2], np.finfo(float).tiny))
    _, gx, gy, hxx, hxy, hyy = np.linalg.lstsq(fit, region.ravel(), rcond=None)[0]
    hessian = np.array([[hxx, hxy], [hxy, hyy]])
    offset = np.zeros(2)
    if np.max(np.linalg.eigvalsh(hessian)) < 0.0:
        candidate = np.linalg.solve(hessian, -np.array([gx, gy]))
        if np.max(abs(candidate)) <= 1.0:
            offset = candidate
    pitch = 2.0 * np.pi / (np.asarray(shape) * sampling)
    return {
        "tangent_rad_m": _vector(carrier_rad_m) + pitch * (peak + offset - np.array(shape)//2),
        "fft_bin_rad_m": pitch,
        "sampled_extent_rad_m": np.pi / sampling,
        "peak_spectral_density": float(spectrum[i, j] * (np.prod(sampling) / (2.0 * np.pi))**2),
    }

