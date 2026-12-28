"""Independent 3-D frequency-domain Yee reference for a 10 MHz scatterer.

Run from code/ with python -m ray_wave_oneway.mhz10.check_wave_yee.
All coordinates are metres in a right-handed (u,v,s) frame. The phasor
convention is exp(-i*omega*t). H samples are stored as eta_0 H.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import time

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import fft
from scipy.constants import c, epsilon_0, mu_0
from scipy.ndimage import map_coordinates, spline_filter
from scipy.optimize import root
from scipy.sparse.linalg import LinearOperator, bicgstab, gmres

FREQUENCY_HZ = 10.0e6
DENSITY = 1.0e11
DENSITY_INCREMENT = 5.0e9
NU_S = 300.0
PLASMA_COEFFICIENT = 80.61638587963631
MAGNETIC_FIELD_T = np.array([34.0, -8.0, 15.0]) * 1.0e-6
SCALES_M = np.array([18.0, 11.0, 7.0])
BOX_HALF_M = np.array([60.0, 42.0, 42.0])
PROBE_M = np.array([[60., 0., 0.], [-60., 0., 0.], [0., 42., 0.], [0., -42., 0.],
                    [0., 0., 42.], [0., 0., -42.], [24., 15., 32.], [-25., 14., -32.]])
ETA0 = np.sqrt(mu_0 / epsilon_0)
FACTORS = ((1, 2), (2, 0), (0, 1))


def susceptibility(omega, density, collision, field):
    """Solve the driven electron momentum equation in the laboratory frame."""
    gyro = 2.0 * np.pi * 27_992_489_872.333 * np.asarray(field)
    gx, gy, gz = gyro
    cross = np.array([[0., -gz, gy], [gz, 0., -gx], [-gy, gx, 0.]])
    momentum = (collision - 1j * omega) * np.eye(3) - cross
    plasma2 = (2.0 * np.pi) ** 2 * PLASMA_COEFFICIENT * density
    return 1j * plasma2 / omega * np.linalg.inv(momentum)


def wave(epsilon, k0, h=0.0):
    """Forward O eigenmode along +s including the Yee grid dispersion."""
    cross = np.outer(epsilon[:2, 2], epsilon[2, :2]) / epsilon[2, 2]

    def pair(k_s):
        if h > 0.0:
            theta = 0.5 * h * k_s
            p = (9.0 * np.cos(theta) - np.cos(3.0 * theta)) / 8.0
            gamma = (9.0 * np.sin(theta) - np.sin(3.0 * theta) / 3.0) / (4.0 * h)
        else:
            p, gamma = 1.0, k_s
        eigenvalues, vectors = np.linalg.eig(epsilon[:2, :2] - p ** 2 * cross)
        mode = np.argmax(eigenvalues.real)
        longitudinal = -p * (epsilon[2, :2] @ vectors[:, mode]) / epsilon[2, 2]
        field = np.r_[vectors[:, mode], longitudinal]
        return eigenvalues[mode], field, gamma

    expected = k0 * np.sqrt(pair(k0)[0]) if h == 0 else wave(epsilon, k0)[0]
    if h > 0.0:
        def mismatch(value):
            neff2, _, gamma = pair(complex(*value))
            error = (gamma / k0) ** 2 - neff2
            return [error.real, error.imag]

        result = root(mismatch, [expected.real, expected.imag], tol=1.0e-12)
        if np.linalg.norm(mismatch(result.x)) > 1.0e-11:
            raise RuntimeError("Digital O-wave dispersion root did not converge")
        k_s = complex(*result.x)
    else:
        k_s = expected
    _, electric, gamma = pair(k_s)
    electric *= np.exp(-1j * np.angle(electric[0])) / np.linalg.norm(electric)
    magnetic = np.cross([0., 0., gamma / k0], electric)
    return k_s, electric, magnetic


def sigma_profile(coordinate, edge, thickness, strength):
    scaled = np.maximum(0.0, (np.abs(coordinate) - edge) / thickness)
    return 1.0 / (1.0 + 1j * strength * scaled ** 4)


class Yee:
    """Fourth-order staggered curl equations with stretched PML coordinates."""

    def __init__(self, h, pml, strength, shift):
        self.h = h
        self.omega = 2.0 * np.pi * FREQUENCY_HZ
        self.k0 = self.omega / c
        self.chi = susceptibility(self.omega, DENSITY, NU_S, MAGNETIC_FIELD_T)
        self.epsilon = np.eye(3) + self.chi
        self.k_s, self.electric, self.magnetic = wave(self.epsilon, self.k0, h)
        inside = BOX_HALF_M + 9.0
        self.shape = tuple(2 * fft.next_fast_len(int(np.ceil((limit + pml) / h)))
                           for limit in inside)
        self.axes = [h * (np.arange(n) - n // 2) for n in self.shape]
        self.origin = np.array([a[0] for a in self.axes])
        self.e_offsets = 0.5 * np.eye(3)
        self.h_offsets = 0.5 - self.e_offsets
        epsilon_pc = np.trace(self.epsilon) / 3.0 + 1j * shift
        self.k02_pc = self.k0 ** 2 * epsilon_pc
        self.stretch = {
            forward: [self.as_axis(sigma_profile(
                a + 0.5 * h * forward, inside[axis], pml, strength), axis)
                for axis, a in enumerate(self.axes)]
            for forward in (False, True)}
        self.q = []
        self.basis = []
        self.basis_inverse = []
        self.basis_condition = []
        for axis, n in enumerate(self.shape):
            grid = np.eye(n)
            grad = ((9.0 / 8.0) * (np.roll(grid, -1, axis=0) - grid)
                    - (np.roll(grid, -2, axis=0) - np.roll(grid, 1, axis=0)) / 24.0) / h
            grad_e = self.stretch[True][axis].ravel()[:, None] * grad
            grad_c = -self.stretch[False][axis].ravel()[:, None] * grad.T
            eigval, center = np.linalg.eig(grad_c @ grad_e)
            zero = np.argmin(np.abs(eigval))
            q = np.sqrt(-eigval)
            q[zero] = 1.0
            edge = (grad_e @ center) / (1j * q)
            center[:, zero] = edge[:, zero] = 1.0 / np.sqrt(n)
            q[zero] = 0.0
            edge /= np.linalg.norm(edge, axis=0)
            # Preserve the same derivative eigenvalues on both staggered grids.
            nonzero = q != 0.0
            center[:, nonzero] = (grad_c @ edge[:, nonzero]) / (1j * q[nonzero])
            self.q.append(self.as_axis(q, axis))
            self.basis.append((center, edge))
            self.basis_inverse.append((np.linalg.inv(center), np.linalg.inv(edge)))
            self.basis_condition.append(max(np.linalg.cond(center), np.linalg.cond(edge)))
        self.inverse_helmholtz = 1.0 / (sum(q ** 2 for q in self.q) - self.k02_pc)
        self.ratio_cell = self.profile(np.zeros(3)) * DENSITY_INCREMENT / DENSITY
        self.ratio_edge = [self.profile(offset) * DENSITY_INCREMENT / DENSITY
                           for offset in self.e_offsets]
        self.offdiag_chi = self.chi - np.diag(np.diag(self.chi))
        self.count = 3 * int(np.prod(self.shape))

    @staticmethod
    def as_axis(values, axis):
        shape = [1, 1, 1]
        shape[axis] = -1
        return values.reshape(shape)

    def profile(self, offset):
        return np.exp(-sum(self.as_axis(((a + self.h * shift) / scale) ** 2, axis)
                           for axis, (a, shift, scale) in enumerate(
                               zip(self.axes, offset, SCALES_M))))

    def incident(self):
        return np.stack([np.broadcast_to(
            value * self.as_axis(np.exp(1j * self.k_s *
                                       (self.axes[2] + self.h * offset[2])), 2),
            self.shape) for value, offset in zip(self.electric, self.e_offsets)])

    def deriv(self, values, axis, forward):
        result = np.roll(values, -1, axis=axis) - values if forward else (
            values - np.roll(values, 1, axis=axis))
        result *= 9.0 / 8.0
        lo, hi = (1, -2) if forward else (2, -1)
        result -= (np.roll(values, hi, axis=axis) - np.roll(values, lo, axis=axis)) / 24.0
        result *= self.stretch[forward][axis] / self.h
        return result

    def curl(self, field, forward):
        out = np.empty_like(field)
        for axis, (i, j) in enumerate(FACTORS):
            out[axis] = self.deriv(field[j], i, forward) - self.deriv(field[i], j, forward)
        return out

    @staticmethod
    def midpoint(values, dim, to_edge):
        sign = -1 if to_edge else 1
        near = values + np.roll(values, sign, axis=dim)
        far = np.roll(values, -sign, axis=dim) + np.roll(values, 2 * sign, axis=dim)
        return (9.0 * near - far) / 16.0

    def mass(self, field, delta_only=False):
        ratio_cell = self.ratio_cell if delta_only else 1.0 + self.ratio_cell
        centers = [self.midpoint(field[axis], axis, False) for axis in range(3)]
        result = np.empty_like(field)
        for axis, (i, j) in enumerate(FACTORS):
            offdiag = self.offdiag_chi[axis, i] * centers[i]
            offdiag += self.offdiag_chi[axis, j] * centers[j]
            offdiag *= ratio_cell
            diag = self.chi[axis, axis] * self.ratio_edge[axis]
            if not delta_only:
                diag += self.epsilon[axis, axis]
            result[axis] = diag * field[axis] + self.midpoint(offdiag, axis, True)
        return result

    def apply(self, field_flat):
        field = field_flat.reshape((3, *self.shape))
        curlcurl = self.curl(self.curl(field, True), False)
        curlcurl -= self.k0 ** 2 * self.mass(field)
        return curlcurl.ravel()

    def precondition(self, rhs_flat):
        rhs = rhs_flat.reshape((3, *self.shape))
        values = self.transform(rhs, inverse=True)
        longitudinal = sum(self.q[axis] * values[axis] for axis in range(3))
        longitudinal /= self.k02_pc
        for axis in range(3):
            values[axis] -= self.q[axis] * longitudinal
            values[axis] *= self.inverse_helmholtz
        return self.transform(values, inverse=False).ravel()

    def transform(self, field, inverse):
        out = np.empty_like(field)
        matrices = self.basis_inverse if inverse else self.basis
        for component, vector in enumerate(field):
            for dimension, basis in enumerate(matrices):
                right = np.moveaxis(vector, dimension, 0)
                left = basis[int(dimension == component)]
                temp = left @ right.reshape(left.shape[0], -1)
                vector = np.moveaxis(temp.reshape(right.shape), 0, dimension)
            out[component] = vector
        return out

    def solve(self, tol, solver, maxiter):
        apply = LinearOperator((self.count, self.count), matvec=self.apply, dtype="complex128")
        pc = LinearOperator((self.count, self.count), matvec=self.precondition, dtype="complex128")
        rhs = (self.k0 ** 2 * self.mass(self.incident(), delta_only=True)).ravel()
        history = []
        start = time.perf_counter()
        norm_rhs = np.linalg.norm(rhs)
        print(f"shape={self.shape} dofs={self.count} norm_rhs={norm_rhs:.5g}", flush=True)

        def save_iteration(value):
            history.append(value if np.ndim(value) == 0 else
                           np.linalg.norm(apply @ value - rhs) / norm_rhs)
            if len(history) % 20 == 0:
                print(f"iter={len(history)} residual={history[-1]:.3g} t={time.perf_counter()-start:.0f}s",
                      flush=True)

        if solver == "bicgstab":
            result, info = bicgstab(apply, rhs, M=pc, rtol=tol, atol=0.0,
                                    callback=save_iteration, maxiter=maxiter)
        else:
            result, info = gmres(apply, rhs, M=pc, rtol=tol, atol=0.0, restart=32,
                                 callback=save_iteration, callback_type="legacy",
                                 maxiter=maxiter)
        residual = np.linalg.norm(apply @ result - rhs) / norm_rhs
        print(f"status={info} iterations={len(history)} true_relative_residual={residual:.4g}",
              flush=True)
        if info != 0 or residual > 2.0 * tol:
            raise RuntimeError("Krylov iteration did not meet the residual target")
        electric = result.reshape((3, *self.shape))
        hscaled = self.curl(electric, True) / (1j * self.k0)
        return electric, hscaled, history, residual

    def interpolator(self, field, shifts):
        real = [spline_filter(f.real, order=5) for f in field]
        imag = [spline_filter(f.imag, order=5) for f in field]

        def evaluate(points):
            coord = (np.asarray(points) - self.origin) / self.h
            return np.column_stack(
                [map_coordinates(a, (coord - shift).T, order=5, prefilter=False)
                 + 1j * map_coordinates(b, (coord - shift).T, order=5, prefilter=False)
                 for a, b, shift in zip(real, imag, shifts)])

        return evaluate


def complex_pairs(values):
    v = np.asarray(values)
    return np.stack((v.real, v.imag), axis=-1).tolist()


def quadrature(box_half, order, face=None):
    nodes, w = leggauss(order)
    x, weight = [], []
    for i, half in enumerate(box_half):
        if face is not None and i == face[0]:
            x.append(np.array([face[1] * half]))
            weight.append(np.array([1.0]))
        else:
            x.append(nodes * half)
            weight.append(w * half)
    coord = np.moveaxis(np.array(np.meshgrid(*x, indexing="ij")), 0, -1).reshape(-1, 3)
    integrator = np.prod(np.array(np.meshgrid(*weight, indexing="ij")), axis=0).ravel()
    return coord, integrator


def evaluate(yee, e_s, h_s, order, half):
    k_s, e_i, h_i = yee.k_s, yee.electric, yee.magnetic
    res = []
    maps = {}
    for axis, sign in itertools.product(range(3), (1, -1)):
        coords, weights = quadrature(half, order, face=(axis, sign))
        electric, magnetic = e_s(coords), h_s(coords)
        carrier = np.exp(1j * k_s * coords[:, 2:3])
        e_inc, h_inc = carrier * e_i, carrier * h_i
        sn = np.cross(electric, magnetic.conj())[:, axis] * sign
        interference = (
            np.cross(e_inc, magnetic.conj())[:, axis] +
            np.cross(electric, h_inc.conj())[:, axis]) * sign
        label = "uvs"[axis] + ("+" if sign == 1 else "-")
        normal_flux = sn.real * 0.5 / ETA0
        res.append(dict(face=label,
                        net_scattered_W=float(weights @ normal_flux),
                        positive_scattered_W=float(weights @ np.maximum(normal_flux, 0.0)),
                        net_interference_W=float(weights @ interference.real * 0.5 / ETA0)))
        maps[f"coords_{label}"] = coords
        maps[f"E_{label}"] = electric
        maps[f"eta0H_{label}"] = magnetic
        maps[f"quadrature_{label}"] = weights

    coords, weights = quadrature(half, order)
    electric = e_s(coords)
    incident = np.exp(1j * k_s * coords[:, 2:3]) * e_i
    total = electric + incident
    ratio = (DENSITY_INCREMENT / DENSITY
             * np.exp(-np.sum((coords / SCALES_M) ** 2, axis=1)))
    sc_rhs = np.einsum("ij,nj->ni", yee.chi, total) * ratio[:, None]
    scale = 0.5 * yee.omega * epsilon_0

    def ivol(left, tensor_right):
        return float(scale * weights @ np.einsum("ni,ni->n", left.conj(), tensor_right).imag)

    scatter_loss = ivol(electric, electric @ yee.epsilon.T)
    scatter_source = -ivol(electric, sc_rhs)
    total_loss_difference = (
        scatter_loss + ivol(total, sc_rhs)
        + ivol(incident, electric @ yee.epsilon.T)
        + ivol(electric, incident @ yee.epsilon.T))
    scatter_out = sum(row["net_scattered_W"] for row in res)
    interference_out = sum(row["net_interference_W"] for row in res)
    budget = dict(scattered_net_flux_W=scatter_out, interference_net_flux_W=interference_out,
                  scattered_volume_loss_W=scatter_loss, equivalent_source_input_W=scatter_source,
                  change_in_volume_loss_W=total_loss_difference,
                  scattered_residual_W=scatter_source - scatter_out - scatter_loss,
                  total_increment_residual_W=scatter_out + interference_out + total_loss_difference)
    return res, budget, maps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=float, default=5.0)
    parser.add_argument("--pml", type=float, default=42.0)
    parser.add_argument("--pml-max", type=float, default=4.0)
    parser.add_argument("--shift", type=float, default=0.015)
    parser.add_argument("--tol", type=float, default=1.0e-9)
    parser.add_argument("--maxiter", type=int, default=400)
    parser.add_argument("--order", type=int, default=36)
    parser.add_argument("--solver", choices=("bicgstab", "gmres"), default="bicgstab")
    parser.add_argument("--box-pad", type=float, default=0.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.step, args.pml, args.pml_max, args.shift, args.tol) <= 0.0:
        parser.error("positive step, PML, solver shift and tolerance required")
    if abs(args.box_pad) >= 5.0:
        parser.error("observation box padding must remain within the free interior")
    started = time.perf_counter()
    yee = Yee(args.step, args.pml, args.pml_max, args.shift)
    ed, hd, history, residual = yee.solve(args.tol, args.solver, args.maxiter)
    e_s = yee.interpolator(ed, yee.e_offsets)
    h_s = yee.interpolator(hd, yee.h_offsets)
    del ed, hd
    half = BOX_HALF_M + args.box_pad
    faces, budget, maps = evaluate(yee, e_s, h_s, args.order, half)
    probes_e, probes_h = e_s(PROBE_M), h_s(PROBE_M)
    continuous_k, continuous_e, continuous_h = wave(yee.epsilon, yee.k0)
    payload = {
        "frequency_Hz": FREQUENCY_HZ, "omega_rad_s": yee.omega,
        "Ne_m3": DENSITY, "delta_Ne_peak_m3": DENSITY_INCREMENT, "collision_s": NU_S,
        "B_uvs_T": MAGNETIC_FIELD_T.tolist(), "Gaussian_one_over_e_scales_uvs_m": SCALES_M.tolist(),
        "time_convention": "exp(-i*omega*t)", "sampled_H_convention": "eta0 * H",
        "plasma_coefficient": PLASMA_COEFFICIENT, "epsilon_background": complex_pairs(yee.epsilon),
        "eta0_Ohm": ETA0, "incident_ks_rad_m": complex_pairs(continuous_k),
        "incident_E0_V_m": complex_pairs(continuous_e), "incident_eta0H0_V_m": complex_pairs(continuous_h),
        "numerical_incident_ks_rad_m": complex_pairs(yee.k_s),
        "numerical_incident_E0_V_m": complex_pairs(yee.electric),
        "numerical_incident_eta0H0_V_m": complex_pairs(yee.magnetic),
        "probe_coords_uvs_m": PROBE_M.tolist(), "probe_delta_E_V_m": complex_pairs(probes_e),
        "probe_eta0_delta_H_V_m": complex_pairs(probes_h),
        "box_halfwidth_uvs_m": half.tolist(), "step_m": args.step,
        "pml_nominal_thickness_m": args.pml, "pml_max_scale": args.pml_max,
        "shape_uvs": yee.shape, "krylov_solver": args.solver, "krylov_iterations": len(history),
        "preconditioner_axis_basis_condition": yee.basis_condition,
        "relative_residual": residual, "quadrature_order": args.order,
        "faces": faces, "budget": budget, "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n",
                                                encoding="utf-8")
    np.savez_compressed(args.output.with_suffix(".npz"), **maps)
    print(json.dumps(budget, indent=2), flush=True)


if __name__ == "__main__":
    main()
