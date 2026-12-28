"""First-order ray-bundle absorption for a flux-normalized Gaussian."""
from __future__ import annotations

import numpy as np

from .beam_optics import Gaussian


_DB_TO_FIELD = np.log(10.0) / 20.0
_KM_TO_M_CANONICAL = np.array([1e3, 1e3, 1e-3, 1e-3])


def _reference(beam, q_ref_m, p_ref_rad_m):
    q, p = np.asarray(q_ref_m, dtype=float), np.asarray(p_ref_rad_m, dtype=float)
    if q.shape != (2,) or p.shape != (2,) or not np.isfinite([q, p]).all():
        raise ValueError("the reference must contain two finite plane coordinates and momenta")
    return np.r_[beam.center_m - q, beam.tangent_rad_m - p]


def _gradient(gradient_dB):
    gradient = np.asarray(gradient_dB, dtype=float)
    if gradient.shape != (4,) or not np.all(np.isfinite(gradient)):
        raise ValueError("absorption gradient must be finite in (m, m, rad/m, rad/m)")
    return gradient


def attenuate_gaussian(beam, gradient_dB, q_ref_m, p_ref_rad_m):
    """Apply the Weyl exponential of a linear power-loss correction.

    The gradient is taken at the input canonical point of the propagation
    segment. The segment's central loss is already included in RayMap.
    This operator is its own adjoint, so it also acts on U^* g_RX.
    """
    mean = _reference(beam, q_ref_m, p_ref_rad_m)
    b = -_DB_TO_FIELD * _gradient(gradient_dB)
    b_q, b_p = b.reshape(2, 2)
    z = beam.curvature_rad_m2
    # Symmetric placement of the position factor gives a self-adjoint operator.
    linear = b_q + z @ b_p
    constant = b @ mean - 0.5j * (b_p @ z @ b_p + b_q @ b_p)
    shift = np.linalg.solve(z.imag, linear.real)
    phase = constant + (linear + 1j * beam.tangent_rad_m) @ shift + 0.5j * shift @ z @ shift
    return Gaussian(
        beam.center_m + shift,
        beam.tangent_rad_m + z.real @ shift + linear.imag,
        z,
        beam.amplitude_sqrtW_m * np.exp(phase),
    )


def bundle_absorption_taylor(center):
    """Return the SI-canonical gradient and diagonal Hessian from eight neighbors."""
    offsets = np.asarray(center["beam_initial_offsets"]) * _KM_TO_M_CANONICAL
    if offsets.shape != (8, 4):
        raise ValueError("Taylor estimate requires eight axial ray offsets")
    minus, plus = offsets[::2], offsets[1::2]
    steps = np.diag(plus)
    if (
        not np.isfinite(offsets).all() or np.min(steps) <= 0.0
        or not np.allclose(plus, np.diag(steps)) or not np.allclose(minus, -plus)
    ):
        raise ValueError("expected opposite axial displacements about the central ray")
    loss_ref = center["absorption_dB"][-1]
    losses = np.asarray([ray["absorption_dB"][-1] for ray in center["beam_neighbors"]])
    if losses.shape != (8,) or not np.isfinite(np.r_[loss_ref, losses]).all():
        raise ValueError("a finite terminal loss is required for every bundle ray")
    loss_minus, loss_plus = losses[::2], losses[1::2]
    gradient = (loss_plus - loss_minus) / (2.0 * steps)
    hessian_diag = ((loss_plus - loss_ref) + (loss_minus - loss_ref)) / (steps * steps)
    return gradient, hessian_diag


def beam_absorption_variation(beam, gradient_dB, q_ref_m, p_ref_rad_m, hessian_dB=None):
    """Estimate the spread of the loss correction over the Gaussian's Wigner density.

    An axial Hessian is supplied as four diagonal entries. A full Hessian
    also accepts mixed derivatives from additional displaced rays.
    """
    mean = _reference(beam, q_ref_m, p_ref_rad_m)
    gradient = _gradient(gradient_dB)
    z = beam.curvature_rad_m2
    q_var = 0.5 * np.linalg.inv(z.imag)
    qp_cov = q_var @ z.real
    p_var = z.real @ qp_cov + 0.5 * z.imag
    covariance = np.block([[q_var, qp_cov], [qp_cov.T, p_var]])
    variation = dict(
        linear_mean_dB=float(gradient @ mean),
        linear_std_dB=float(np.sqrt(max(0.0, gradient @ covariance @ gradient))),
    )
    if hessian_dB is not None:
        h = np.asarray(hessian_dB, dtype=float)
        if h.shape == (4,):
            h = np.diag(h)
        if h.shape != (4, 4) or not np.isfinite(h).all() or not np.allclose(h, h.T):
            raise ValueError("the loss Hessian must be finite and symmetric")
        product = h @ covariance
        quadratic_mean = 0.5 * (mean @ h @ mean + np.trace(product))
        quadratic_variance = 0.5 * np.trace(product @ product) + mean @ product @ h @ mean
        variation.update(
            quadratic_mean_dB=float(quadratic_mean),
            quadratic_rms_dB=float(np.sqrt(quadratic_mean**2 + max(0.0, quadratic_variance))),
        )
    return variation


def _verify():
    from numpy.testing import assert_allclose
    from scipy.fft import fft2, fftfreq
    from .beam_optics import RayMap, ReceiverKernel, gaussian_overlap, waist

    q_ref = np.array([38., -22.])
    p_ref = np.array([.00961, .01122])
    z = np.array([[6e-8 + 7e-7j, -1.4e-7], [-1.4e-7, -3e-8 + 5e-7j]])
    beam = Gaussian([71., 55.], [.00945, .01140], z, 1.3e-4 + .3e-4j)
    grad = np.array([6e-5, -4.5e-5, 65., -58.4])
    axis = np.arange(-14400., 14401., 80.)
    uv = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1)

    e = beam.sample(uv, p_ref)
    position_only = attenuate_gaussian(beam, np.r_[grad[:2], 0., 0.], q_ref, p_ref)
    analytic_position = e * np.exp(-_DB_TO_FIELD * ((uv - q_ref) @ grad[:2]))
    assert_allclose(position_only.sample(uv, p_ref), analytic_position, atol=2e-18)
    momentum_only = attenuate_gaussian(beam, np.r_[0., 0., grad[2:]], q_ref, p_ref)
    momentum = np.stack(np.meshgrid(*(2*np.pi*fftfreq(len(axis), d=80.0),)*2, indexing="ij"), axis=-1)
    analytic_momentum = fft2(e) * np.exp(-_DB_TO_FIELD * (momentum @ grad[2:]))
    assert_allclose(fft2(momentum_only.sample(uv, p_ref)), analytic_momentum, atol=1e-15)
    print("position-space and Fourier-space loss solutions match")

    shifted = attenuate_gaussian(beam, grad, q_ref, p_ref)
    mean_var = beam_absorption_variation(beam, grad, q_ref, p_ref)
    analytic_power = beam.power_W * np.exp(
        -2.0 * _DB_TO_FIELD * mean_var["linear_mean_dB"]
        + 2.0 * (_DB_TO_FIELD * mean_var["linear_std_dB"])**2
    )
    assert_allclose(shifted.power_W, analytic_power, rtol=2e-15)
    matrix = np.eye(4)
    matrix[:2, 2:] = np.diag([3.4e6, 1.1e6])
    ray = RayMap(matrix, q_ref, p_ref, [-40., 16.], [0.195, .019], 95142.6, 4.5)
    rx = waist(5000., center_m=[61., 18.], tangent_rad_m=[.19491, .01917])
    forward = gaussian_overlap(rx, ray.forward(shifted))
    kernel0 = ray.receiver_kernel(rx)
    weighted = attenuate_gaussian(kernel0.template_on_exit, grad, q_ref, p_ref)
    kernel = ReceiverKernel(weighted)
    assert_allclose(kernel.overlap(beam), forward, atol=9e-12)
    print(f"Wigner power and forward/adjoint receiver projection match, |H|={abs(forward):.10g}")

    offsets = np.diag([.04, .03, .02, .03])
    offsets = np.vstack([x for v in offsets for x in (-v, v)])
    offsets_m = offsets * _KM_TO_M_CANONICAL
    h = np.array([2e-10, -7e-11, 3e5, 5e4])
    loss = 2.1 + offsets_m @ grad + 0.5 * (offsets_m**2) @ h
    recovered, diag = bundle_absorption_taylor(dict(
        beam_initial_offsets=offsets, absorption_dB=[2.1],
        beam_neighbors=[dict(absorption_dB=[x]) for x in loss],
    ))
    assert_allclose(recovered, grad, rtol=1e-12)
    assert_allclose(diag, h, rtol=5e-9)
    details = beam_absorption_variation(beam, grad, q_ref, p_ref, h)
    assert details["quadratic_rms_dB"] >= abs(details["quadratic_mean_dB"])
    print("SI ray-neighbor gradient and quadratic estimate match")


if __name__ == "__main__":
    _verify()

