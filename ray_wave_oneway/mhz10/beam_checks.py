"""Analytic and quadrature self-checks of the AH3D beam projection."""
import numpy as np
from numpy.testing import assert_allclose

from .beam_optics import (
    Gaussian, RayMap, gaussian_overlap, map_path_from_bundle, matrix_in_metres,
    pullback_curvature, waist, wave_normal_peak,
)


def grid(u, v):
    return np.stack(np.meshgrid(u, v, indexing="ij"), axis=-1)


def free_matrix(length, k0):
    matrix = np.eye(4)
    matrix[:2, 2:] = np.eye(2) * length / k0
    return matrix


def verify_free_space():
    length, k0, loss = 485000.0, 0.203, 3.17
    origin = np.zeros(2)
    ray = RayMap(
        free_matrix(length, k0), origin, origin, origin, origin, k0 * length, loss,
        [free_matrix(s, k0) for s in np.linspace(0.0, length, 65)]
    )
    z = np.diag([-3e-7 + 1.8e-7j, 2e-7 + 2.8e-7j])
    center, tangent = np.array([919., -257.]), np.array([2.7e-4, -1.8e-4])
    tx = Gaussian(center, tangent, z, 2.54e-4 - 0.8e-4j)
    rx = waist(5000.0, center_m=[580, 800], tangent_rad_m=[1e-4, -3e-4])
    mapped = ray.forward(tx)
    b = length / k0
    denominator = 1 + b * np.diag(z)
    expected_peak = tx.amplitude_sqrtW_m * 10**(-loss/20) * np.exp(
        1j * (k0 * length + b*tangent@tangent/2) - np.sum(np.log(denominator))/2
    )
    assert_allclose(mapped.amplitude_sqrtW_m, expected_peak, rtol=2e-11)
    assert_allclose(mapped.center_m, center + b * tangent, rtol=2e-13)
    assert_allclose(mapped.curvature_rad_m2, np.diag(np.diag(z) / denominator), rtol=4e-13)
    assert_allclose(mapped.power_W, tx.power_W * 10**(-loss/10), rtol=2e-13)
    assert_allclose(pullback_curvature(ray.matrix, mapped.curvature_rad_m2), z, rtol=1e-12)
    kernel = ray.receiver_kernel(rx)
    target = gaussian_overlap(rx, mapped)
    assert_allclose(kernel.overlap(tx), target, atol=2e-11)
    axis = np.arange(-16500., 16501., 150.)
    uv = grid(axis, axis)
    carrier = np.array([7e-4, -9e-4])
    field = tx.sample(uv, carrier)
    numerical = kernel.project(uv, field, 150.**2, carrier)
    assert_allclose(numerical, target, rtol=5e-10)
    _, _, response = kernel.spectral_contributions(axis, axis, field, carrier)
    assert_allclose(response.sum(), numerical, atol=5e-14)
    sampled = grid(np.arange(-4000., 4001., 800.), np.arange(-3000., 3001., 1000.))
    observed = ray.forward_sampled(axis, axis, field, sampled, input_carrier=carrier,
                                   output_carrier=tx.tangent_rad_m)
    assert_allclose(observed, mapped.sample(sampled, tx.tangent_rad_m), atol=2e-14)
    print(f"free space power attenuation and adjoint verified, |H|={abs(target):.10g}")


def verify_composition():
    scale = 2e6
    zero = np.zeros(2)

    def focuser(phi):
        c = np.diag([np.cos(phi), 1.])
        s = np.diag([np.sin(phi), 0.])
        return np.block([[c, scale*s], [-s/scale, c]])

    theta = 2*np.pi
    tx = waist(2000., center_m=[125., -77.], tangent_rad_m=[-2.3e-4, 8.7e-5])
    main = RayMap(focuser(theta), zero, zero, zero, zero, 0.,
                  lift=[focuser(a) for a in np.linspace(0, theta, 161)])
    assert_allclose(main.lift.determinant_phase_rad, 2*np.pi, rtol=1e-14)
    mapped = main.forward(tx)
    assert_allclose(mapped.amplitude_sqrtW_m, -tx.amplitude_sqrtW_m, rtol=1e-14)
    assert_allclose(mapped.curvature_rad_m2, tx.curvature_rad_m2, rtol=1e-14)
    first = RayMap(focuser(theta/2), [0, 0], [0, 0], [45, 60], [-2e-4, 3e-4], 121.3,
                   lift=[focuser(a) for a in np.linspace(0, theta/2, 81)])
    second = RayMap(focuser(theta/2), first.q_out_m, first.p_out_rad_m, [0, 0], [0, 0], -121.3,
                    lift=first.lift)
    sequential = second.forward(first.forward(tx))
    assert_allclose(sequential.center_m, mapped.center_m, rtol=1e-14)
    assert_allclose(sequential.tangent_rad_m, mapped.tangent_rad_m, rtol=1e-14)
    assert_allclose(sequential.amplitude_sqrtW_m, mapped.amplitude_sqrtW_m, rtol=3e-14)
    analytic = gaussian_overlap(tx, mapped)
    assert_allclose(main.receiver_kernel(tx).overlap(tx), analytic, atol=3e-14)
    assert_allclose(analytic, -1.0, atol=3e-14)
    print("focal winding, forward composition and adjoint phase verified")


def verify_bundle_and_angle():
    k0 = 10e6 * 2.0*np.pi / 299792.458
    length = 1000.

    def ray(offset):
        q, p = offset[:2], offset[2:]
        k = np.r_[p, np.sqrt(k0**2-p@p)]
        forward = k / k0
        s = np.linspace(0., length/forward[2], 31)
        return dict(path_km=s, trajectory_ecef_km=np.r_[q, 0.] + s[:, None]*forward,
                    wavevector_ecef_rad_km=np.broadcast_to(k, (len(s), 3)),
                    group_velocity_ecef_km_s=np.broadcast_to(299792.458*forward, (len(s), 3)))

    center = ray(np.zeros(4))
    offsets = np.diag([0.03, 0.03, .02, .02])
    offsets = np.vstack([d for x in offsets for d in (-x, x)])
    center["beam_neighbors"] = tuple(ray(x) for x in offsets)
    center["beam_initial_offsets"] = offsets
    path_m = map_path_from_bundle(center, free_matrix(length, k0), np.eye(3), step_km=20)
    exact = np.array([matrix_in_metres(free_matrix(s, k0))
                      for s in np.linspace(0., length, len(path_m))])
    assert_allclose(path_m, exact, rtol=6e-9, atol=1e-10)
    u, v = np.linspace(-14000., 14000., 161), np.linspace(-10000., 10000., 141)
    uv = grid(u, v)
    beam = waist([1500., 2200.], tangent_rad_m=[.07932, -.035612])
    carrier = [.08, -.035]
    field = beam.sample(uv, carrier)
    peak = wave_normal_peak(u, v, field, carrier)
    assert_allclose(peak["tangent_rad_m"], beam.tangent_rad_m, atol=5e-11)
    print("sampled 9-ray phase continuation and receive angular peak verified")


if __name__ == "__main__":
    verify_free_space()
    verify_composition()
    verify_bundle_and_angle()

