"""Analytic and repository-reference checks of the 10 MHz AH3D ray kernel."""
from pathlib import Path
import ctypes as ct
import json

import numpy as np
from numpy.testing import assert_allclose
from pyproj import Transformer

from models.dispersion_ah import (
    C_KM_S,
    appleton_hartree_roots,
    collisionless_ah_roots,
    collisionless_dispersion_partials,
)
from models.geomagnetic_field_3d import GYRO_MHZ_PER_T
from utils import WGS84_A_KM, WGS84_F, geodetic_to_ecef

from .ray_engine import OUTPUT, RayEngine


def run(directory, *, integrator="scipy"):
    directory.mkdir(exist_ok=True, parents=True)
    path = directory/"uniform_reference.npz"
    freq = 10.0
    omega = 2.0*np.pi*1.e6*freq
    k0 = omega/C_KM_S
    ne, nu = 3.e11, 2.e6
    p = geodetic_to_ecef(7.3, -0.7, 125.4)
    field = np.array([-1.25e-5, 6.e-6, 3.5e-5])
    lat, lon, h = np.array([-2., 1., 11., 22.]), np.array([-3., -1., 0., 3.]), np.array([-2., 25., 180., 505.])
    shape = (len(lat), len(lon), len(h))
    grid = dict(lat_deg=lat, lon_deg=lon, height_km=h, ne_m3=np.full(shape, ne),
                nu_s=np.full(shape, nu), b_ecef_T=np.broadcast_to(field, shape+(3,)))
    np.savez_compressed(path, **grid)
    engine = RayEngine(path)
    plasma = engine.plasma_coefficient
    x = ne*plasma/(freq*1.e6)**2
    assert_allclose(engine.sample(p)[0], ne, rtol=2.e-14)
    assert_allclose(engine.sample(p)[1], nu, rtol=2.e-14)
    assert_allclose(engine.sample(p)[2], field, rtol=2.e-14)
    coords = Transformer.from_crs(4978, 4979, always_xy=True)
    lon_inv, lat_inv, h_inv = coords.transform(*p*1.e3)
    assert_allclose(engine.geodetic(p), [lat_inv, lon_inv, h_inv/1.e3], atol=2.e-8, rtol=0.)
    direction = np.array([0.12, -0.37, 0.921])
    direction /= np.linalg.norm(direction)
    b = field/np.linalg.norm(field)
    gyro = GYRO_MHZ_PER_T*np.linalg.norm(field)
    metrics = {}
    for mode in ("O", "X"):
        nsq = collisionless_ah_roots(omega, ne, direction, b, gyro, plasma)[mode].real
        k = k0*np.sqrt(nsq)*direction
        dk, dw = collisionless_dispersion_partials(k, omega, ne, b, gyro, plasma, mode)
        velocity, residual, n2 = engine.dispersion(freq, p, k, mode)
        assert_allclose(n2, nsq, atol=4.e-15, rtol=0.)
        assert_allclose(velocity, -dk/dw, rtol=2.e-14)
        assert abs(residual) < 3.e-15
        target = p+8.0*velocity/np.linalg.norm(velocity)
        plane = target, velocity, 1
        ray = engine.trace(freq, p, k, mode, plane=plane, max_step_km=0.25, integrator=integrator)
        assert ray["termination"] == "plane"
        assert_allclose(ray["trajectory_ecef_km"][-1], target, rtol=0., atol=2.e-10)
        assert_allclose(ray["group_time_s"][-1], 8.0/np.linalg.norm(velocity), rtol=5.e-11)
        assert_allclose(ray["action_rad"][-1], k@(target-p), rtol=5.e-11)
        n_complex = appleton_hartree_roots(omega, ne, k, b, gyro, collision_s=nu,
                                         plasma_coefficient=plasma)[mode]
        magneto_alpha = abs(n_complex.imag)*k0**2/np.linalg.norm(dk)
        assert_allclose(ray["absorption_dB"][-1], (20./np.log(10.))*magneto_alpha*8., rtol=5.e-11)
        metrics[mode+"_group_velocity_abs_km_s"] = float(np.linalg.norm(velocity+dk/dw))
        metrics[mode+"_analytic_attenuation_error_dB"] = float(
            ray["absorption_dB"][-1]-(20./np.log(10.))*magneto_alpha*8.)
        _, _, complex_n2 = engine.dispersion(freq, p, k, mode, real_collision=True)
        assert_allclose(complex_n2, n_complex.real, atol=4.e-15, rtol=0.)

        def d(k_local, omega_local):
            n2_local = appleton_hartree_roots(omega_local, ne, k_local, b, gyro,
                                             collision_s=nu, plasma_coefficient=plasma)[mode].real
            return k_local@k_local-(omega_local/C_KM_S)**2*n2_local

        hq, hw = 1.e-4, 100.
        grad_k = np.array([(d(k+dq, omega)-d(k-dq, omega))/(2.*hq) for dq in hq*np.eye(3)])
        d_w = (d(k, omega+hw)-d(k, omega-hw))/(2.*hw)
        velocity_complex, _, _ = engine.dispersion(freq, p, k, mode, real_collision=True)
        assert_allclose(velocity_complex, -grad_k/d_w, rtol=1.e-8)

    lat_, lon_, h_ = np.meshgrid(lat, lon, h, indexing="ij")
    grid["ne_m3"] = ne*np.exp(0.02*lat_+0.034*lon_+0.0013*h_)
    grid["nu_en_s"] = nu*np.exp(-0.0045*h_)
    grid["nu_ei_s"] = 1.e3*np.exp(0.024*lat_+0.021*lon_+0.0017*h_)
    grid["coulomb_log"] = 8.0+0.008*lat_+0.005*lon_+0.006*h_
    grid["b_ecef_T"] = (1.-0.0003*h_)[..., None]*field[None, None, None, :]
    np.savez_compressed(path, **grid)
    graded = RayEngine(path)
    bubble = RayEngine(path, bubble=dict(center_ecef_km=p+[0., 12., 5.]))
    ne_b, nu_b, b_b = bubble.sample(p)
    _, nu_b_expected, b_b_expected = graded.sample(p, electron_density_m3=ne_b)
    assert_allclose(nu_b, nu_b_expected, rtol=1.e-15)
    assert_allclose(b_b, b_b_expected, rtol=1.e-15)
    for mode in ("O", "X"):
        k = bubble.wavevector(freq, p, direction, mode, real_collision=True)
        state = np.r_[p, k/k0, 0., 0., 0.]
        rhs = np.empty_like(state)
        assert bubble._native.ray_rhs(ct.byref(bubble._medium), freq, int(mode=="X"),
                                      1, state.ctypes.data, rhs.ctypes.data) == 0
        h = 0.001
        dr = h*np.eye(3)
        dq = k0*h*1.e-2*np.eye(3)
        _, d_positive, _ = bubble.dispersion(freq, p+dr, k, mode, real_collision=True)
        _, d_negative, _ = bubble.dispersion(freq, p-dr, k, mode, real_collision=True)
        _, p_positive, _ = bubble.dispersion(freq, p, k+dq, mode, real_collision=True)
        _, p_negative, _ = bubble.dispersion(freq, p, k-dq, mode, real_collision=True)
        d_position = (d_positive-d_negative)/(2.*h)
        d_momentum = (p_positive-p_negative)/(2.e-2*h)
        expected = -d_position/np.linalg.norm(d_momentum)
        assert_allclose(rhs[3:6], expected, rtol=3.e-6, atol=3.e-12)
        metrics[mode+"_analytic_bubble_gradient_error"] = float(np.linalg.norm(rhs[3:6]-expected))
    for key in ("nu_en_s", "nu_ei_s", "coulomb_log"):
        del grid[key]

    grid["ne_m3"] = np.full(shape, ne)
    grid["b_ecef_T"] = np.zeros(shape+(3,))
    np.savez_compressed(path, **grid)
    homogeneous = RayEngine(path)
    frame = np.array([[0., 0., 1.], [0., -1., 0.], [1., 0., 0.]])
    normal = frame[2]
    center, optics = homogeneous.bundle(freq, p, normal, frame, frame, (p+4.*normal, normal, 1),
                                        max_step_km=0.25, retain_neighbors=True, integrator=integrator)
    exact = np.eye(4)
    exact[:2, 2:] = np.eye(2)*4.0/(k0*np.sqrt(1.-x))
    assert_allclose(optics, exact, rtol=1.e-7, atol=2.e-9)
    assert len(center["beam_neighbors"]) == len(center["beam_initial_offsets"]) == 8
    metrics["uniform_beam_map_error"] = float(np.max(np.abs(optics-exact)))

    grid["ne_m3"] = grid["nu_s"] = np.zeros(shape)
    np.savez_compressed(path, **grid)
    vacuum = RayEngine(path)
    start = geodetic_to_ecef(0., 0., 0.25)
    angle = np.deg2rad(35.0)
    down = np.array([-np.sin(angle), 0., np.cos(angle)])
    axes = np.array([WGS84_A_KM, WGS84_A_KM, WGS84_A_KM*(1.-WGS84_F)])
    aa, bb = (down/axes)@(down/axes), 2.*(start/axes)@(down/axes)
    cc = (start/axes)@(start/axes)-1.
    ds = 2.*cc/(-bb+np.sqrt(bb**2-4.*aa*cc))
    landing = vacuum.trace(freq, start, down, integrator=integrator)
    assert landing["termination"] == "ground"
    assert_allclose(landing["trajectory_ecef_km"][-1], start+ds*down, atol=2.e-9, rtol=0.)
    assert_allclose(landing["group_time_s"][-1], ds/C_KM_S, atol=1.e-14, rtol=0.)
    metrics["ground_ray_distance_error_m"] = float(1000.*abs(landing["path_km"][-1]-ds))
    below = start+1.1*ds*down
    crossing = vacuum.trace(freq, start, down, plane=(below, down, 1), integrator=integrator)
    assert crossing["termination"] == "plane" and crossing["geodetic_deg_km"][-1, 2] < 0.
    assert_allclose(crossing["trajectory_ecef_km"][-1], below, atol=2.e-9, rtol=0.)
    first = vacuum.trace(freq, start, down, plane=(below, down, 1), ground=True,
                         max_step_km=.25, integrator=integrator)
    assert first["termination"] == "ground"
    assert_allclose(first["path_km"][-1], ds, atol=2.e-9, rtol=0.)
    # Confirm the field top and lateral events can be localized independently.
    upper = vacuum.trace(freq, start, [1., 0., 0.], height_stop_km=.75, integrator=integrator)
    assert upper["termination"] == "top_exit"
    assert_allclose(upper["path_km"][-1], .5, atol=2.e-9, rtol=0.)
    side_origin = geodetic_to_ecef(0., 2.99, 100.0)
    az = np.deg2rad(2.99)
    tangent = [-np.sin(az), np.cos(az), 0.]
    side = vacuum.trace(freq, side_origin, tangent, integrator=integrator)
    assert side["termination"] == "domain_exit"
    assert_allclose(side["path_km"][-1], (WGS84_A_KM+100.)*np.tan(np.deg2rad(.01)),
                    atol=2.e-9, rtol=0.)
    path.unlink()
    (directory/"kernel_checks.json").write_text(json.dumps(metrics, indent=2)+"\n", encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(json.dumps(run(OUTPUT/"rays"), indent=2))
