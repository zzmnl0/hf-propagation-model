"""Uniform angular-spectrum control for group-normal Gaussian transport."""
from pathlib import Path
import json
import sys
import numpy as np
from numpy.polynomial.hermite import hermgauss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _verify_oneway_ah_adapter import X_START, make_model  # noqa: E402
from ray_wave_oneway.ecef_natural_gaussian import sample_natural_gaussian, trace_natural_rays  # noqa: E402
from ray_wave_oneway.ecef_selected_mode import selected_forward_mode  # noqa: E402
from ray_wave_oneway.local_wave import MediumSnapshot  # noqa: E402


def main():
    model = make_model(0., np.array([-3.2e-5, 0., 3.2e-5]))
    start = np.array([X_START, 0., 0.])
    snapshot = MediumSnapshot.from_ah_model(model, start, 0.)
    original, _ = selected_forward_mode(snapshot, np.eye(3), np.array([.01, .008]), "O")
    normal = original.k_ecef_rad_km/np.linalg.norm(original.k_ecef_rad_km)
    u = np.array([0., 1., 0.])-normal*normal[1]
    u /= np.linalg.norm(u)
    basis = np.column_stack((normal, u, np.cross(normal, u)))
    tangent = basis[:, 1:].T@original.k_ecef_rad_km/1000.
    distance, waist = 2000., 500.
    target = start+normal*distance/1000.
    rays = trace_natural_rays(model, start, basis, tangent, target, normal, "O",
                              neighbor_m=1., momentum_step_rad_m=1.e-5, max_path_km=5.)
    beam = sample_natural_gaussian(model, rays, start, basis, normal, "O", waist_m=waist,
                                   neighbor_m=1., momentum_step_rad_m=1.e-5,
                                   max_spacing_m=100.)
    nodes, weights = hermgauss(12)
    center, _ = selected_forward_mode(snapshot, basis, tangent, "O")
    q_center = basis[:, 1:].T@beam["samples_relative_m"][0, -1, :3]
    reference = 0j
    for x, wx in zip(nodes, weights):
        for y, wy in zip(nodes, weights):
            delta = 2.*np.array([x, y])/waist
            port, _ = selected_forward_mode(snapshot, basis, tangent+delta, "O")
            phase = (port.k_suv_rad_m[0]-center.k_suv_rad_m[0])*distance+delta@q_center
            reference += wx*wy*np.exp(1j*phase)/np.pi
    predicted = beam["amplitude_sqrtW_m"][-1]/beam["amplitude_sqrtW_m"][0]
    error = abs(predicted-reference)/abs(reference)
    power_error = float(np.max(abs(beam["beam_power_W"]-1.)))
    symplectic = float(np.max(beam["symplectic_residual"]))
    print(f"uniform angular spectrum relative error {error:.6g}")
    print(f"uniform power error {power_error:.6g}; symplectic residual {symplectic:.6g}")
    assert error < 1.e-4
    assert power_error < 1.e-5
    assert symplectic < 1.e-4
    assert np.max(abs(np.diff(beam["log_det_Q"].imag))) < .04
    fields = beam["fields_ecef"][0]
    expected_flux = .5*np.einsum(
        "ij,ij->i", np.real(np.cross(fields[:, :3], fields[:, 3:].conj())),
        beam["basis_suv_ecef"][:, :, 0])
    assert np.max(abs(beam["normal_flux"]-expected_flux)) < 1.e-12
    assert np.max(abs(expected_flux-1.)) < 1.e-10
    assert np.max(abs(beam["maxwell_bilinear_flux"]+4.*expected_flux)) < 1.e-10
    one_dimensional = sample_natural_gaussian(
        model, rays, start, basis, normal, "O", waist_m=waist, neighbor_m=1.,
        momentum_step_rad_m=1.e-5, max_spacing_m=100.,
        initial_imaginary_hessian_rad_m2=np.diag([2./1.e14, 2./waist**2]))
    assert np.max(abs(one_dimensional["beam_power_W"]-1.)) < 1.e-5
    assert np.min(np.linalg.eigvalsh(one_dimensional["Z_rad_m2"].imag)) > 0.

    # An initially converging 2-D Gaussian crosses a real ray focus.  The
    # paraxial closed form Q = I + (s/k) Z0 fixes the full complex amplitude,
    # including the continuous Gouy phase on the far side of the focus.
    focal_distance, propagation = 10000., 20000.
    # FlatProvider has n^2=0.8.  Suppress magnetization for the scalar
    # isotropic ABCD limit; the finite field keeps the O-mode basis defined.
    focus_model = make_model(0., np.array([-3.2e-11, 0., 3.2e-11]))
    focus_snapshot = MediumSnapshot.from_ah_model(focus_model, start, 0.)
    focus_center, _ = selected_forward_mode(focus_snapshot, basis, tangent, "O")
    k0 = float(focus_center.k_suv_rad_m[0])
    curvature = -k0/focal_distance*np.eye(2)
    focus_target = start+normal*propagation/1000.
    focus_rays = trace_natural_rays(focus_model, start, basis, tangent, focus_target, normal, "O",
                                    neighbor_m=1., momentum_step_rad_m=1.e-5,
                                    max_path_km=25., max_step_km=1.)
    focused = sample_natural_gaussian(focus_model, focus_rays, start, basis, normal, "O",
                                      waist_m=waist, neighbor_m=1., momentum_step_rad_m=1.e-5,
                                      initial_hessian_rad_m2=curvature,
                                      max_spacing_m=250., max_phase_step=.04)
    q_exact = 1.+propagation/k0*(-k0/focal_distance+2j/waist**2)
    exact_amplitude = 1./q_exact
    actual_amplitude = focused["amplitude_sqrtW_m"][-1]/focused["amplitude_sqrtW_m"][0]
    focus_error = abs(actual_amplitude-exact_amplitude)/abs(exact_amplitude)
    phase_error = abs(np.angle(actual_amplitude/exact_amplitude))
    unwrapped_det_phase = float(focused["log_det_Q"][-1].imag)
    print(f"focused Gaussian complex error {focus_error:.6g}; phase error rad {phase_error:.6g}")
    print(f"focused Gaussian unwrapped determinant phase rad {unwrapped_det_phase:.6g}")
    print(f"focused actual {actual_amplitude}; exact {exact_amplitude}; Q {focused['Q'][-1]}")
    print(f"focused connection {focused['connection_integral'][-1]}; power range {focused['beam_power_W'].min():.8g} to {focused['beam_power_W'].max():.8g}")
    assert focus_error < 1.e-4
    assert phase_error < 1.e-4
    assert unwrapped_det_phase > np.pi
    assert np.max(abs(np.diff(focused["log_det_Q"].imag))) < .04
    assert np.max(abs(focused["beam_power_W"]-1.)) < 1.e-5
    out = Path(__file__).resolve().parents[1]/"output2/ray_wave_oneway/s4/s4r_ecef_natural"
    out.mkdir(parents=True, exist_ok=True)
    summary = {"uniform_angular_spectrum_relative_error": float(error),
               "uniform_power_error": power_error, "uniform_symplectic_residual": symplectic,
               "one_dimensional_limit_power_error": float(np.max(abs(one_dimensional["beam_power_W"]-1.))),
               "focus_abcd_complex_relative_error": float(focus_error),
               "focus_abcd_phase_error_rad": float(phase_error),
               "focus_unwrapped_det_phase_rad": unwrapped_det_phase,
               "focus_max_power_error": float(np.max(abs(focused["beam_power_W"]-1.)))}
    (out/"uniform_focus_control.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
