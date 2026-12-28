"""Independent uniform angular-spectrum and ECEF Gaussian controls."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.hermite import hermgauss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _verify_oneway_ah_adapter import X_START, make_model  # noqa: E402
from ray_wave_oneway.ecef_gaussian import trace_canonical_gaussian  # noqa: E402
from ray_wave_oneway.ecef_gaussian_case import OUT  # noqa: E402
from ray_wave_oneway.ecef_selected_mode import selected_forward_mode  # noqa: E402
from ray_wave_oneway.local_wave import MediumSnapshot  # noqa: E402


def main():
    model = make_model(0., np.array([-3.2e-5, 0., 3.2e-5]))
    start = np.array([X_START, 0., 0.])
    tangent = np.array([.01, .008])
    basis = np.eye(3)
    distance, waist = 2000., 500.
    beam = trace_canonical_gaussian(model, start, basis, tangent, "O", distance,
                                    waist_m=waist, neighbor_m=1., momentum_step_rad_m=1.e-5,
                                    plane_samples=41, max_step_km=.5)
    field = beam["fields_ecef"][0]
    expected_flux = .5*np.real(np.cross(field[:, :3], field[:, 3:].conj()))@basis[:, 0]
    assert np.max(abs(beam["normal_flux"]-expected_flux)) < 1.e-12
    assert np.max(abs(expected_flux-1.)) < 1.e-10
    assert np.max(abs(beam["maxwell_bilinear_flux"]+4.*expected_flux)) < 1.e-10
    snapshot = MediumSnapshot.from_ah_model(model, start, 0.)
    center, _ = selected_forward_mode(snapshot, basis, tangent, "O")
    nodes, weights = hermgauss(12)
    output_q = beam["q_m"][0, -1]-beam["q_m"][0, 0]
    reference = 0j
    for x, wx in zip(nodes, weights):
        for y, wy in zip(nodes, weights):
            dp = 2.*np.array([x, y])/waist
            port, _ = selected_forward_mode(snapshot, basis, tangent+dp, "O")
            phase = ((port.k_suv_rad_m[0]-center.k_suv_rad_m[0])*distance + dp@output_q)
            reference += wx*wy*np.exp(1j*phase)/np.pi
    predicted = beam["amplitude_sqrtW_m"][-1]/beam["amplitude_sqrtW_m"][0]
    spectrum_error = abs(predicted-reference)/abs(reference)
    uniform_power = float(np.max(abs(beam["beam_power_W"]-1.)))
    uniform_symplectic = float(np.max(beam["symplectic_residual"]))
    print(f"uniform Gaussian vs angular spectrum relative: {spectrum_error:.6g}")
    print(f"uniform Gaussian power error: {uniform_power:.6g}")
    print(f"uniform symplectic residual: {uniform_symplectic:.6g}")
    assert spectrum_error < .01 and uniform_power < 1.e-6 and uniform_symplectic < 1.e-6

    summary = json.loads((OUT/"summary.json").read_text(encoding="utf-8"))
    with np.load(OUT/"canonical_beam.npz") as data:
        q, z = data["Q"], data["Z_rad_m2"]
        expected = (data["amplitude_sqrtW_m"][-1] *
                    np.exp(1j*data["samples"][0, -1, 7]) * data["fields_ecef"][0, -1])
        output_error = np.linalg.norm(data["output_center_field_ecef"]-expected)/np.linalg.norm(expected)
        curvature_symmetry = float(np.max(abs(z-np.swapaxes(z, -1, -2))))
        imag_min = float(np.min(np.linalg.eigvalsh(.5*(z.imag+np.swapaxes(z.imag, -1, -2)))))
        continuous_phase_step = float(np.max(abs(np.diff(data["log_det_Q"].imag))))
        assert np.all(np.isfinite(q)) and imag_min > 0.
    print(f"ECEF output field reconstruction relative: {output_error:.6g}")
    print(f"ECEF curvature symmetry absolute: {curvature_symmetry:.6g}")
    print(f"ECEF continuous phase maximum step rad: {continuous_phase_step:.6g}")
    print(f"ECEF symplectic residual: {summary['max_symplectic_residual']:.6g}")
    print(f"ECEF beam power range: {summary['power_min_W']:.6g} to {summary['power_max_W']:.6g}")
    assert summary["det_A_sign_changes"] > 0
    assert output_error < 1.e-10 and curvature_symmetry < 1.e-7 and continuous_phase_step < np.pi/2.
    assert summary["max_symplectic_residual"] < .05
    assert max(abs(summary["power_min_W"]-1.), abs(summary["power_max_W"]-1.)) < .05
    assert summary["max_mode_wave_error_rad_m"] < 2.e-6 and summary["max_ray_shell_residual"] < 1.e-6
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
