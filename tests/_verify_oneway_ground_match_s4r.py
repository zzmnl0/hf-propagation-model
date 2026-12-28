"""Physical source, lower-layer split and finite-aperture matching checks."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.constants import c
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.ecef_ground_receiver import _continued_gaussian  # noqa: E402
from ray_wave_oneway.ecef_ground_source_link import (OUT, _state, controlled_model,  # noqa: E402
                                                      load_ground_rays)
from ray_wave_oneway.ecef_selected_mode import selected_forward_mode  # noqa: E402
from ray_wave_oneway.ground_source import VectorVacuumSource  # noqa: E402
from ray_wave_oneway.ground_source_config import GroundSourceCase  # noqa: E402
from ray_wave_oneway.ground_source_oblique import evaluate_at_ecef  # noqa: E402
from ray_wave_oneway.local_wave import MediumSnapshot, modal_ports  # noqa: E402
from ray_wave_oneway.ray_bundle_transport import normal_poynting  # noqa: E402


def main():
    case, model = controlled_model()
    arrays, _ = load_ground_rays()
    p, basis = arrays["start_ecef_km"], arrays["input_basis"]
    source = VectorVacuumSource(GroundSourceCase(incident=case),
        polarization=arrays["source_polarization"],
        initial_complex_hessian_rad_m2=arrays["source_Z_ground"],
        initial_linear_rad_m=arrays["source_linear"],
        spectral_polarization=arrays.get("source_spectral_polarization"))
    grid = np.linspace(-1.5, 1.5, 5)*1000.
    q = np.array([(u, v) for u in grid for v in grid])
    points = p[None]+q@basis[:, 1:].T/1000.
    evaluated = evaluate_at_ecef(source, points, basis[:, 1:])
    center = int(np.argmin(np.sum(q*q, axis=1)))
    ev, z, tangent = evaluated["ev_V_m"], arrays["source_Z"], arrays["source_tangent_rad_m"]
    predicted = ev[center]*np.exp(1j*q@tangent+.5j*np.einsum("ni,ij,nj->n", q, z, q))
    finite_field_error = float(np.linalg.norm(predicted-ev)/np.linalg.norm(ev))
    length = brentq(lambda d: np.linalg.norm(p-basis[:, 0]*d/1000.)
                    -case.earth_radius_km-185., 0., 10000.)
    earlier = evaluate_at_ecef(source, (p-basis[:, 0]*length/1000.)[None], basis[:, 1:])
    earlier_z = (earlier["phase_hessian_transverse_rad_m2"][0]
                 -1j*earlier["log_amplitude_hessian_transverse_m2"][0])
    k0 = 2.*np.pi*case.frequency_mhz*1.e6/c
    propagated_z, factor, _ = _continued_gaussian(earlier_z, length, k0)
    propagated = earlier["ev_V_m"][0]*factor*np.exp(1j*k0*length)
    split_error = float(abs(propagated-ev[center])/abs(ev[center]))
    curvature_error = float(np.linalg.norm(propagated_z-z)/np.linalg.norm(z))
    # Integrate the actual E/H spectrum and resolve its local O/X states over
    # the finite natural section. This estimates the residual launched X power,
    # which a center-only eigenvector comparison cannot establish.
    axis = np.linspace(-4000., 4000., 13)
    uv = np.array([(u, v) for u in axis for v in axis])
    pos = p[None]+uv@basis[:, 1:].T/1000.
    actual = evaluate_at_ecef(source, pos, basis[:, 1:])
    o_power = x_power = back_power = flux_power = 0.
    for i, point in enumerate(pos):
        snapshot = MediumSnapshot.from_ah_model(model, point, case.medium_time_s)
        kt = actual["phase_gradient_transverse_rad_m"][i]
        o, _ = selected_forward_mode(snapshot, basis, kt, "O")
        x, _ = selected_forward_mode(snapshot, basis, kt, "X")
        ports = modal_ports(snapshot, basis, *kt)
        matrix = np.column_stack([_state(np.r_[mode.electric_ecef, mode.magnetic_ecef], basis)
                                  for mode in (o, x, *ports.backward)])
        physical = np.r_[actual["electric_ecef_V_m"][i], actual["magnetic_ecef_A_m"][i]]
        coefficients = np.linalg.solve(matrix, _state(physical, basis))
        o_power += abs(coefficients[0])**2
        x_power += abs(coefficients[1])**2
        back_power += np.sum(abs(coefficients[2:])**2)
        flux_power += normal_poynting(physical, basis[:, 0])
    area = (axis[1]-axis[0])**2
    o_power, x_power, back_power, flux_power = [float(x*area) for x in
                                                 (o_power, x_power, back_power, flux_power)]
    result = {"source_integrated_spectral_power_W": source.spectral_power_W,
              "finite_field_gaussian_L2_relative_error": finite_field_error,
              "split_height_center_complex_relative_error": split_error,
              "split_height_curvature_relative_error": curvature_error,
              "matched_O_power_W": o_power, "matched_X_power_W": x_power,
              "matched_back_power_W": back_power, "matched_normal_flux_W": flux_power,
              "finite_matching_grid_size": len(axis), "finite_matching_half_width_m": 4000.}
    (OUT/"source_validation.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2))
    assert abs(source.spectral_power_W-1.) < 1.e-12
    assert finite_field_error < .05
    assert split_error < .01 and curvature_error < .01
    assert abs(flux_power-1.) < .01 and abs(o_power-flux_power) < .01
    assert x_power < 1.e-4 and back_power < 1.e-4
    print("PASS: physical source matching")


if __name__ == "__main__":
    main()
