"""One-transverse O/TE Gaussian versus absolute-phase Airy angular spectrum."""
import json
from pathlib import Path
import sys
import time
import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.constants import c

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _probe_oneway_natural_fullwave_turn_s4r import (  # noqa: E402
    COEFFICIENT, FIELD_T, FREQ_HZ, N2_START, OUT, PLANE_BASIS, RADIUS, SLOPE,
    PlateauProvider, make_model, matched_airy_reference)
from models.ray_tracer_ah_3d_ecef import RefractiveIndexAH3DECEF  # noqa: E402
from ray_wave_oneway.config import ONEWAY_AH_FD_SETTINGS  # noqa: E402
from ray_wave_oneway.ecef_natural_gaussian import sample_natural_gaussian  # noqa: E402
from ray_wave_oneway.ecef_selected_mode import selected_forward_mode  # noqa: E402
from ray_wave_oneway.local_wave import MediumSnapshot  # noqa: E402
from ray_wave_oneway.ray_bundle_transport import align_phase, field_vector  # noqa: E402


def main():
    started = time.perf_counter()
    raw = np.load(OUT/"ray_history.npz")
    old = np.load(OUT/"natural_beam.npz")
    start, basis, normal = raw["start_ecef_km"], raw["input_basis_suv_ecef"], raw["output_normal_ecef"]
    hessian = old["source_hessian_rad_m2"]
    names = ("path_km", "trajectory_ecef_km", "wavevector_ecef_rad_km", "group_time_s", "action_rad")
    rays = []
    for i in range(9):
        ray = {name: np.asarray(raw[f"ray_{i}_{name}"]) for name in names}
        ray.update(termination_status="receiver_plane_crossed",
                   max_normalized_dispersion_residual=float(raw[f"ray_{i}_shell_residual"]))
        rays.append(ray)
    base = make_model(SLOPE, np.array([0., -FIELD_T, 0.]))
    model = RefractiveIndexAH3DECEF(PlateauProvider(SLOPE), earth_radius_km=RADIUS,
                                    freq_MHz=FREQ_HZ/1.e6, wave_mode="O",
                                    geomagnetic_provider=base.geomagnetic_provider,
                                    plasma_coefficient=COEFFICIENT, integration_profile="L2",
                                    **ONEWAY_AH_FD_SETTINGS)
    waist, transverse_limit = 500., 1.e7
    imag = np.diag([2./transverse_limit**2, 2./waist**2])
    print("1D Airy: recomputing Gaussian with plane-wave transverse limit", flush=True)
    beam = sample_natural_gaussian(model, rays, start, basis, normal, "O", waist_m=waist,
                                   neighbor_m=30., momentum_step_rad_m=1.e-5,
                                   initial_hessian_rad_m2=hessian,
                                   initial_imaginary_hessian_rad_m2=imag,
                                   max_phase_step=.03, max_spacing_m=150.)
    in_mode, out_mode = beam["fields_ecef"][0, 0], beam["fields_ecef"][0, -1]
    direction = PLANE_BASIS[:, 2]
    e_in = direction@in_mode[:3]
    e_out = direction@out_mode[:3]
    predicted = (beam["amplitude_sqrtW_m"][-1]/beam["amplitude_sqrtW_m"][0]
                 * np.exp(1j*beam["samples_relative_m"][0, -1, 7])*e_out/e_in)
    tangent = beam["p_rad_m"][0, 0]
    displacement = beam["samples_relative_m"][0, -1, :3]
    snapshot = MediumSnapshot.from_ah_model(model, start, 0.)
    factor = 1.-.5j*hessian[1, 1]*waist**2
    reciprocal = 1./factor
    real_part = reciprocal.real
    k0 = 2.*np.pi*FREQ_HZ/c
    references = []
    for order in (7, 15, 31, 61):
        nodes, weights = hermgauss(order)
        reference = 0j
        max_out_of_plane_k = 0.
        for node, weight in zip(nodes, weights):
            p = tangent+np.array([0., 2.*node/(waist*np.sqrt(real_part))])
            mode, _ = selected_forward_mode(snapshot, basis, p, "O")
            field = field_vector(mode)
            field *= align_phase(in_mode, field)
            kt = PLANE_BASIS[:, 1:].T@mode.k_ecef_rad_km/1000.
            max_out_of_plane_k = max(max_out_of_plane_k, abs(kt[1]))
            reflected = matched_airy_reference(k0, kt[0])
            normal_k = np.sqrt(k0*k0*N2_START-kt[0]**2)
            k_out = PLANE_BASIS@np.array([-normal_k, kt[0], 0.])
            spectral_weight = (weight/np.sqrt(np.pi*factor*real_part)
                               * np.exp(-1j*reciprocal.imag/real_part*node**2))
            reference += spectral_weight*(direction@field[:3]/e_in)*reflected*np.exp(1j*k_out@displacement)
        record = {"order": order, "reference_complex": [float(reference.real), float(reference.imag)]}
        if references:
            previous = complex(*references[-1]["reference_complex"])
            record["relative_change"] = float(abs(reference-previous)/abs(reference))
        references.append(record)
        print(json.dumps(record, allow_nan=False), flush=True)
        if order >= 15 and record["relative_change"] < 1.e-3:
            break
    real_det = np.linalg.det(beam["A"]+beam["B"]@hessian)
    summary = {"scope": "1D O/TE finite Gaussian with same physical source and fixed output; smooth Ne turn",
               "focus_width_m": waist, "out_of_plane_width_m": transverse_limit,
               "ray_caustic_sign_changes": int(np.count_nonzero(real_det[:-1]*real_det[1:] < 0.)),
               "source_hessian_rad_m2": hessian.tolist(), "max_k_out_of_plane_rad_m": float(max_out_of_plane_k),
               "natural_complex": [float(predicted.real), float(predicted.imag)],
               "airy_complex": references[-1]["reference_complex"],
               "complex_relative_error": float(abs(predicted-reference)/abs(reference)),
               "phase_error_rad": float(np.angle(predicted/reference)),
               "spectral_refinement_relative": references[-1].get("relative_change"),
               "spectral_orders": references,
               "power_min_W": float(np.min(beam["beam_power_W"])),
               "power_max_W": float(np.max(beam["beam_power_W"])),
               "max_symplectic_residual": float(np.max(beam["symplectic_residual"])),
               "runtime_s": time.perf_counter()-started}
    np.savez_compressed(OUT/"airy_1d_natural_beam.npz", **beam)
    (OUT/"airy_1d_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
