"""Increase only canonical momentum offsets to diagnose ray interpolation noise."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.ne_provider_geocentric import ChapmanGeocentricNeProvider3D  # noqa: E402
from ray_wave_oneway.ah_adapter import trace_to_plane  # noqa: E402
from ray_wave_oneway.ecef_natural_gaussian import sample_natural_gaussian  # noqa: E402
from ray_wave_oneway.ecef_selected_mode import selected_forward_mode  # noqa: E402
from ray_wave_oneway.local_wave import MediumSnapshot  # noqa: E402
from ray_wave_oneway.parameterized_incident import _model  # noqa: E402
from ray_wave_oneway.parameterized_incident_config import ParameterizedIncidentCase  # noqa: E402


def main():
    base = Path(__file__).resolve().parents[1]/"output2/ray_wave_oneway/s4/s4r_ecef_natural"
    dp = float(sys.argv[1]) if len(sys.argv) > 1 else 1.e-5
    if not np.isfinite(dp) or dp <= 0.:
        raise ValueError("momentum step must be positive")
    out = base/f"momentum_step_{dp:.0e}"
    out.mkdir(parents=True, exist_ok=True)
    data = np.load(base/"natural_raw_rays.npz")
    start, target = data["start_ecef_km"], data["target_ecef_km"]
    basis, normal, tangent = data["input_basis_suv_ecef"], data["output_normal_ecef"], data["input_tangent_rad_m"]
    case = replace(ParameterizedIncidentCase(), frequency_mhz=8., elevation_deg=70.)
    provider = ChapmanGeocentricNeProvider3D(case.earth_radius_km, foF2_MHz=case.fof2_mhz,
                                             hmF2_km=case.hmf2_km, ymF2_km=case.ymf2_km)
    model = _model(case, provider, "O")
    names = ("path_km", "trajectory_ecef_km", "wavevector_ecef_rad_km", "group_time_s", "action_rad")
    rays = []
    for i in range(5):
        ray = {name: np.asarray(data[f"raw_ray_{i}_{name}"]) for name in names}
        ray.update(termination_status="receiver_plane_crossed",
                   max_normalized_dispersion_residual=float(data[f"raw_ray_{i}_shell_residual"]))
        rays.append(ray)
    snapshot = MediumSnapshot.from_ah_model(model, start, case.medium_time_s)
    for i, offset in enumerate((np.array([dp, 0.]), np.array([-dp, 0.]),
                                np.array([0., dp]), np.array([0., -dp])), start=5):
        port, _ = selected_forward_mode(snapshot, basis, tangent+offset, "O")
        ray = trace_to_plane(model, start, port.k_ecef_rad_km, target, normal,
                             max_path_km=600., direction=1, max_step_km=.5,
                             medium_time_s=case.medium_time_s)
        if ray["termination_status"] != "receiver_plane_crossed":
            raise RuntimeError(f"refined momentum ray {i} did not reach output")
        rays.append(ray)
        print(f"refined momentum rays {i-4}/4", flush=True)
    raw = {}
    for i, ray in enumerate(rays):
        for name in names:
            raw[f"raw_ray_{i}_{name}"] = ray[name]
        raw[f"raw_ray_{i}_shell_residual"] = ray["max_normalized_dispersion_residual"]
    np.savez_compressed(out/"natural_raw_rays.npz", **raw, start_ecef_km=start,
                        input_basis_suv_ecef=basis, output_normal_ecef=normal,
                        target_ecef_km=target, input_tangent_rad_m=tangent)
    options = dict(waist_m=2000., power_W=1., neighbor_m=30., momentum_step_rad_m=dp,
                   medium_time_s=case.medium_time_s)
    coarse = sample_natural_gaussian(model, rays, start, basis, normal, "O", max_phase_step=.06,
                                     max_spacing_m=300., **options)
    print("refined momentum Gaussian coarse completed", flush=True)
    fine = sample_natural_gaussian(model, rays, start, basis, normal, "O", max_phase_step=.03,
                                   max_spacing_m=150., **options)
    print("refined momentum Gaussian fine completed", flush=True)
    reference = np.load(base/"natural_beam.npz")
    summary = {"momentum_step_rad_m": dp, "coarse_planes": len(coarse["planes_m"]),
               "refined_planes": len(fine["planes_m"]),
               "max_det_Q_phase_step_rad": float(np.max(abs(np.diff(fine["log_det_Q"].imag)))),
               "power_min_W": float(np.min(fine["beam_power_W"])),
               "power_max_W": float(np.max(fine["beam_power_W"])),
               "max_symplectic_residual": float(np.max(fine["symplectic_residual"])),
               "max_mode_wave_error_rad_m": float(fine["max_mode_wave_error_rad_m"]),
               "endpoint_coarse_fine_amplitude_relative": float(abs(coarse["amplitude_sqrtW_m"][-1]-fine["amplitude_sqrtW_m"][-1])/abs(fine["amplitude_sqrtW_m"][-1])),
               "endpoint_original_refined_amplitude_relative": float(abs(reference["amplitude_sqrtW_m"][-1]-fine["amplitude_sqrtW_m"][-1])/abs(fine["amplitude_sqrtW_m"][-1]))}
    np.savez_compressed(out/"natural_beam.npz", **fine)
    np.savez_compressed(out/"natural_beam_coarse.npz", **coarse)
    (out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
