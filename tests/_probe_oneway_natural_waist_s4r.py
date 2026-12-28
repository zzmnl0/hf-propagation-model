"""Re-evaluate the stored natural-ray map for a validated narrower source."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.ne_provider_geocentric import ChapmanGeocentricNeProvider3D  # noqa: E402
from ray_wave_oneway.ecef_natural_gaussian import sample_natural_gaussian  # noqa: E402
from ray_wave_oneway.parameterized_incident import _model  # noqa: E402
from ray_wave_oneway.parameterized_incident_config import ParameterizedIncidentCase  # noqa: E402


def main():
    base = Path(__file__).resolve().parents[1]/"output2/ray_wave_oneway/s4/s4r_ecef_natural"
    dp = float(sys.argv[1]) if len(sys.argv) > 1 else 2.e-5
    if dp not in (1.e-5, 2.e-5):
        raise ValueError("available saved histories use momentum steps 1e-5 and 2e-5")
    tag = "1e-5" if dp == 1.e-5 else "2e-5"
    history = "momentum_step_1e-5" if dp == 1.e-5 else "momentum_step_2e-05"
    out = base/f"waist_1km_dp_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    data = np.load(base/history/"natural_raw_rays.npz")
    names = ("path_km", "trajectory_ecef_km", "wavevector_ecef_rad_km", "group_time_s", "action_rad")
    rays = []
    for i in range(9):
        ray = {name: np.asarray(data[f"raw_ray_{i}_{name}"]) for name in names}
        ray.update(termination_status="receiver_plane_crossed",
                   max_normalized_dispersion_residual=float(data[f"raw_ray_{i}_shell_residual"]))
        rays.append(ray)
    case = replace(ParameterizedIncidentCase(), frequency_mhz=8., elevation_deg=70.)
    provider = ChapmanGeocentricNeProvider3D(case.earth_radius_km, foF2_MHz=case.fof2_mhz,
                                             hmF2_km=case.hmf2_km, ymF2_km=case.ymf2_km)
    model = _model(case, provider, "O")
    start, basis, normal = data["start_ecef_km"], data["input_basis_suv_ecef"], data["output_normal_ecef"]
    options = dict(waist_m=1000., power_W=1., neighbor_m=30., momentum_step_rad_m=dp,
                   medium_time_s=case.medium_time_s)
    coarse = sample_natural_gaussian(model, rays, start, basis, normal, "O", max_phase_step=.06,
                                     max_spacing_m=300., **options)
    print("1 km source coarse Gaussian completed", flush=True)
    fine = sample_natural_gaussian(model, rays, start, basis, normal, "O", max_phase_step=.03,
                                   max_spacing_m=150., **options)
    imaginary = .5*(fine["Z_rad_m2"].imag+fine["Z_rad_m2"].imag.transpose(0, 2, 1))
    radii = np.sqrt(2./np.linalg.eigvalsh(imaginary)[:, 1])
    wave = np.linalg.norm(fine["samples_relative_m"][0, :, 3:6], axis=1)
    index = int(np.argmin(radii))
    summary = {"scope": "local 1 W group-normal AH O Gaussian; no scatter window or ground RX",
               "source_waist_m": 1000., "momentum_step_rad_m": dp,
               "coarse_planes": len(coarse["planes_m"]), "refined_planes": len(fine["planes_m"]),
               "max_det_Q_phase_step_rad": float(np.max(abs(np.diff(fine["log_det_Q"].imag)))),
               "min_beam_radius_m": float(radii[index]), "min_radius_position_m": float(fine["planes_m"][index]),
               "k_times_radius_at_min_radius": float(wave[index]*radii[index]),
               "min_k_times_radius": float(np.min(wave*radii)),
               "power_min_W": float(np.min(fine["beam_power_W"])),
               "power_max_W": float(np.max(fine["beam_power_W"])),
               "max_symplectic_residual": float(np.max(fine["symplectic_residual"])),
               "endpoint_coarse_fine_amplitude_relative": float(abs(coarse["amplitude_sqrtW_m"][-1]-fine["amplitude_sqrtW_m"][-1])/abs(fine["amplitude_sqrtW_m"][-1]))}
    np.savez_compressed(out/"natural_beam.npz", **fine, start_ecef_km=start)
    np.savez_compressed(out/"natural_beam_coarse.npz", **coarse)
    (out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
