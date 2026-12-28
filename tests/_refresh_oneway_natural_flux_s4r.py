"""Refresh saved modal flux fields from frozen natural AH ray histories."""
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.ne_provider_geocentric import ChapmanGeocentricNeProvider3D  # noqa: E402
from ray_wave_oneway.ecef_natural_gaussian import sample_natural_gaussian  # noqa: E402
from ray_wave_oneway.parameterized_incident import _model  # noqa: E402
from ray_wave_oneway.parameterized_incident_config import ParameterizedIncidentCase  # noqa: E402


def main():
    base = Path(__file__).resolve().parents[1]/"output2/ray_wave_oneway/s4/s4r_ecef_natural"
    with np.load(base/"natural_raw_rays.npz") as source:
        raw = {key: np.asarray(source[key]) for key in source.files}
    with np.load(base/"natural_beam.npz") as source:
        old = {key: np.asarray(source[key]) for key in source.files}
    with np.load(base/"natural_beam_coarse.npz") as source:
        old_coarse = {key: np.asarray(source[key]) for key in source.files}
    names = ("path_km", "trajectory_ecef_km", "wavevector_ecef_rad_km", "group_time_s", "action_rad")
    rays = []
    for i in range(9):
        ray = {name: raw[f"raw_ray_{i}_{name}"] for name in names}
        ray.update(termination_status="receiver_plane_crossed",
                   max_normalized_dispersion_residual=float(raw[f"raw_ray_{i}_shell_residual"]))
        rays.append(ray)
    case = replace(ParameterizedIncidentCase(), frequency_mhz=8., elevation_deg=70.)
    provider = ChapmanGeocentricNeProvider3D(case.earth_radius_km, foF2_MHz=case.fof2_mhz,
                                             hmF2_km=case.hmf2_km, ymF2_km=case.ymf2_km)
    model = _model(case, provider, "O")
    start, basis, normal = raw["start_ecef_km"], raw["input_basis_suv_ecef"], raw["output_normal_ecef"]
    options = dict(waist_m=1000., power_W=1., neighbor_m=30., momentum_step_rad_m=2.e-5,
                   medium_time_s=case.medium_time_s)
    coarse = sample_natural_gaussian(model, rays, start, basis, normal, "O", max_phase_step=.06,
                                     max_spacing_m=300., **options)
    print("refreshed coarse modal flux from stored rays", flush=True)
    fine = sample_natural_gaussian(model, rays, start, basis, normal, "O", max_phase_step=.03,
                                   max_spacing_m=150., **options)
    metrics = {}
    for name, previous, current in (("fine", old, fine), ("coarse", old_coarse, coarse)):
        for key in ("planes_m", "samples_relative_m", "fields_ecef", "Q", "Z_rad_m2",
                    "amplitude_sqrtW_m", "beam_power_W", "connection_integral"):
            difference = float(np.max(abs(previous[key]-current[key])))
            metrics[f"{name}_{key}_max_abs_difference"] = difference
            if not np.allclose(previous[key], current[key], rtol=1.e-12, atol=1.e-12):
                raise AssertionError(f"{name} {key} changed during flux-only refresh")
        difference = float(np.max(abs(previous["normal_flux"]-current["maxwell_bilinear_flux"])))
        metrics[f"{name}_old_flux_vs_bilinear_max_abs_difference"] = difference
        if difference > 1.e-10:
            raise AssertionError("previous flux is not the preserved Maxwell bilinear")
        flux = current["normal_flux"]
        metrics[f"{name}_normal_poynting_min_W_m2"] = float(np.min(flux))
        metrics[f"{name}_normal_poynting_max_W_m2"] = float(np.max(flux))
        metrics[f"{name}_bilinear_plus_four_poynting_max_abs"] = float(
            np.max(abs(current["maxwell_bilinear_flux"]+4.*flux)))
        if np.max(abs(flux-1.)) > 1.e-10 or metrics[f"{name}_bilinear_plus_four_poynting_max_abs"] > 1.e-10:
            raise AssertionError("incorrect modal Poynting or Maxwell bilinear flux")
    for name in ("natural_beam.npz", "natural_beam_coarse.npz"):
        backup = base/(name.removesuffix(".npz")+"_before_poynting_fix.npz")
        if backup.exists():
            raise FileExistsError(f"refusing to overwrite baseline {backup}")
        shutil.copy2(base/name, backup)
    metadata = {key: value for key, value in old.items() if key not in fine}
    np.savez_compressed(base/"natural_beam.npz", **fine, **metadata)
    np.savez_compressed(base/"natural_beam_coarse.npz", **coarse)
    summary_path = base/"summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["normal_flux_definition"] = "0.5 Re(E cross conjugate(H)) dot normal, W/m^2, unit-normalized modal E/H"
    summary["maxwell_bilinear_flux_definition"] = "Re(F^H (dD/dk_normal) F); used internally for transport"
    summary["flux_refresh"] = "recomputed from stored nine AH rays, without ray tracing"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    metrics["normal_flux_definition"] = summary["normal_flux_definition"]
    metrics["old_flux_definition"] = summary["maxwell_bilinear_flux_definition"]
    metrics["ah_retraced"] = False
    metrics["historical_npz_note"] = ("Pre-fix snapshots and other historical diagnostic NPZ files retain "
                                      "their old normal_flux Maxwell bilinear; they are not refreshed.")
    (base/"poynting_refresh.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(metrics, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
