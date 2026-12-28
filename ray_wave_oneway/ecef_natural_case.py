"""Controlled group-normal-section AH Gaussian through an ECEF apex."""
from __future__ import annotations
from dataclasses import asdict, replace
import json
from pathlib import Path
import time
import numpy as np

from models.ne_provider_geocentric import ChapmanGeocentricNeProvider3D
from models.ray_tracer_ah_3d_ecef import group_velocity_ah3d_ecef, trace_ray_ah3d_ecef
from .ecef_natural_gaussian import sample_natural_gaussian, trace_natural_rays
from .parameterized_incident import _model
from .parameterized_incident_config import ParameterizedIncidentCase

OUT = Path(__file__).resolve().parents[1]/"output2/ray_wave_oneway/s4/s4r_ecef_natural"


def run_ecef_natural_case():
    case = replace(ParameterizedIncidentCase(), frequency_mhz=8., elevation_deg=70.)
    provider = ChapmanGeocentricNeProvider3D(case.earth_radius_km, foF2_MHz=case.fof2_mhz,
                                             hmF2_km=case.hmf2_km, ymF2_km=case.ymf2_km)
    model = _model(case, provider, "O")
    started = time.perf_counter()
    print("S4r tracing natural-section AH reference", flush=True)
    ref = trace_ray_ah3d_ecef(model, tx_lat_deg=case.tx_lat_deg, tx_lon_deg=case.tx_lon_deg,
                              tx_height_km=0., elevation_deg=case.elevation_deg,
                              bearing_deg=case.bearing_deg, h_stop_km=500., max_path_km=1600.,
                              profile="research")
    if ref["termination_status"] != "ground":
        raise RuntimeError("controlled AH reference did not reach ground")
    position, k = ref["trajectory_ecef_km"], ref["wavevector_ecef_km^-1"]
    height = np.linalg.norm(position, axis=1)-case.earth_radius_km
    apex = int(np.argmax(height))
    first = int(np.argmin(abs(height[:apex]-230.)))
    last = apex+int(np.argmin(abs(height[apex:]-200.)))

    def normal(i):
        state = np.r_[position[i], k[i], ref["trajectory_group_time_s"][i]]
        value = group_velocity_ah3d_ecef(state, model, t=case.medium_time_s)
        return value/np.linalg.norm(value)
    n0, n1 = normal(first), normal(last)
    reference_u = np.array([0., 1., 0.])
    u0 = reference_u-n0*np.dot(reference_u, n0)
    u0 /= np.linalg.norm(u0)
    input_basis = np.column_stack((n0, u0, np.cross(n0, u0)))
    start, target = position[first], position[last]
    tangent = input_basis[:, 1:].T@k[first]/1000.
    options = dict(waist_m=1000., power_W=1., neighbor_m=30., momentum_step_rad_m=2.e-5,
                   medium_time_s=case.medium_time_s)
    print("S4r tracing natural-section canonical rays", flush=True)
    rays = trace_natural_rays(model, start, input_basis, tangent, target, n1, "O",
                              neighbor_m=options["neighbor_m"], momentum_step_rad_m=options["momentum_step_rad_m"],
                              medium_time_s=case.medium_time_s)
    OUT.mkdir(parents=True, exist_ok=True)
    saved = {}
    for i, ray in enumerate(rays):
        for key in ("path_km", "trajectory_ecef_km", "wavevector_ecef_rad_km", "group_time_s", "action_rad"):
            saved[f"raw_ray_{i}_{key}"] = ray[key]
        saved[f"raw_ray_{i}_shell_residual"] = ray["max_normalized_dispersion_residual"]
    np.savez_compressed(OUT/"natural_raw_rays.npz", **saved, start_ecef_km=start,
                        input_basis_suv_ecef=input_basis, output_normal_ecef=n1,
                        target_ecef_km=target, input_tangent_rad_m=tangent)
    print("S4r solving natural-section coarse Gaussian", flush=True)
    coarse = sample_natural_gaussian(model, rays, start, input_basis, n1, "O",
                                     max_phase_step=.06, max_spacing_m=300., **options)
    print("S4r solving natural-section refined Gaussian", flush=True)
    beam = sample_natural_gaussian(model, rays, start, input_basis, n1, "O",
                                   max_phase_step=.03, max_spacing_m=150., **options)
    output_field = beam["amplitude_sqrtW_m"][-1]*np.exp(1j*beam["samples_relative_m"][0, -1, 7])*beam["fields_ecef"][0, -1]
    imaginary = .5*(beam["Z_rad_m2"].imag+beam["Z_rad_m2"].imag.transpose(0, 2, 1))
    radii = np.sqrt(2./np.linalg.eigvalsh(imaginary)[:, 1])
    wave = np.linalg.norm(beam["samples_relative_m"][0, :, 3:6], axis=1)
    minimum_radius = int(np.argmin(radii))
    summary = {"scope": "local O-mode Gaussian on group-normal sections; no scatter window or ground RX",
               "case": asdict(case), "source_power_W": options["power_W"], "source_waist_m": options["waist_m"],
               "momentum_step_rad_m": options["momentum_step_rad_m"],
               "source_height_km": float(height[first]), "output_height_km": float(height[last]),
               "reference_apex_height_km": float(height[apex]), "reference_tau_ms": ref["tau_ms"],
               "source_ecef_km": start.tolist(), "target_ecef_km": target.tolist(),
               "input_basis_suv_ecef": input_basis.tolist(), "output_normal_ecef": n1.tolist(),
               "coarse_planes": len(coarse["planes_m"]), "refined_planes": len(beam["planes_m"]),
               "max_det_Q_phase_step_rad": float(np.max(abs(np.diff(beam["log_det_Q"].imag)))),
               "min_beam_radius_m": float(radii[minimum_radius]),
               "min_beam_radius_position_m": float(beam["planes_m"][minimum_radius]),
               "min_k_times_beam_radius": float(np.min(wave*radii)),
               "endpoint_amplitude_refinement_relative": float(abs(coarse["amplitude_sqrtW_m"][-1]-beam["amplitude_sqrtW_m"][-1])/abs(beam["amplitude_sqrtW_m"][-1])),
               "det_A_sign_changes": int(np.count_nonzero(beam["det_A"][:-1]*beam["det_A"][1:] < 0.)),
               "power_min_W": float(np.min(beam["beam_power_W"])), "power_max_W": float(np.max(beam["beam_power_W"])),
               "max_symplectic_residual": float(np.max(beam["symplectic_residual"])),
               "max_mode_wave_error_rad_m": float(beam["max_mode_wave_error_rad_m"]),
               "max_ray_shell_residual": float(beam["max_ray_shell_residual"]),
               "min_mode_gap_rad_m": float(np.min(beam["mode_gap_rad_m"])),
               "runtime_s": time.perf_counter()-started}
    np.savez_compressed(OUT/"natural_beam.npz", **beam, source_ecef_km=start,
                        target_ecef_km=target, input_basis_suv_ecef=input_basis,
                        output_center_field_ecef=output_field)
    np.savez_compressed(OUT/"natural_beam_coarse.npz", **coarse)
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print("S4r natural-section Gaussian saved", flush=True)
    return summary
