"""Controlled ECEF AH Gaussian transport across a radial ray apex.

The 1 W finite source is prescribed at the ascending 230 km plane. This
component is not yet a ground-source/ground-receiver scattering link.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np

from models.ne_provider_geocentric import ChapmanGeocentricNeProvider3D
from models.ray_tracer_ah_3d_ecef import group_velocity_ah3d_ecef, trace_ray_ah3d_ecef
from .ecef_gaussian import (phase_resolved_planes, recover_ray_history,
                            trace_canonical_gaussian)
from .parameterized_incident import _model
from .parameterized_incident_config import ParameterizedIncidentCase

OUT = Path(__file__).resolve().parents[1]/"output2/ray_wave_oneway/s4/s4r_ecef_gaussian"


def run_ecef_gaussian_case():
    case = replace(ParameterizedIncidentCase(), frequency_mhz=8., elevation_deg=70.)
    provider = ChapmanGeocentricNeProvider3D(case.earth_radius_km, foF2_MHz=case.fof2_mhz,
                                             hmF2_km=case.hmf2_km, ymF2_km=case.ymf2_km)
    model = _model(case, provider, "O")
    started = time.perf_counter()
    print("S4r tracing spherical AH O reference", flush=True)
    ray = trace_ray_ah3d_ecef(model, tx_lat_deg=case.tx_lat_deg, tx_lon_deg=case.tx_lon_deg,
                              tx_height_km=0., elevation_deg=case.elevation_deg,
                              bearing_deg=case.bearing_deg, h_stop_km=500., max_path_km=1600.,
                              profile="research")
    if ray["termination_status"] != "ground":
        raise RuntimeError("controlled AH reference did not reach ground")
    position, wavevector = ray["trajectory_ecef_km"], ray["wavevector_ecef_km^-1"]
    heights = np.linalg.norm(position, axis=1)-case.earth_radius_km
    apex = int(np.argmax(heights))
    start_i = int(np.argmin(abs(heights[:apex]-230.)))
    end_i = apex+int(np.argmin(abs(heights[apex:]-200.)))
    velocity = group_velocity_ah3d_ecef(
        np.r_[position[apex], wavevector[apex], ray["trajectory_group_time_s"][apex]],
        model, t=case.medium_time_s)
    s = velocity/np.linalg.norm(velocity)
    field = model.geomagnetic_provider.get_B_ecef_T(position[apex], t=case.medium_time_s)
    v = field-s*np.dot(field, s)
    v /= np.linalg.norm(v)
    basis = np.column_stack((s, np.cross(v, s), v))
    start, target = position[start_i], position[end_i]
    tangent = basis[:, 1:].T@wavevector[start_i]/1000.
    distance = float((target-start)@s*1000.)
    print("S4r tracing nine independent canonical AH rays", flush=True)
    options = dict(waist_m=8000., power_W=1., neighbor_m=30.,
                   momentum_step_rad_m=1.e-6, max_step_km=.5,
                   medium_time_s=case.medium_time_s)
    initial = trace_canonical_gaussian(model, start, basis, tangent, "O", distance,
                                       plane_samples=101, **options)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT/"canonical_beam_raw_rays.npz", **initial,
                        basis_suv_ecef=basis, start_ecef_km=start,
                        target_ecef_km=target)
    rays = recover_ray_history(initial)
    common = dict(waist_m=options["waist_m"], neighbor_m=options["neighbor_m"],
                  momentum_step_rad_m=options["momentum_step_rad_m"])
    planes = phase_resolved_planes(rays, start, basis, distance, max_phase_step=.06,
                                   max_plane_spacing_m=300., **common)
    print(f"S4r resolving Gaussian focus on {len(planes)} planes", flush=True)
    coarse = trace_canonical_gaussian(model, start, basis, tangent, "O", distance,
                                      ray_history=rays, plane_positions_m=planes, **options)
    fine_planes = phase_resolved_planes(rays, start, basis, distance, max_phase_step=.03,
                                        max_plane_spacing_m=150., **common)
    print(f"S4r verifying Gaussian focus on {len(fine_planes)} planes", flush=True)
    beam = trace_canonical_gaussian(model, start, basis, tangent, "O", distance,
                                    ray_history=rays, plane_positions_m=fine_planes, **options)
    output_phase = float(beam["samples"][0, -1, 7])
    output_center_field = beam["amplitude_sqrtW_m"][-1]*np.exp(1j*output_phase)*beam["fields_ecef"][0, -1]
    sign_changes = int(np.count_nonzero(beam["det_A"][:-1]*beam["det_A"][1:] < 0.))
    summary = {
        "scope": "one O-mode 1 W Gaussian on ascending local plane through spherical AH apex to descending local plane; no scattering or ground RX",
        "case": asdict(case), "branch": "O", "source_power_W": 1., "source_waist_m": 8000.,
        "source_plane_ecef_km": start.tolist(), "target_plane_ecef_km": target.tolist(),
        "basis_suv_ecef": basis.tolist(), "reference_apex_height_km": float(heights[apex]),
        "reference_ground_ecef_km": position[-1].tolist(), "reference_termination": ray["termination_status"],
        "reference_tau_ms": ray["tau_ms"], "start_height_km": float(heights[start_i]),
        "end_height_km": float(heights[end_i]), "distance_m": distance,
        "endpoint_difference_km": float(np.linalg.norm(beam["samples"][0, -1, :3]-target)),
        "det_A_sign_changes": sign_changes,
        "min_abs_real_jacobian_det": float(np.min(abs(beam["det_A"]))),
        "min_real_jacobian_singular_values": np.min(beam["singular_A"], axis=0).tolist(),
        "min_complex_det_Q_abs": float(np.min(abs(np.linalg.det(beam["Q"])))),
        "max_det_Q_phase_step_rad": float(np.max(abs(np.diff(beam["log_det_Q"].imag)))),
        "phase_resolved_planes": len(planes), "phase_refined_planes": len(fine_planes),
        "endpoint_amplitude_refinement_relative": float(abs(
            coarse["amplitude_sqrtW_m"][-1]-beam["amplitude_sqrtW_m"][-1])
            /abs(beam["amplitude_sqrtW_m"][-1])),
        "end_gouy_phase_rad": float(-.5*beam["log_det_Q"][-1].imag),
        "polarization_integral_real": float(beam["connection_integral"][-1].real),
        "polarization_integral_imag": float(beam["connection_integral"][-1].imag),
        "power_min_W": float(np.min(beam["beam_power_W"])),
        "power_max_W": float(np.max(beam["beam_power_W"])),
        "max_symplectic_residual": float(np.max(beam["symplectic_residual"])),
        "min_mode_gap_rad_m": float(np.min(beam["mode_gap_rad_m"])),
        "max_mode_wave_error_rad_m": float(beam["max_mode_wave_error_rad_m"]),
        "max_ray_shell_residual": float(beam["max_ray_shell_residual"]),
        "output_action_rad": output_phase, "runtime_s": time.perf_counter()-started,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT/"canonical_beam_coarse.npz", **coarse)
    np.savez_compressed(OUT/"canonical_beam.npz", **beam, basis_suv_ecef=basis,
                        start_ecef_km=start, target_ecef_km=target,
                        output_center_field_ecef=output_center_field,
                        reference_position_ecef_km=position,
                        reference_wavevector_ecef_rad_km=wavevector)
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print("S4r ECEF Gaussian component saved", flush=True)
    return summary
