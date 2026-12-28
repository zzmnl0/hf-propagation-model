"""Trace a controlled spherical AH branch and inspect its local turn geometry."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.constants import c

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.ne_provider_geocentric import ChapmanGeocentricNeProvider3D  # noqa: E402
from models.ray_tracer_ah_3d_ecef import (  # noqa: E402
    group_velocity_ah3d_ecef, trace_ray_ah3d_ecef,
)
from models.vector_pe_3d import cold_plasma_dielectric_tensor, dielectric_tensor_local  # noqa: E402
from ray_wave_oneway.full_field_turns import full_field_turns  # noqa: E402
from ray_wave_oneway.local_wave import MediumSnapshot, modal_ports  # noqa: E402
from ray_wave_oneway.parameterized_incident import _model  # noqa: E402
from ray_wave_oneway.parameterized_incident_config import ParameterizedIncidentCase  # noqa: E402


def _point_at_height(position, wavevector, times, heights, level, start, end):
    segment = np.flatnonzero((heights[start:end]-level)*(heights[start+1:end+1]-level) <= 0.)
    if len(segment) == 0:
        raise ValueError("requested window height is not crossed")
    i = int(start+segment[0])
    weight = float((level-heights[i])/(heights[i+1]-heights[i]))
    return ((1.-weight)*position[i]+weight*position[i+1],
            (1.-weight)*wavevector[i]+weight*wavevector[i+1],
            float((1.-weight)*times[i]+weight*times[i+1]))


def _local_diagnostic(model, case, point, wavevector, group_time):
    radial = point/np.linalg.norm(point)
    tangent = wavevector-radial*np.dot(radial, wavevector)
    u = tangent/np.linalg.norm(tangent)
    basis = np.column_stack((radial, u, np.cross(radial, u)))
    field = model.geomagnetic_provider.get_B_ecef_T(point, t=case.medium_time_s)
    frequency = case.frequency_mhz*1.e6
    omega = 2*np.pi*frequency
    coefficient = model.plasma_coefficient
    ne = model._Ne(point, case.medium_time_s)
    x = coefficient*ne/frequency**2
    eps0 = dielectric_tensor_local(cold_plasma_dielectric_tensor(
        omega, 0., field, 0., plasma_coefficient=coefficient), basis)
    eps1 = dielectric_tensor_local(cold_plasma_dielectric_tensor(
        omega, frequency**2/coefficient, field, 0., plasma_coefficient=coefficient), basis)
    slope = eps1-eps0
    resonance = float((-eps0[0, 0]/slope[0, 0]).real)
    try:
        roots, _ = full_field_turns(eps0, slope, omega, np.linalg.norm(tangent)/1000.,
                                    0., x, resonance)
        turn = {"status": "ok", "turn_X": list(map(float, roots))}
    except ValueError as exc:
        turn = {"status": "unavailable", "reason": str(exc)}
    return {"position_ecef_km": point.tolist(), "k_ecef_rad_km": wavevector.tolist(),
            "group_time_s": group_time, "height_km": float(np.linalg.norm(point)-case.earth_radius_km),
            "Ne_m3": float(ne), "B_suv_T": (basis.T@field).tolist(), "X": float(x),
            "resonance_X": resonance, "tangential_k_over_k0": float(np.linalg.norm(tangent)/1000./(omega/c)),
            "local_planar_turn_diagnostic": turn}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--elevation-deg", type=float, default=70.)
    parser.add_argument("--branch", choices=("O", "X"), default="O")
    args = parser.parse_args()
    case = replace(ParameterizedIncidentCase(), frequency_mhz=8., elevation_deg=args.elevation_deg)
    provider = ChapmanGeocentricNeProvider3D(case.earth_radius_km, foF2_MHz=case.fof2_mhz,
                                             hmF2_km=case.hmf2_km, ymF2_km=case.ymf2_km)
    model = _model(case, provider, args.branch)
    started = time.perf_counter()
    ray = trace_ray_ah3d_ecef(model, tx_lat_deg=case.tx_lat_deg, tx_lon_deg=case.tx_lon_deg,
                              tx_height_km=0., elevation_deg=case.elevation_deg,
                              bearing_deg=case.bearing_deg, h_stop_km=500., max_path_km=1600.,
                              profile="research")
    p, k = ray["trajectory_ecef_km"], ray["wavevector_ecef_km^-1"]
    times = ray["trajectory_group_time_s"]
    heights = np.linalg.norm(p, axis=1)-case.earth_radius_km
    apex = int(np.argmax(heights))
    up = _point_at_height(p, k, times, heights, 230., 0, apex)
    down = _point_at_height(p, k, times, heights, 230., apex, len(heights)-1)
    velocity = group_velocity_ah3d_ecef(np.r_[p[apex], k[apex], times[apex]], model,
                                       t=case.medium_time_s)
    along = velocity/np.linalg.norm(velocity)
    field = model.geomagnetic_provider.get_B_ecef_T(p[apex], t=case.medium_time_s)
    v = field-along*np.dot(along, field)
    v /= np.linalg.norm(v)
    basis = np.column_stack((along, np.cross(v, along), v))
    snapshot = MediumSnapshot.from_ah_model(model, p[apex], case.medium_time_s)
    local_kt = basis[:, 1:].T@k[apex]/1000.
    cap = {"group_velocity_norm_m_s": float(1000.*np.linalg.norm(velocity)),
           "group_radial_fraction": float(np.dot(along, p[apex]/np.linalg.norm(p[apex])))}
    try:
        ports = modal_ports(snapshot, basis, *local_kt)
        cap["forward_labels"] = [x.label for x in ports.forward]
        cap["mode_gap_rad_m"] = float(abs(ports.forward[0].k_suv_rad_m[0]-ports.forward[1].k_suv_rad_m[0]))
        cap["port_k_match_rad_m"] = float(min(np.linalg.norm(x.k_ecef_rad_km-k[apex])/1000.
                                                for x in ports.forward))
        cap["status"] = "propagating"
    except ValueError as exc:
        cap.update(status="unavailable", reason=str(exc))
    out = Path(__file__).resolve().parents[1]/"output2/ray_wave_oneway/s4/s4r_geometry_probe"
    out.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.branch.lower()}_{args.elevation_deg:g}deg"
    np.savez_compressed(out/(prefix+"_ray.npz"), position_ecef_km=p, wavevector_ecef_rad_km=k,
                        group_time_s=times, path_km=ray["trajectory_geom_path_km"],
                        apex_ray_frame=basis)
    summary = {"case": asdict(case), "branch": args.branch, "termination": ray["termination_status"],
               "apex_height_km": float(heights[apex]), "landing_ecef_km": p[-1].tolist(),
               "tau_ms": ray["tau_ms"], "up": _local_diagnostic(model, case, *up),
               "down": _local_diagnostic(model, case, *down),
               "window_separation_km": float(np.linalg.norm(down[0]-up[0])),
               "apex_ray_frame": cap, "runtime_s": time.perf_counter()-started}
    (out/(prefix+"_summary.json")).write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print("S4r geometry probe saved", flush=True)


if __name__ == "__main__":
    main()
