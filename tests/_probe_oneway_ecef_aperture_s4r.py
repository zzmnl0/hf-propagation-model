"""Compare finite-offset AH rays with the central canonical ray map.

This is a diagnostic for the local Gaussian approximation, not a receiver
calculation.  The 8 km case remains recorded even if a narrower case is used.
"""

from __future__ import annotations
from dataclasses import replace
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.ne_provider_geocentric import ChapmanGeocentricNeProvider3D  # noqa: E402
from ray_wave_oneway.ah_adapter import trace_to_plane  # noqa: E402
from ray_wave_oneway.ecef_selected_mode import selected_forward_mode  # noqa: E402
from ray_wave_oneway.local_wave import MediumSnapshot  # noqa: E402
from ray_wave_oneway.parameterized_incident import _model  # noqa: E402
from ray_wave_oneway.parameterized_incident_config import ParameterizedIncidentCase  # noqa: E402


def main():
    out = Path(__file__).resolve().parents[1]/"output2/ray_wave_oneway/s4/s4r_ecef_gaussian"
    data = np.load(out/"canonical_beam_initial_101_planes.npz")
    start = data["start_ecef_km"]
    basis = data["basis_suv_ecef"]
    center = data["samples"][0, -1]
    p0 = data["p_rad_m"][0, 0]
    a, c = data["A"][-1], data["C"][-1]
    hessian = c@np.linalg.inv(a)
    distance = float(data["planes_m"][-1])
    target = start+basis[:, 0]*distance/1000.
    case = replace(ParameterizedIncidentCase(), frequency_mhz=8., elevation_deg=70.)
    provider = ChapmanGeocentricNeProvider3D(case.earth_radius_km, foF2_MHz=case.fof2_mhz,
                                             hmF2_km=case.hmf2_km, ymF2_km=case.ymf2_km)
    model = _model(case, provider, "O")
    records, history = [], {}
    for index, offset_m in enumerate((2000., -2000., 4000., -4000., 8000., -8000.)):
        offset = np.array([0., offset_m])
        point = start+basis[:, 1:]@offset/1000.
        record = {"offset_m": offset.tolist(),
                  "source_height_km": float(np.linalg.norm(point)-case.earth_radius_km),
                  "source_Ne_m3": float(provider.get_Ne_ecef(point, case.earth_radius_km,
                                                               t=case.medium_time_s))}
        try:
            snapshot = MediumSnapshot.from_ah_model(model, point, case.medium_time_s)
            port, gap = selected_forward_mode(snapshot, basis, p0, "O")
            record["source_mode_gap_rad_m"] = float(gap)
            ray = trace_to_plane(model, point, port.k_ecef_rad_km, target, basis[:, 0],
                                 max_path_km=3.*distance/1000.+.1, direction=1,
                                 medium_time_s=case.medium_time_s, max_step_km=.5)
            record["termination"] = ray["termination_status"]
            if ray["termination_status"] == "receiver_plane_crossed":
                endpoint = ray["trajectory_ecef_km"][-1]
                q = basis[:, 1:].T@((endpoint-center[:3])*1000.)
                p = basis[:, 1:].T@ray["wavevector_ecef_rad_km"][-1]/1000.
                predicted_q = a@offset
                predicted_p = center[3:6]@basis[:, 1:]+c@offset
                action = ray["action_rad"][-1]+p0@offset
                quadratic = center[7]+(center[3:6]@basis[:, 1:])@q+.5*q@hessian@q
                record.update({"endpoint_delta_q_m": q.tolist(),
                               "linear_delta_q_m": predicted_q.tolist(),
                               "position_error_m": float(np.linalg.norm(q-predicted_q)),
                               "position_error_relative": float(np.linalg.norm(q-predicted_q)/np.linalg.norm(predicted_q)),
                               "momentum_error_rad_m": float(np.linalg.norm(p-predicted_p)),
                               "quadratic_wavefront_phase_error_rad": float(action-quadratic),
                               "endpoint_height_km": float(np.linalg.norm(endpoint)-case.earth_radius_km),
                               "shell_residual": float(ray["max_normalized_dispersion_residual"])})
                for name in ("trajectory_ecef_km", "wavevector_ecef_rad_km", "group_time_s", "action_rad"):
                    history[f"ray_{index}_{name}"] = ray[name]
        except (ValueError, RuntimeError) as exc:
            record["error"] = str(exc)
        records.append(record)
        print(json.dumps(record, allow_nan=False), flush=True)
    (out/"finite_aperture_probe.json").write_text(json.dumps(records, indent=2, allow_nan=False), encoding="utf-8")
    np.savez_compressed(out/"finite_aperture_rays.npz", **history)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
