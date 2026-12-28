"""Finite source offsets against group-normal AH canonical map."""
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
    out = Path(__file__).resolve().parents[1]/"output2/ray_wave_oneway/s4/s4r_ecef_natural"
    data = np.load(out/"natural_raw_rays.npz")
    start, target = data["start_ecef_km"], data["target_ecef_km"]
    input_basis, normal = data["input_basis_suv_ecef"], data["output_normal_ecef"]
    u = input_basis[:, 1]-normal*np.dot(normal, input_basis[:, 1])
    u /= np.linalg.norm(u)
    output_basis = np.column_stack((normal, u, np.cross(normal, u)))
    p0 = data["input_tangent_rad_m"]
    xyz = np.array([data[f"raw_ray_{i}_trajectory_ecef_km"][-1] for i in range(9)])
    k = np.array([data[f"raw_ray_{i}_wavevector_ecef_rad_km"][-1] for i in range(9)])/1000.
    q = (xyz-xyz[0])@output_basis[:, 1:]*1000.
    p = k@output_basis[:, 1:]
    a = np.stack(((q[1]-q[2])/60., (q[3]-q[4])/60.), axis=-1)
    c = np.stack(((p[1]-p[2])/60., (p[3]-p[4])/60.), axis=-1)
    hessian = c@np.linalg.inv(a)
    center_action = float(data["raw_ray_0_action_rad"][-1])
    case = replace(ParameterizedIncidentCase(), frequency_mhz=8., elevation_deg=70.)
    provider = ChapmanGeocentricNeProvider3D(case.earth_radius_km, foF2_MHz=case.fof2_mhz,
                                             hmF2_km=case.hmf2_km, ymF2_km=case.ymf2_km)
    model = _model(case, provider, "O")
    records, saved = [], {}
    cross_axis = len(sys.argv) > 1 and sys.argv[1] == "cross"
    offsets = ((1000., 0.),) if cross_axis else ((0., 2000.), (0., -2000.), (0., 1000.), (0., -1000.))
    stem = "finite_cross_aperture" if cross_axis else "finite_aperture"
    for index, raw_offset in enumerate(offsets):
        offset = np.asarray(raw_offset, float)
        point = start+input_basis[:, 1:]@offset/1000.
        record = {"offset_m": offset.tolist(),
                  "source_height_km": float(np.linalg.norm(point)-case.earth_radius_km),
                  "source_Ne_m3": float(provider.get_Ne_ecef(point, case.earth_radius_km,
                                                               t=case.medium_time_s))}
        try:
            snapshot = MediumSnapshot.from_ah_model(model, point, case.medium_time_s)
            port, gap = selected_forward_mode(snapshot, input_basis, p0, "O")
            record["source_mode_gap_rad_m"] = float(gap)
            ray = trace_to_plane(model, point, port.k_ecef_rad_km, target, normal,
                                 max_path_km=600., direction=1, max_step_km=.5,
                                 medium_time_s=case.medium_time_s)
            record["termination"] = ray["termination_status"]
            if ray["termination_status"] == "receiver_plane_crossed":
                endpoint = ray["trajectory_ecef_km"][-1]
                delta_q = (endpoint-xyz[0])@output_basis[:, 1:]*1000.
                actual_p = ray["wavevector_ecef_rad_km"][-1]@output_basis[:, 1:]/1000.
                predicted_q = a@offset
                predicted_p = p[0]+c@offset
                actual_action = float(ray["action_rad"][-1]+p0@offset)
                predicted_action = float(center_action+p[0]@delta_q+.5*delta_q@hessian@delta_q)
                record.update({"endpoint_delta_q_m": delta_q.tolist(), "linear_delta_q_m": predicted_q.tolist(),
                               "position_error_m": float(np.linalg.norm(delta_q-predicted_q)),
                               "position_error_relative": float(np.linalg.norm(delta_q-predicted_q)/np.linalg.norm(predicted_q)),
                               "momentum_error_rad_m": float(np.linalg.norm(actual_p-predicted_p)),
                               "quadratic_wavefront_phase_error_rad": actual_action-predicted_action,
                               "endpoint_height_km": float(np.linalg.norm(endpoint)-case.earth_radius_km),
                               "shell_residual": float(ray["max_normalized_dispersion_residual"])})
                for name in ("path_km", "trajectory_ecef_km", "wavevector_ecef_rad_km", "group_time_s", "action_rad"):
                    saved[f"ray_{index}_{name}"] = ray[name]
        except (ValueError, RuntimeError) as exc:
            record["error"] = str(exc)
        records.append(record)
        (out/f"{stem}_probe.json").write_text(json.dumps(records, indent=2, allow_nan=False), encoding="utf-8")
        np.savez_compressed(out/f"{stem}_rays.npz", **saved)
        print(json.dumps(record, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
