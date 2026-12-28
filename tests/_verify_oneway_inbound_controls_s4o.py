"""Actual Ne inbound: joint refinement and real window-edge ray checks."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ray_wave_oneway.ah_adapter import trace_to_plane
from ray_wave_oneway.galerkin import midpoint_grid
from ray_wave_oneway.local_wave import MediumSnapshot, modal_ports
from ray_wave_oneway.parameterized_incident import _model, _providers
from ray_wave_oneway.ray_bundle_transport import select_mode
from ray_wave_oneway.source_incident import OUT, reconstruct_incident, run_incident_bundle, source_geometry
from ray_wave_oneway.source_incident_config import SourceIncidentCase


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k].copy() for k in data.files}


def relative(a, b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b), 1e-30))


def refinement_control(case, initial):
    background, model, basis, _, start, target, distance = source_geometry(case)
    del background
    old, old_refined = load(OUT/"inbound/O_bundle.npz"), load(OUT/"inbound/O_refined.npz")
    fine, fine_refined = run_incident_bundle(case, model, start, basis, distance, "O", initial,
                                             neighbor_m=15., plane_samples=121, max_step_km=.125)
    u, v = midpoint_grid(case.transport_level[1], case.transport_level[3])
    uu, vv = np.meshgrid(u, v, indexing="ij")
    query = np.column_stack((uu.ravel(), vv.ravel()))
    old_field, _ = reconstruct_incident(case, model, basis, target, old, old_refined, initial, "O", query)
    fine_field, _ = reconstruct_incident(case, model, basis, target, fine, fine_refined, initial, "O", query)
    errors = {"electric_relative": relative(old_field[:, :3], fine_field[:, :3]),
              "magnetic_relative": relative(old_field[:, 3:], fine_field[:, 3:]),
              "hessian_max_absolute_rad_m2": float(np.max(np.abs(
                  old["hessian_rad_m2"][-1]-fine["hessian_rad_m2"][-1]))),
              "determinant_absolute": float(abs(old["determinant"][-1]-fine["determinant"][-1])),
              "max_eikonal_fine_rad": float(np.max(np.abs(fine["eikonal_neighbor_error_rad"])))}
    return "refinement", {"query_uv_m": query, "coarse_eh_ecef": old_field,
                          "fine_eh_ecef": fine_field, "fine_bundle": fine,
                          "fine_refined": fine_refined, "errors": errors}


def edge_control(case, initial):
    background, _, basis, _, start, target, distance = source_geometry(case)
    result = {}
    raw = {}
    for label in ("O", "X"):
        model = _model(case, background, label)
        bundle = load(OUT/f"inbound/{label}_bundle.npz")
        jac = bundle["jacobian"][-1]
        qc = bundle["uv_m"][0, -1]
        h_end = bundle["hessian_rad_m2"][-1]
        kt_end = basis[:, 1:].T @ bundle["samples"][0, -1, 3:6]
        target_q = np.array([(u, v) for u in (-200., 200.) for v in (-240., 240.)])
        input_q = (target_q-qc) @ np.linalg.inv(jac).T
        endpoints, phase_errors, shell = [], [], []
        for wanted, q0 in zip(target_q, input_q):
            point = start+basis[:, 1:] @ q0/1000.
            kt0 = initial["tangent_rad_m"]+initial["hessian_rad_m2"] @ q0
            snapshot = MediumSnapshot.from_ah_model(model, point, case.medium_time_s)
            port = select_mode(modal_ports(snapshot, basis, *kt0), label)
            ray = trace_to_plane(model, point, port.k_ecef_rad_km, target, basis[:, 0],
                max_path_km=3.*distance/1000.+.1, direction=1, medium_time_s=case.medium_time_s,
                max_step_km=case.incident_max_step_km)
            if ray["termination_status"] != "receiver_plane_crossed":
                raise RuntimeError("independent edge ray did not reach the common window")
            reached = 1000.*basis[:, 1:].T @ (ray["endpoint_ecef_km"]-target)
            delta = reached-qc
            true_phase = (initial["tangent_rad_m"] @ q0 +
                          .5*q0 @ initial["hessian_rad_m2"] @ q0 + ray["action_rad"][-1])
            predicted_phase = (bundle["samples"][0, -1, 7] + kt_end @ delta + .5*delta @ h_end @ delta)
            endpoints.append(reached)
            phase_errors.append(float(np.angle(np.exp(1j*(true_phase-predicted_phase)))))
            shell.append(ray["max_normalized_dispersion_residual"])
        endpoints = np.array(endpoints)
        raw[f"{label}_requested_uv_m"] = target_q
        raw[f"{label}_initial_uv_m"] = input_q
        raw[f"{label}_actual_uv_m"] = endpoints
        raw[f"{label}_phase_errors_rad"] = np.array(phase_errors)
        result[label] = {"max_endpoint_error_m": float(np.max(np.linalg.norm(endpoints-target_q, axis=1))),
                         "max_eikonal_error_rad": float(np.max(np.abs(phase_errors))),
                         "max_ray_shell_residual": float(np.max(shell))}
    return "edges", {"arrays": raw, "errors": result}


def main():
    case = SourceIncidentCase()
    initial = load(OUT/"source_projection.npz")
    controls = {}
    with ProcessPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(refinement_control, case, initial), executor.submit(edge_control, case, initial)]
        for future in as_completed(futures):
            label, data = future.result()
            controls[label] = data
            print("S4o actual-Ne", label, data["errors"], flush=True)
    fine = controls["refinement"]
    np.savez_compressed(OUT/"inbound_refinement_fields.npz", query_uv_m=fine["query_uv_m"],
                        coarse_eh_ecef=fine["coarse_eh_ecef"], fine_eh_ecef=fine["fine_eh_ecef"])
    np.savez_compressed(OUT/"inbound_refinement_O_bundle.npz", **fine["fine_bundle"])
    np.savez_compressed(OUT/"inbound_refinement_O_nine_ray.npz", **fine["fine_refined"])
    np.savez_compressed(OUT/"inbound_edges.npz", **controls["edges"]["arrays"])
    r, e = fine["errors"], controls["edges"]["errors"]
    checks = {"joint_refinement_eh_below_5pct": max(r["electric_relative"], r["magnetic_relative"]) <= .05,
              "O_X_four_edges_below_4m": all(x["max_endpoint_error_m"] <= 4. for x in e.values()),
              "O_X_four_edges_eikonal_below_005rad": all(x["max_eikonal_error_rad"] <= .05 for x in e.values()),
              "O_X_edge_ray_shell_below_1e-8": all(x["max_ray_shell_residual"] <= 1e-8 for x in e.values())}
    summary = {"format": "s4o_actual_ne_inbound_controls_v1", "status": "PASS" if all(checks.values()) else "FAIL",
               "checks": checks, "joint_refinement": r, "real_edges": e,
               "refinement_settings": {"default": {"neighbor_m": 30., "planes": 61, "max_step_km": .25},
                   "fine": {"neighbor_m": 15., "planes": 121, "max_step_km": .125}},
               "scope": "One representative O bundle joint refinement and four target-corner rays per O/X branch."}
    (OUT/"inbound_controls_validation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
