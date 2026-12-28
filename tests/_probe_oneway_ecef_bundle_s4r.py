"""Test real 70-degree O bundle from the scatter height across the apex."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.ne_provider_geocentric import ChapmanGeocentricNeProvider3D  # noqa: E402
from ray_wave_oneway.ecef_selected_mode import selected_forward_mode  # noqa: E402
from ray_wave_oneway.parameterized_incident import _model  # noqa: E402
from ray_wave_oneway.parameterized_incident_config import ParameterizedIncidentCase  # noqa: E402
from ray_wave_oneway.ray_bundle_transport import trace_bundle  # noqa: E402


def main():
    out = Path(__file__).resolve().parents[1]/"output2/ray_wave_oneway/s4/s4r_geometry_probe"
    with np.load(out/"o_70deg_ray.npz") as saved:
        p = saved["position_ecef_km"]
        k = saved["wavevector_ecef_rad_km"]
        basis = saved["apex_ray_frame"]
    heights = np.linalg.norm(p, axis=1)-6371.
    apex = int(np.argmax(heights))
    start_i = int(np.argmin(abs(heights[:apex]-230.)))
    end_i = apex+int(np.argmin(abs(heights[apex:]-200.)))
    start, target = p[start_i], p[end_i]
    tangent = basis[:, 1:].T @ k[start_i]/1000.
    distance = float((target-start) @ basis[:, 0] * 1000.)
    case = replace(ParameterizedIncidentCase(), frequency_mhz=8., elevation_deg=70.)
    provider = ChapmanGeocentricNeProvider3D(case.earth_radius_km, foF2_MHz=case.fof2_mhz,
                                             hmF2_km=case.hmf2_km, ymF2_km=case.ymf2_km)
    model = _model(case, provider, "O")
    started = time.perf_counter()
    print("S4r O-mode five-ray bundle across radial apex", flush=True)
    try:
        bundle = trace_bundle(model, start, basis, tangent, "O", distance,
                              neighbor_m=30., plane_samples=17, max_step_km=.5,
                              selected_mode_solver=selected_forward_mode)
    except (ValueError, RuntimeError) as exc:
        summary = {"status": "failed", "reason": str(exc),
                   "distance_m": distance, "runtime_s": time.perf_counter()-started}
        (out/"o_70deg_bundle_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        raise
    singular = np.linalg.svd(bundle["jacobian"], compute_uv=False)
    summary = {"status": "computed", "distance_m": distance,
               "start_height_km": float(heights[start_i]), "end_height_km": float(heights[end_i]),
               "endpoint_difference_km": float(np.linalg.norm(bundle["samples"][0, -1, :3]-target)),
               "min_jacobian_det": float(np.min(bundle["determinant"])),
               "min_jacobian_singular_values": np.min(singular, axis=0).tolist(),
               "max_jacobian_singular_values": np.max(singular, axis=0).tolist(),
               "min_mode_gap_rad_m": float(np.min(bundle["mode_gap_rad_m"])),
               "max_adiabatic_indicator": float(np.max(bundle["adiabatic_indicator"])),
               "max_shell_residual": float(bundle["max_ray_shell_residual"]),
               "max_neighbor_eikonal_error_rad": float(np.max(abs(bundle["eikonal_neighbor_error_rad"]))),
               "max_hessian_antisymmetry": float(np.max(bundle["hessian_antisymmetry"])),
               "runtime_s": time.perf_counter()-started}
    np.savez_compressed(out/"o_70deg_bundle.npz", **bundle, basis_suv_ecef=basis,
                        start_ecef_km=start, target_ecef_km=target)
    (out/"o_70deg_bundle_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print("S4r O-mode bundle probe saved", flush=True)


if __name__ == "__main__":
    main()
