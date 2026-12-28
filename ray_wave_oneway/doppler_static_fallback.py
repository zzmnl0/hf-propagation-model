"""Rebuild the S4g 5x5 center-frequency asset without prior S4f output."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from .nonlinear_background import (_models, _physical_templates, _receiver_ports,
                                   _sample, _window_matrices)


def build_static_5(case, profile):
    models = _models(case, case.frequency_hz, profile)
    window = _window_matrices(case, models["O"], 3, 1)["windows"][0]
    templates = _physical_templates(window, _receiver_ports(case, models["O"], window))
    sample = _sample(case, profile, 5, case.frequency_hz, templates, {})
    blocks = sample["blocks"]
    max_ref = max(float(np.linalg.norm(b["R"]-b["R_full"], 2)) for b in blocks)
    max_disp = max(max(b["transport"]["max_dispersion_residual"] for b in blocks),
                   max(b["max_dispersion_residual"] for b in sample["lower_info"]))
    data = {"status": np.array("PASS" if max_ref <= 2e-3 and max_disp <= 1e-8 else "FAIL"),
            "frequencies_hz": np.array([case.frequency_hz]),
            "upper_origin_ecef_km": case.upper_origin, "receiver_origin_ecef_km": case.receiver_origin,
            "carrier_kuv_rad_m": case.carrier}
    offsets = np.array([-case.thickness_m/1000, -case.thickness_m/2000, 0.,
                        -case.thickness_m/1000-case.lower_distance_km])
    data["profile_offsets_km"] = offsets
    data["profile_Ne_m3"] = np.array([profile.ne_at_offset(float(x), t=case.medium_time_s) for x in offsets])
    for key in ("indices", "R", "R_full", "T_lower", "U", "V", "S"):
        data["grid5_"+key] = sample[key]
    data["grid5_actual_J"] = sample["actual"]["J"]
    for name in ("R_turn", "T_up", "T_down"):
        data["grid5_"+name] = np.asarray([b[name] for b in blocks])
    for name in ("match_height_km", "turn_heights_km"):
        data["grid5_"+name] = np.asarray([b["turn"][name] for b in blocks])
    for name in ("max_dispersion_residual", "max_endpoint_k_relative_error"):
        data["grid5_"+name] = np.asarray([b["transport"][name] for b in blocks])
        data["grid5_lower_"+name] = np.asarray([b[name] for b in sample["lower_info"]])
    for side in ("source", "receiver"):
        for branch, template in zip(("O", "X"), templates[side]):
            for field in ("indices", "electric", "magnetic"):
                data[f"template_{side}_{branch}_{field}"] = template[field]
    out = Path(__file__).resolve().parents[1] / "output2" / "ray_wave_oneway" / "s4" / "slow_time_doppler"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "static_5.npz", **data)
    print(f"S4g rebuilt 5x5 center asset: {data['status']}, max reflection {max_ref:.6g}, "
          f"max dispersion {max_disp:.6g}", flush=True)
    return str(data["status"]) == "PASS"
