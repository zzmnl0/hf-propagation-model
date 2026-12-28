"""Check finite-body window boundaries against a larger same-spacing domain."""

from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.ecef_dynamic_ground import OUT, _metric, _point, _z, moving_body  # noqa: E402
from ray_wave_oneway.ecef_wideband_ground import run_frequency  # noqa: E402


def main():
    rows = []
    for t in (-20., 0., 20.):
        base = _point(8_000_000, t, 101, 9)["actual"]
        enlarged = run_frequency(8., grid=121, slices=9, extent_factor=5.4,
                                  fixed_body=moving_body(t), write_result=False)
        metrics = {key: _metric(_z(base[key]), _z(enlarged[key]))
                   for key in ("H_bg", "DeltaH", "H_total")}
        rows.append({"slow_time_s": t, "base_grid": [101, 9], "base_extent_factor": 4.5,
                     "enlarged_grid": [121, 9], "enlarged_extent_factor": 5.4,
                     "metrics": metrics, "base_edge_body_max": base["window_edge_body_max"],
                     "base_edge_incident_relative_max": base["window_edge_incident_relative_max"]})
    passed = all(v["pass"] for row in rows for v in row["metrics"].values())
    result = {"frequency_hz": 8_000_000, "same_grid_spacing": True, "passed": passed, "checks": rows}
    (OUT/"domain_check.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not passed:
        raise ValueError("enlarged-domain physical response check failed")
    print("PASS: moving-body finite-domain check")


if __name__ == "__main__":
    main()
