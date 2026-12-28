"""Check pending/final S4j reference-state handling without wave solves."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.joint_delay_doppler import (GRID7_FORMAT, GRID7_REQUIRED_LIMITS, N_TIME,
    UNIQUE_COUNT, _reference_state, _stage_status)


def main():
    base = {"base": {"value": 0., "limit": 1., "pass": True}}
    with tempfile.TemporaryDirectory(prefix="s4j_status_") as temp:
        path = Path(temp)
        pending, values = _reference_state(path)
        assert pending == "PENDING_REFERENCE" and values == {}
        assert _stage_status(base, pending) == "PENDING_REFERENCE"
        failed_base = {"base": {"value": 2., "limit": 1., "pass": False}}
        assert _stage_status(failed_base, pending) == "FAIL"
        assert _stage_status(failed_base, "PASS") == "FAIL"
        validation = {"status": "PASS", "metrics": {
            name: {"value": 0., "limit": limit, "pass": True} for name, limit in GRID7_REQUIRED_LIMITS.items()}}
        (path / "validation.json").write_text(json.dumps(validation), encoding="utf-8")
        (path / "manifest.json").write_text(json.dumps({"format": GRID7_FORMAT, "frequency_count": 128,
            "unique_time_count": UNIQUE_COUNT, "time_count": N_TIME}), encoding="utf-8")
        np.savez(path / "observables.npz", frequency_hz=10e6+312.5*(np.arange(0, 256, 2)-128),
                 unique_slow_time_s=np.arange(UNIQUE_COUNT)*.25,
                 slow_time_s=np.arange(N_TIME)*.25, grid7_J=np.zeros((128, UNIQUE_COUNT, 2, 2)))
        state, values = _reference_state(path)
        assert state == "PASS" and len(values) == len(GRID7_REQUIRED_LIMITS)
        assert _stage_status(base, state) == "PASS"
        stale, _ = _reference_state(path, {"frequency_hz": np.zeros(128)})
        assert stale == "FAIL"
        bad = next(iter(validation["metrics"]))
        validation["metrics"][bad]["value"] = 2*validation["metrics"][bad]["limit"]
        (path / "validation.json").write_text(json.dumps(validation), encoding="utf-8")
        state, _ = _reference_state(path)
        assert state == "FAIL" and _stage_status(base, state) == "FAIL"
    print("PASS pending/reference/failure status branches")
    return 0


if __name__ == "__main__":
    sys.exit(main())
