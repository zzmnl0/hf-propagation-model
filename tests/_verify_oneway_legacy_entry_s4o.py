"""Exercise the legacy S4m entry point with caches copied to an S4o directory."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ray_wave_oneway.parameterized_transport as transport


def main():
    frozen = transport.OUT
    destination = frozen.parent / "s4o" / "legacy_entry_replay"
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("o_blocks.npz", "o_blocks.meta.json"):
        shutil.copy2(frozen / name, destination / name)
    for name in ("o_full_beams", "o_full_beams_9r"):
        shutil.copytree(frozen / name, destination / name, dirs_exist_ok=True)
    transport.OUT = destination
    success = transport.run_parameterized_transport(branches=("O",))
    with np.load(frozen / "o_full_fields.npz", allow_pickle=False) as previous, \
            np.load(destination / "o_full_fields.npz", allow_pickle=False) as current:
        names = [k for k in previous.files if k in current.files and
                 any(k.startswith(x+"_") for x in ("exact", "auto", "five", "noexit", "nomatch", "linear"))]
        differences = {name: float(np.linalg.norm(current[name]-previous[name]) /
                                   max(np.linalg.norm(previous[name]), 1e-30)) for name in names}
    summary = json.loads((destination / "summary_o.json").read_text(encoding="utf-8"))
    result = {"format": "s4o_legacy_entry_v1", "entry_success": bool(success),
              "numerical_status": summary["numerical_status"],
              "compared_field_count": len(differences), "field_relative_errors": differences,
              "status": "PASS" if success and len(differences) == 18 and
              max(differences.values()) <= 1e-12 else "FAIL",
              "frozen_inputs": "read only; blocks and beam files copied into S4o output"}
    (destination.parent / "legacy_entry_validation.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    print("S4o legacy O entry:", result["status"], "fields", len(differences),
          "max relative", max(differences.values()))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
