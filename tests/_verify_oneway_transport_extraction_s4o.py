"""Read-only S4m O/300m replay of the extracted S4o receiver computation."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ray_wave_oneway.parameterized_incident import _model, _model_for_branch, _providers
from ray_wave_oneway.parameterized_receiver import OUT as REFERENCE_OUT, _incident
from ray_wave_oneway.parameterized_transport import OUT as FROZEN_OUT
from ray_wave_oneway.parameterized_transport import _face_windows, reconstruct_receiver_fields
from ray_wave_oneway.parameterized_transport_config import ParameterizedTransportCase

EVIDENCE = (Path(__file__).resolve().parents[1] / "output2" / "ray_wave_oneway" /
            "s4" / "s4o" / "receiver_extraction_validation.json")


def read_npz(path):
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in saved.files}


def relative(actual, expected):
    return float(np.linalg.norm(actual-expected) / max(np.linalg.norm(expected), 1e-30))


def main():
    case = ParameterizedTransportCase()
    background, *_ = _providers(case)
    model = _model(case, background, "O")
    models = {label: _model_for_branch(model, label) for label in ("O", "X")}
    ray, basis, _, carrier, _ = _incident(case, model, "O")
    origin = ray["endpoint_ecef_km"]
    start = origin + basis[:, 0]*case.thickness_m/1000.
    target = start + basis[:, 0]*case.extension_m/1000.
    win_exit, last = _face_windows(case, model, origin, basis, carrier)
    blocks = read_npz(FROZEN_OUT / "o_blocks.npz")
    saved_ref = read_npz(REFERENCE_OUT / f"o_{case.transport_level[0]}.npz")
    reference = {k: v for k, v in saved_ref.items() if k.startswith("template_")}
    for key in ("bg", "total", "delta"):
        reference[f"field_{key}"] = np.concatenate(
            (saved_ref[f"receiver_E_{key}"], saved_ref[f"receiver_H_{key}"]), axis=-1)
    beam_dir = FROZEN_OUT / "o_full_beams"
    refined_dir = FROZEN_OUT / "o_full_beams_9r"
    bundles = []
    for index in range(len(win_exit["indices"])):
        for label in ("O", "X"):
            path = beam_dir / f"{index:03d}_{label}.npz"
            refinement = refined_dir / path.name
            if not path.exists() or not refinement.exists():
                raise FileNotFoundError(f"O/300m complete replay requires {path} and {refinement}")
            bundles.append((index, label, read_npz(path), read_npz(refinement)))
    fields, response, diagnostics = reconstruct_receiver_fields(
        case, model, models, start, target, basis, win_exit, last, blocks, reference, bundles)
    old = read_npz(FROZEN_OUT / "o_full_fields.npz")
    old_summary = json.loads((FROZEN_OUT / "summary_o.json").read_text(encoding="utf-8"))["branches"]["O"]
    field_errors = {key: relative(value, old[key]) for key, value in fields.items()}
    response_errors = {}
    for key, ports in response.items():
        for name, value in ports.items():
            expected = complex(*old_summary["H"][key][name])
            response_errors[f"{key}_{name}"] = float(abs(value-expected))
    old_diagnostics = old_summary["transport_diagnostics"]
    diagnostic_errors = {key: float(abs(value-old_diagnostics[key]))
                         for key, value in diagnostics.items()}
    tests = {"bundle_count": len(bundles) == 162,
             "field_count": len(field_errors) == 18,
             "max_field_relative_le_1e-12": max(field_errors.values()) <= 1e-12,
             "max_response_absolute_le_1e-12": max(response_errors.values()) <= 1e-12,
             "max_diagnostic_absolute_le_1e-12": max(diagnostic_errors.values()) <= 1e-12,
             "nine_ray_count": diagnostics["nine_ray_count"] == 162}
    result = {"format": "s4o_receiver_extraction_v1", "tests": tests,
              "status": "PASS" if all(tests.values()) else "FAIL",
              "field_relative_errors": field_errors,
              "response_absolute_errors": response_errors,
              "diagnostic_absolute_errors": diagnostic_errors,
              "replay": "O branch, 300m, cached S4l reference and complete 162 five/nine-ray bundles; no frozen output written."}
    EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("S4o O/300m in-memory replay:", result["status"],
          f"{sum(tests.values())}/{len(tests)}")
    print("max field relative:", max(field_errors.values()))
    print("max response absolute:", max(response_errors.values()))
    print("max diagnostic absolute:", max(diagnostic_errors.values()))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
