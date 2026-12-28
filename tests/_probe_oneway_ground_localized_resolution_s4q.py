"""Same-domain spectral and material-grid refinement for S4q."""
from __future__ import annotations

import gc
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.ground_localized_full_b import (  # noqa: E402
    GroundPeriodicCase, LocalizedCase, _evaluate, _gaussian_reference, _summary_level,
)


def _complex(item):
    return complex(item["real"], item["imag"])


def _compare(a, b):
    return {name: abs(_complex(a[name])-_complex(b[name])) / max(abs(_complex(b[name])), 1.e-30)
            for name in ("H_bg", "H_total", "H_delta")}


def main():
    root = Path(__file__).resolve().parents[1] / "output2/ray_wave_oneway/s4"
    reference_path = root / "s4q_domain_probe_150km_n29_m59/summary.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))["level"]
    case, config = GroundPeriodicCase(), LocalizedCase()
    rx, direct_h, _ = _gaussian_reference(case)
    cache, levels = {}, []
    started = time.perf_counter()
    for samples in (55, 83):
        print(f"150 km, spectrum 27, material {samples}", flush=True)
        result = _evaluate(case, config, 150000., 27, samples, rx, direct_h, cache)
        levels.append(_summary_level(result))
        del result
        gc.collect()
    summary = {"input_contract": {"case": asdict(case), "localized_case": asdict(config),
                                   "receiver_offset_uv_m": rx.tolist(),
                                   "H_direct_nonperiodic": {"real": float(direct_h.real),
                                                             "imag": float(direct_h.imag),
                                                             "abs": float(abs(direct_h))}},
               "levels": levels,
               "material_55_to_83_relative": _compare(levels[0], levels[1]),
               "spectrum_27_to_29_relative": _compare(levels[0], reference),
               "reference_path": str(reference_path), "runtime_s": time.perf_counter()-started}
    out = root / "s4q_resolution_probe_150km"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
