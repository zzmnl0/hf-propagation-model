"""Build missing controlled S4q refinement references for the normal CLI."""
from __future__ import annotations

import gc
import json
from pathlib import Path
import time

import numpy as np

from .ground_localized_full_b import (
    _evaluate, _feedback_diagnostics, _reference_inputs, _summary_level,
)


def generate_wide_reference(root, case, config, rx, direct_h):
    """Compute the full 180 km reference and its window feedback field."""
    root = Path(root)
    out = root/"s4q_domain_probe_180km_n33_m67"
    out.mkdir(parents=True, exist_ok=True)
    print("S4q missing reference: 180km spectrum=33 material=67", flush=True)
    started = time.perf_counter()
    result = _evaluate(case, config, 180000., 33, 67, rx, direct_h, {})
    u, v, electric, magnetic, diagnostic = _feedback_diagnostics(result)
    np.savez_compressed(out/"feedback_field.npz", u_m=u, v_m=v,
                        electric=electric, magnetic=magnetic,
                        indices=result["indices"], tangent_k_rad_m=result["tangent_k_rad_m"],
                        delta_window_backward_out=(result["total"]["window_backward_out"]
                                                   - result["background"]["window_backward_out"]))
    summary = {"input_contract": _reference_inputs(case, config, rx, direct_h),
               "level": _summary_level(result),
               "window_delta_backward_edge": diagnostic["edge"],
               "window_delta_backward_peak_uv_km": diagnostic["peak_uv_km"],
               "runtime_s": time.perf_counter()-started}
    (out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def generate_resolution_reference(root, case, config, rx, direct_h):
    """Compute independent material samples at fixed 150 km, N=27."""
    out = Path(root)/"s4q_resolution_probe_150km"
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    cache, levels = {}, []
    for samples in (55, 83):
        print(f"S4q missing reference: 150km spectrum=27 material={samples}", flush=True)
        result = _evaluate(case, config, 150000., 27, samples, rx, direct_h, cache)
        levels.append(_summary_level(result))
        del result
        gc.collect()
    summary = {"input_contract": _reference_inputs(case, config, rx, direct_h),
               "levels": levels, "runtime_s": time.perf_counter()-started}
    (out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def ensure_reference_artifacts(root, case, config, rx, direct_h):
    """Generate missing inputs only; the caller validates every reused contract."""
    root = Path(root)
    wide = root/"s4q_domain_probe_180km_n33_m67"
    resolution = root/"s4q_resolution_probe_150km/summary.json"
    if not (wide/"summary.json").exists() or not (wide/"feedback_field.npz").exists():
        generate_wide_reference(root, case, config, rx, direct_h)
    if not resolution.exists():
        generate_resolution_reference(root, case, config, rx, direct_h)
