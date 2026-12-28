"""Per-frequency local Maxwell turning blocks for the S4i AH hybrid."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import time

import numpy as np

from .doppler_static import _ordered_state, case_profile
from .layered_reflection import layered_reflection_operator
from .wideband_assets import (ASSETS as REFERENCE_ASSETS, N_FINE, WORKERS,
                              _read_valid as reference_valid, _signature)


OUT = Path(__file__).resolve().parents[1] / "output2" / "ray_wave_oneway" / "s4" / "wideband_ah"
TURN_ASSETS = OUT / "turn_assets"
MATCH_GAP_KM = 3.0
TURN_STEP_M = 10.0
BUFFER_KM = .75


def turn_signature(case, profile):
    return (_signature(case, profile) + f":S4i_turn_v1_gap{MATCH_GAP_KM:g}"
            f"_step{TURN_STEP_M:g}_buffer{BUFFER_KM:g}")


def turn_valid(path, index, signature):
    try:
        with np.load(path, allow_pickle=False) as item:
            return bool(str(item["signature"]) == signature and int(item["index"]) == index
                        and item["R_turn"].shape == (25, 2, 2)
                        and np.all(np.isfinite(item["R_turn"]))
                        and np.all(np.isfinite(item["match_height_km"]))
                        and np.min(item["match_height_km"]) > 0
                        and np.max(item["unitarity_residual"]) < 1e-8)
    except (OSError, KeyError, ValueError, EOFError):
        return False


def _build_turn(index):
    case, profile = case_profile()
    if not reference_valid(REFERENCE_ASSETS / f"frequency_{index:03d}.npz", index,
                           _signature(case, profile)):
        raise ValueError(f"S4h physical-frequency asset {index} is missing or incompatible")
    with np.load(REFERENCE_ASSETS / f"frequency_{index:03d}.npz", allow_pickle=False) as item:
        f = float(item["frequency_hz"])
        indices, kt = item["grid5_indices"].copy(), item["grid5_kt_rad_m"].copy()
    started = time.perf_counter()
    reflection, match, turns, residuals = [], [], [], []
    forward_state, forward_k, backward_state, backward_k = [], [], [], []
    for ku, kv in kt:
        result = layered_reflection_operator(
            f, ku, kv, None, None, case.magnetic_field_v_T, case.plasma_coefficient,
            match_gap_km=MATCH_GAP_KM, evanescent_buffer_km=BUFFER_KM,
            step_m=TURN_STEP_M, ne_profile=profile)
        reflection.append(result["R"])
        match.append(result["match_height_km"])
        turns.append(result["turn_heights_km"])
        residuals.append(result["unitarity_residual"])
        state, k = _ordered_state(result["ports"].forward)
        forward_state.append(state); forward_k.append(k)
        state, k = _ordered_state(result["ports"].backward)
        backward_state.append(state); backward_k.append(k)
    if min(match) <= 0 or max(residuals) > 1e-8:
        raise ValueError(f"invalid turning ports/power at {f:g} Hz")
    target = TURN_ASSETS / f"turn_{index:03d}.npz"
    temporary = target.with_name(f"{target.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(temporary, signature=turn_signature(case, profile), index=index,
                        frequency_hz=f, indices=indices, kt_rad_m=kt, R_turn=reflection,
                        match_height_km=match, turn_heights_km=turns, unitarity_residual=residuals,
                        forward_state=forward_state, forward_k=forward_k,
                        backward_state=backward_state, backward_k=backward_k,
                        worker_wall_seconds=time.perf_counter()-started)
    os.replace(temporary, target)
    return index, f, time.perf_counter()-started


def build_turn_assets(workers=WORKERS):
    TURN_ASSETS.mkdir(parents=True, exist_ok=True)
    case, profile = case_profile()
    signature = turn_signature(case, profile)
    pending = [i for i in range(N_FINE) if not turn_valid(TURN_ASSETS / f"turn_{i:03d}.npz", i, signature)]
    start = time.perf_counter()
    print(f"S4i turning assets: {N_FINE-len(pending)} cached, {len(pending)} to compute "
          f"using {workers} workers", flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_build_turn, i) for i in pending]
            for done, future in enumerate(as_completed(futures), 1):
                index, frequency, sec = future.result()
                if done == 1 or done % 16 == 0 or done == len(pending):
                    print(f"  {done}/{len(pending)} turning frequencies complete; "
                          f"index={index} f={frequency:g} Hz worker={sec:.2f}s", flush=True)
    return {"new_count": len(pending), "reused_count": N_FINE-len(pending),
            "workers": workers, "wall_seconds": time.perf_counter()-start}


if __name__ == "__main__":
    build_turn_assets()
