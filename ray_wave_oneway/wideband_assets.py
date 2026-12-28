"""Actual per-frequency planar Maxwell assets for the controlled S4h case.

Every frequency is evaluated physically. The nested 128-point grid reuses the
even-indexed frequencies of the 256-point grid, never interpolated samples.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

import numpy as np

from .doppler_static import _check_same_port_group, case_profile
from .layered_reflection import layered_reflection_operator
from .nonlinear_background import (_models, _physical_templates, _project,
                                   _receiver_ports, _window)
from .periodic import solve_periodic_slab
from .two_transverse import BUFFER_KM, MATCH_GAP_KM, _port_overlap


OUT = Path(__file__).resolve().parents[1] / "output2" / "ray_wave_oneway" / "s4" / "wideband_delay"
ASSETS = OUT / "frequency_assets"
N_FINE = 256
DF_FINE_HZ = 312.5
FULLWAVE_STEP_M = 10.0
WORKERS = 4
BACKEND = "stratified_fullwave"
_TEMPLATES = None
_SIGNATURE = None


def _signature(case, profile):
    return json.dumps({"cache_format": "s4h_physical_frequency_v1",
                       "case": asdict(case), "profile": profile.get_metadata(),
                       "fullwave_step_m": FULLWAVE_STEP_M, "buffer_km": BUFFER_KM,
                       "backend": BACKEND, "n_fine": N_FINE, "df_hz": DF_FINE_HZ},
                      sort_keys=True, separators=(",", ":"), allow_nan=False)


def _initialize_worker():
    global _TEMPLATES, _SIGNATURE
    case, profile = case_profile()
    model = _models(case, case.frequency_hz, profile)["O"]
    window, _ = _window(case, model, 3, case.entrance, case.thickness_m)
    _TEMPLATES = _physical_templates(window, _receiver_ports(case, model, window))
    _SIGNATURE = _signature(case, profile)


def _grid(case, model, size):
    window, layer = _window(case, model, size, case.entrance, case.thickness_m)
    receiver = _receiver_ports(case, model, window)
    u = np.arange(size)*case.period_u_m/size
    v = np.arange(size)*case.period_v_m/size
    density = layer.Ne_m3*(1 + case.irregularity_fraction*np.cos(2*np.pi*u/case.period_u_m)[:, None]
                           + .03*np.cos(2*np.pi*v/case.period_v_m)[None, :])
    solved = solve_periodic_slab(window, layer, density, background_ne_m3=layer.Ne_m3)
    return {"window": window, "receiver": receiver, "S": solved.S, "S0": solved.S0,
            "U": _project(window, receiver, _TEMPLATES, "source"),
            "V": _project(window, receiver, _TEMPLATES, "receiver")}


def _read_valid(path, index, signature):
    try:
        with np.load(path, allow_pickle=False) as item:
            if (str(item["signature"]) != signature or int(item["index"]) != index
                    or float(item["frequency_hz"]) != 10e6 + DF_FINE_HZ*(index-N_FINE//2)
                    or bool(item["has_grid3"]) != (index % 2 == 0)):
                return False
            for key in ("grid5_R", "grid5_S", "grid5_S0", "grid5_U", "grid5_V"):
                if not np.all(np.isfinite(item[key])):
                    return False
            if index % 2 == 0:
                for key in ("grid3_R", "grid3_S", "grid3_S0", "grid3_U", "grid3_V"):
                    if not np.all(np.isfinite(item[key])):
                        return False
            return True
    except (OSError, KeyError, ValueError, EOFError):
        return False


def _build_frequency(index):
    case, profile = case_profile()
    frequency = case.frequency_hz + DF_FINE_HZ*(index-N_FINE//2)
    started = time.perf_counter()
    model = _models(case, frequency, profile)["O"]
    five = _grid(case, model, 5)
    w5 = five["window"]
    R5 = np.zeros((50, 50), complex)
    turns = np.zeros((25, 2))
    residuals = np.zeros(25)
    for i, (slab, kt) in enumerate(zip(w5["slabs"], w5["tangent_k_rad_m"])):
        result = layered_reflection_operator(
            frequency, *kt, None, None, case.magnetic_field_v_T, case.plasma_coefficient,
            start_height_km=0., match_gap_km=MATCH_GAP_KM,
            evanescent_buffer_km=BUFFER_KM, step_m=FULLWAVE_STEP_M, ne_profile=profile)
        to_full = _port_overlap(result["ports"].forward, slab.right_ports.forward, 1)
        from_full = _port_overlap(slab.right_ports.backward, result["ports"].backward, -1)
        sl = slice(2*i, 2*i+2)
        R5[sl, sl] = from_full @ result["R"] @ to_full
        turns[i] = result["turn_heights_km"]
        residuals[i] = result["unitarity_residual"]
    if not np.all(np.isfinite(residuals)) or np.max(residuals) > 1e-8:
        raise ValueError(f"frequency {frequency} fails full-layer power normalization")
    data = {"signature": np.array(_SIGNATURE), "backend": np.array(BACKEND),
            "index": np.array(index), "frequency_hz": np.array(frequency),
            "has_grid3": np.array(index % 2 == 0), "grid5_R": R5,
            "grid5_indices": w5["indices"], "grid5_kt_rad_m": w5["tangent_k_rad_m"],
            "grid5_turn_heights_km": turns, "grid5_reflection_unitarity": residuals}
    for key in ("S", "S0", "U", "V"):
        data["grid5_"+key] = five[key]
    if index % 2 == 0:
        three = _grid(case, model, 3)
        w3 = three["window"]
        lookup = {tuple(q): i for i, q in enumerate(w5["indices"])}
        R3 = np.zeros((18, 18), complex)
        for j, pair in enumerate(w3["indices"]):
            i = lookup[tuple(pair)]
            for side in ("left_ports", "right_ports"):
                for direction in ("forward", "backward"):
                    _check_same_port_group(getattr(getattr(w3["slabs"][j], side), direction),
                                           getattr(getattr(w5["slabs"][i], side), direction))
            for direction in ("forward", "backward"):
                _check_same_port_group(getattr(three["receiver"][j], direction),
                                       getattr(five["receiver"][i], direction))
            R3[2*j:2*j+2, 2*j:2*j+2] = R5[2*i:2*i+2, 2*i:2*i+2]
        data.update({"grid3_R": R3, "grid3_indices": w3["indices"],
                     "grid3_kt_rad_m": w3["tangent_k_rad_m"]})
        for key in ("S", "S0", "U", "V"):
            data["grid3_"+key] = three[key]
    data["build_wall_seconds"] = np.array(time.perf_counter()-started)
    path = ASSETS / f"frequency_{index:03d}.npz"
    temp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(temp, **data)
    os.replace(temp, path)
    return index, frequency, float(data["build_wall_seconds"])


def generate_assets(workers=WORKERS):
    ASSETS.mkdir(parents=True, exist_ok=True)
    case, profile = case_profile()
    signature = _signature(case, profile)
    missing = [i for i in range(N_FINE)
               if not _read_valid(ASSETS / f"frequency_{i:03d}.npz", i, signature)]
    print(f"S4h actual physical frequencies: {N_FINE-len(missing)} cached, "
          f"{len(missing)} to compute using {workers} workers", flush=True)
    started = time.perf_counter()
    if missing:
        with ProcessPoolExecutor(max_workers=workers, initializer=_initialize_worker) as pool:
            futures = [pool.submit(_build_frequency, i) for i in missing]
            for done, future in enumerate(as_completed(futures), 1):
                index, frequency, elapsed = future.result()
                if done == 1 or done % 8 == 0 or done == len(missing):
                    print(f"  {done}/{len(missing)} actual frequencies complete; "
                          f"latest index={index}, f={frequency:g} Hz, worker={elapsed:.2f}s", flush=True)
    return {"actual_frequency_count": N_FINE, "grid5_frequency_count": N_FINE,
            "grid3_frequency_count": N_FINE//2, "new_frequency_count": len(missing),
            "reused_frequency_count": N_FINE-len(missing), "workers": workers,
            "generation_wall_seconds": time.perf_counter()-started}


if __name__ == "__main__":
    generate_assets()
