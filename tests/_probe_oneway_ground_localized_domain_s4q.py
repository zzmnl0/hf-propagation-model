"""Measure full-chain domain sensitivity without replacing S4q evidence."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.ground_localized_full_b import (  # noqa: E402
    GroundPeriodicCase, LocalizedCase, _evaluate, _gaussian_reference, _summary_level,
)
from ray_wave_oneway.ground_periodic_full_b import _field  # noqa: E402
from models.vector_pe_3d import ETA0_OHM  # noqa: E402


def _complex(value):
    return {"real": float(value.real), "imag": float(value.imag), "abs": float(abs(value))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width-km", type=float, default=120.)
    parser.add_argument("--n", type=int, default=23)
    parser.add_argument("--samples", type=int, default=47)
    args = parser.parse_args()
    if args.n % 2 != 1 or args.samples < 2*args.n - 1:
        raise ValueError("require an odd spectral order and an adequate material grid")
    case, config = GroundPeriodicCase(), LocalizedCase()
    rx, direct_h, _ = _gaussian_reference(case)
    started = time.perf_counter()
    print(f"domain {args.width_km:g} km, spectrum {args.n}, material {args.samples}", flush=True)
    result = _evaluate(case, config, args.width_km*1000., args.n, args.samples,
                       rx, direct_h, {}, store_matrices=True)

    bg, total = result["background"], result["total"]
    sb, st = result["S_bg"], result["S_total"]
    m = len(bg["window_forward_in"])
    dF = total["window_forward_in"] - bg["window_forward_in"]
    dD = total["window_backward_in"] - bg["window_backward_in"]
    terms = {
        "delta_s11_incident": ((st[:m, :m] @ bg["window_forward_in"])
                               - (sb[:m, :m] @ bg["window_forward_in"])),
        "delta_s12_upper": ((st[:m, m:] @ bg["window_backward_in"])
                            - (sb[:m, m:] @ bg["window_backward_in"])),
        "total_s11_lower_feedback": st[:m, :m] @ dF,
        "total_s12_upper_feedback": st[:m, m:] @ dD,
    }
    blocks, receiver = result["blocks"], result["receiver_local"]
    projections = {
        key: np.vdot(receiver, blocks["down"] * (blocks["p12"] @ term))
        for key, term in terms.items()
    }
    delta_B = total["window_backward_out"] - bg["window_backward_out"]
    term_sum = sum(terms.values(), np.zeros_like(delta_B))
    print("full chain complete; evaluating window field diagnostics", flush=True)
    window = result["window"]
    ports = [slab.left_ports for slab in window["slabs"]]
    u, v, e, h = _field(delta_B, ports, result["tangent_k_rad_m"],
                         [args.width_km*1000.] * 2, direction="backward", size=96)
    field_norm = np.sum(abs(e)**2 + abs(ETA0_OHM*h)**2, axis=-1)
    poynting = -0.5*np.real(np.cross(e, np.conj(h))[..., 0])
    peak = np.unravel_index(np.argmax(field_norm), field_norm.shape)
    edge = {}
    for border_km in (5., 10.):
        limit = (args.width_km/2. - border_km)*1000.
        mask = (abs(u[:, None]) >= limit) | (abs(v[None, :]) >= limit)
        edge[str(int(border_km)) + "km"] = {
            "field_norm_fraction": float(field_norm[mask].sum()/field_norm.sum()),
            "signed_flux_fraction": float(poynting[mask].sum()/poynting.sum()),
        }
    out = Path(__file__).resolve().parents[1] / "output2/ray_wave_oneway/s4" / (
        f"s4q_domain_probe_{args.width_km:g}km_n{args.n}_m{args.samples}")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "feedback_field.npz", u_m=u, v_m=v, electric=e, magnetic=h,
                        delta_window_backward_out=delta_B, tangent_k_rad_m=result["tangent_k_rad_m"],
                        indices=result["indices"], **terms)
    summary = {"input_contract": {"case": asdict(case), "localized_case": asdict(config),
                                   "receiver_offset_uv_m": rx.tolist(),
                                   "H_direct_nonperiodic": _complex(direct_h)},
               "level": _summary_level(result),
               "window_delta_backward_edge": edge,
               "window_delta_backward_peak_uv_km": [float(u[peak[0]]/1000), float(v[peak[1]]/1000)],
               "rx_branch_projections": {k: _complex(value) for k, value in projections.items()},
               "branch_port_identity_relative": float(np.linalg.norm(term_sum-delta_B)/max(np.linalg.norm(delta_B), 1.e-30)),
               "branch_rx_identity_abs": float(abs(sum(projections.values())-result["H_delta"])),
               "runtime_s": time.perf_counter()-started}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
