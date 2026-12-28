"""Ground-periodic source, full-field reflection and RX controls."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.full_field_reference import ode_reflection_reference
from ray_wave_oneway.ground_periodic_full_b import (
    OUT, GroundPeriodicCase, _build, _reflection_in_window_gauge, _responses)
from ray_wave_oneway.layered_reflection import layered_reflection_operator


def main():
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    with np.load(OUT / "ground_periodic_fields.npz") as saved:
        rx_offset = saved["receiver_offset_uv_m"].copy()
    metrics = {}

    def check(name, value, tolerance):
        value = float(value)
        passed = bool(np.isfinite(value) and value <= tolerance)
        metrics[name] = {"value": value, "tolerance": float(tolerance), "pass": passed}
        print(f"{name}: {value:.6g} <= {tolerance:.6g} {'PASS' if passed else 'FAIL'}")

    existing = summary["metrics"]
    check("source_power", abs(existing["source_power_W"] - 1.), 1.e-10)
    check("receiver_template_power", abs(existing["receiver_template_inward_power_W"] - 1.), 1.e-10)
    for name in ("max_feedback_residual", "energy_residual_W", "field_overlap_relative",
                 "source_phase_relative", "source_power_1000_relative", "zero_perturbation_delta",
                 "delta_identity_absolute"):
        check(name, existing[name], 1.e-9)
    check("spectral_refinement_bg", existing["grid_3_to_5_background_relative"], .05)
    check("spectral_refinement_delta", existing["grid_3_to_5_delta_relative"], .05)

    case = GroundPeriodicCase()
    cache = {}
    data = _build(case, 3, cache)
    actual = _responses(case, data, rx_offset)
    reference_R = np.zeros_like(data["R"])
    field = np.asarray(case.field_suv_T)
    evaluations = 0
    for i, (pair, kt, slab) in enumerate(zip(data["indices"], data["window"]["tangent_k_rad_m"],
                                             data["window"]["slabs"])):
        reflection = cache[tuple(pair)]
        reference = ode_reflection_reference(
            case.frequency_hz, *kt, lambda h: data["ne0"] + data["gradient"]*h,
            field, case.plasma_coefficient, 0.,
            reflection["turn_heights_km"][1] + case.reflector_buffer_km,
            reflection["ports"])
        local = dict(reflection, R=reference["R"])
        reference_R[2*i:2*i+2, 2*i:2*i+2] = _reflection_in_window_gauge(local, slab.right_ports)
        evaluations += reference["nfev"]
    independent = _responses(case, dict(data, R=reference_R), rx_offset)
    for name in ("H_bg", "H_total", "H_delta"):
        check("independent_ODE_"+name,
              abs(actual[name]-independent[name])/max(abs(independent[name]), 1.e-30), .05)

    # Recompute the centre and smallest-q retained N5 order with two deeper
    # evanescent boundaries in the actual vertical-frame B used by this case.
    k0 = 2*np.pi*case.frequency_hz/299792458.
    for order in (0, -2):
        ku = case.carrier_u_over_k0*k0 + order*2*np.pi/case.period_u_m
        kv = case.carrier_v_over_k0*k0
        args = (case.frequency_hz, ku, kv, data["ne0"], data["gradient"], field[2],
                case.plasma_coefficient)
        reflections = []
        for buffer in (.4, .8, 1.2):
            result = layered_reflection_operator(*args, B_suv_T=field, start_height_km=0.,
                                                 evanescent_buffer_km=buffer, step_m=20.)
            reflections.append(result["R"])
        check(f"buffer_order_{order}_0p4_0p8", np.linalg.norm(reflections[0]-reflections[1]), 1.e-3)
        check(f"buffer_order_{order}_0p8_1p2", np.linalg.norm(reflections[1]-reflections[2]), 1.e-4)

    (OUT/"verification.json").write_text(json.dumps({"checks": metrics,
                                                   "independent_ode_nfev": evaluations}, indent=2),
                                         encoding="utf-8")
    failures = sum(not metric["pass"] for metric in metrics.values())
    print(f"{failures} fail(s)")
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
