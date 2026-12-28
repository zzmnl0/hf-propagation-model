"""Acceptance checks for same-source ground localized scattering."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.ground_localized_full_b import (
    OUT, GroundPeriodicCase, LocalizedCase, _close_window, _evaluate, _gaussian_reference)


def main():
    summary = json.loads((OUT/"summary.json").read_text(encoding="utf-8"))
    with np.load(OUT/"localized_fields.npz") as saved:
        data = {name: saved[name].copy() for name in saved.files}
    checks = {}

    def check(name, value, tolerance):
        value = float(value)
        passed = bool(np.isfinite(value) and value <= tolerance)
        checks[name] = {"value": value, "tolerance": float(tolerance), "pass": passed}
        print(f"{name}: {value:.6g} <= {tolerance:.6g} {'PASS' if passed else 'FAIL'}")

    controls = summary["controls"]
    for name in ("feedback_residual", "energy_residual_bg_W", "energy_residual_total_W",
                 "window_delta_identity_abs", "zero_perturbation_H_delta_abs",
                 "zero_perturbation_operator_delta", "coherent_power_identity_W"):
        check(name, controls[name], 1.e-8)
    for name in ("field_H_bg_relative", "field_H_total_relative", "field_H_delta_relative",
                 "delta_source_phase_relative", "delta_source_power_1000_relative"):
        check(name, controls[name], 1.e-8)
    check("background_against_s4p", controls["bg_vs_s4p_relative"], .05)
    check("selected_source_tail_W", controls["source_power_tail_W"], 1.e-4)
    check("cross_harmonic_scattering", 0. if controls["cross_harmonic_operator_norm"] > 1.e-8
          else 1., 0.)
    check("wide_reference_outer_5km_field_fraction",
          summary["window_feedback"]["wide_180km_reference"]["edge"]["5km"]["field_norm_fraction"], .05)
    for label, values in summary["refinement"].items():
        for field, relative in values.items():
            check(label+"_"+field, relative, .05)

    h_bg, h_total, h_delta = (complex(data[key]) for key in ("H_bg", "H_total", "H_delta"))
    direct = complex(data["H_direct_nonperiodic"])
    receiver = data["receiver_coefficients"]
    output_delta = data["delta_coefficients"]
    check("same_source_delta", abs(h_total-h_bg-h_delta), 1.e-10)
    check("port_delta_projection", abs(np.vdot(receiver, output_delta)-h_delta), 1.e-10)
    check("field_delta_identity", np.linalg.norm(data["total_reflected_layer_electric_V_m"]
                                                   - data["background_reflected_layer_electric_V_m"]
                                                   - data["delta_electric_V_m"])
          / max(np.linalg.norm(data["delta_electric_V_m"]), 1.e-30), 1.e-9)
    area = float(data["area_m2"])
    rx_e, rx_h = data["receiver_electric_V_m"], data["receiver_magnetic_A_m"]
    def overlap(e, h):
        return -.25*area*np.mean((np.cross(np.conj(rx_e), h)+np.cross(e, np.conj(rx_h)))[..., 0])
    physical_delta = overlap(data["delta_electric_V_m"], data["delta_magnetic_A_m"])
    physical_bg = overlap(data["background_reflected_layer_electric_V_m"],
                          data["background_reflected_layer_magnetic_A_m"]) + direct
    check("physical_RX_EH_delta", abs(physical_delta-h_delta)/max(abs(h_delta), 1.e-30), 1.e-9)
    check("physical_RX_EH_background", abs(physical_bg-h_bg)/max(abs(h_bg), 1.e-30), 1.e-9)
    for prefix in ("background", "total"):
        a = data[prefix+"_window_forward_in"]
        b = data[prefix+"_window_backward_out"]
        check(prefix+"_window_net_power_W", abs(np.vdot(a, a).real-np.vdot(b, b).real), 1.e-8)

    # Re-solve both physical feedback systems after source phase and power
    # changes, rather than merely scaling an already computed output vector.
    case, config = GroundPeriodicCase(), LocalizedCase()
    rx, gh, _ = _gaussian_reference(case)
    control = _evaluate(case, config, 60000., 9, 19, rx, gh, {}, store_matrices=True)
    incident = control["blocks"]["up"]*control["source_local"]
    receiver = control["receiver_local"]
    for label, scale in (("phase", np.exp(1j*.73)), ("power", np.sqrt(1000.))):
        bg = _close_window(control["S_bg"], control["blocks"], scale*incident)
        total = _close_window(control["S_total"], control["blocks"], scale*incident)
        delta = control["blocks"]["down"]*(total["output_at_interface"]-bg["output_at_interface"])
        h = np.vdot(receiver, delta)
        check("independent_resolve_"+label,
              abs(h-scale*control["H_delta"])/max(abs(scale*control["H_delta"]), 1.e-30), 1.e-9)

    (OUT/"verification.json").write_text(json.dumps({"checks": checks}, indent=2), encoding="utf-8")
    failures = sum(not value["pass"] for value in checks.values())
    print(f"{failures} fail(s)")
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
