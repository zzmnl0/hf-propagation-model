"""Replay S4o source, physical AH ports, feedback and fixed RX templates."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.vector_pe_3d import ETA0_OHM
from ray_wave_oneway.ground_source import VectorVacuumSource
from ray_wave_oneway.ground_source_config import GroundSourceCase
from ray_wave_oneway.ground_source_oblique import evaluate_at_ecef
from ray_wave_oneway.parameterized_receiver import OUT as S4L_OUT
from ray_wave_oneway.parameterized_transport import OUT as S4M_OUT, _comparison, _project
from ray_wave_oneway.source_incident import OUT, recompute_blocks, source_geometry
from ray_wave_oneway.source_incident_config import SourceIncidentCase


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k].copy() for k in data.files}


def relative(a, b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b), 1e-30))


def metric(metrics, name, value, limit):
    value = float(value)
    metrics[name] = {"value": value, "limit": limit,
                     "pass": bool(np.isfinite(value) and value <= limit)}


def main():
    case = SourceIncidentCase()
    _, _, basis, _, start, target, _ = source_geometry(case)
    initial, window = load(OUT/"source_projection.npz"), load(OUT/"window_input.npz")
    feedback, receiver = load(OUT/"new_feedback.npz"), load(OUT/"receiver_fields.npz")
    frozen = load(S4M_OUT/"o_blocks.npz")
    full_wave = load(S4L_OUT/f"o_{case.transport_level[0]}.npz")
    summary = json.loads((OUT/"summary.json").read_text(encoding="utf-8"))
    metrics = {}
    # Replay the source physical state and the saved four normalized AH bases.
    coefficients = initial["physical_ah_coefficients"]
    e = np.einsum("nm,nmj->nj", coefficients, initial["port_electric_ecef"])
    h = np.einsum("nm,nmj->nj", coefficients, initial["port_magnetic_ecef"])
    expected_e, expected_h = initial["electric_ecef_V_m"], initial["magnetic_ecef_A_m"]
    tangential = np.column_stack((e @ basis[:, 1:], ETA0_OHM*(h @ basis[:, 1:])))
    actual = np.column_stack((expected_e @ basis[:, 1:], ETA0_OHM*(expected_h @ basis[:, 1:])))
    metric(metrics, "source_AH_four_state_relative", relative(tangential, actual), 1e-11)
    normals = .5*np.real(np.einsum("nmi,i->nm",
        np.cross(initial["port_electric_ecef"], np.conj(initial["port_magnetic_ecef"])), basis[:, 0]))
    metric(metrics, "source_AH_port_normalization_max", np.max(np.abs(normals-np.array([1., 1., -1., -1.]))), 1e-10)
    uv = initial["uv_m"]
    phase = (initial["initial_phase_rad"] + uv @ initial["tangent_rad_m"] +
             .5*np.einsum("ni,ij,nj->n", uv, initial["hessian_rad_m2"], uv))
    expected_slow = coefficients[:, :2]/initial["port_gauge"]*np.exp(-1j*phase)[:, None]
    metric(metrics, "source_slow_phase_gauge_relative", relative(expected_slow, initial["source_slow_samples"]), 1e-12)
    ev = initial["source_ev_V_m"]
    refphase = initial["source_reference_phase_rad"]+initial["source_ev_envelope_phase_rad"]
    metric(metrics, "source_phase_reference_relative", relative(np.abs(ev)*np.exp(1j*refphase), ev), 1e-10)
    metric(metrics, "source_four_state_backward_fraction", float(initial["max_ah_backward_coefficient_ratio"]), 1e-4)
    metric(metrics, "source_eikonal_fit_max_rad", float(initial["max_phase_taylor_error_rad"]), 1e-3)

    # The source is not renormalized at the much smaller window.
    area = float(np.prod(case.transport_level[1]))
    field = window["source_field_ecef"]
    local_e, local_h = field[:, :3] @ basis, field[:, 3:] @ basis
    power = float(.5*area*np.mean(np.real(local_e[:, 1]*np.conj(local_h[:, 2]) -
                                          local_e[:, 2]*np.conj(local_h[:, 1]))))
    metric(metrics, "window_direct_power_replay_W", abs(power-float(window["direct_window_power_W"])), 1e-12)
    forward, backward = window["forward"], window["backward"]
    port_power = float(np.vdot(forward, forward).real-np.vdot(backward, backward).real)
    metric(metrics, "window_port_vs_poynting_relative", abs(port_power-power)/abs(power), .01)
    metric(metrics, "window_four_state_spectral_reconstruction", float(window["full_projection_relative"]), .05)
    metric(metrics, "window_forward_projection", float(window["forward_projection_relative"]), .05)
    metric(metrics, "window_source_right_incidence", np.linalg.norm(window["source"][len(forward):]), 1e-15)
    metric(metrics, "window_is_finite_fraction_of_1W", max(power-case.source_power_W, -power, 0.), 0.)
    metric(metrics, "window_modes_sum_ecef", relative(window["incident_O_ecef"]+window["incident_X_ecef"], field), 1e-12)
    def mode_power(f):
        me, mh = f[:, :3] @ basis, f[:, 3:] @ basis
        return float(.5*area*np.mean(np.real(me[:, 1]*np.conj(mh[:, 2]) -
                                             me[:, 2]*np.conj(mh[:, 1]))))
    o_power, x_power = mode_power(window["incident_O_ecef"]), mode_power(window["incident_X_ecef"])
    metric(metrics, "window_O_power_replay_W", abs(o_power-float(window["incident_O_power_W"])), 1e-12)
    metric(metrics, "window_X_power_replay_W", abs(x_power-float(window["incident_X_power_W"])), 1e-12)
    metric(metrics, "window_cross_power_replay_W", abs(power-o_power-x_power-float(window["incident_cross_power_W"])), 1e-12)

    # Check actual on-shell curved launch and common target plane for nine rays.
    for label in ("O", "X"):
        bundle = load(OUT/f"inbound/{label}_bundle.npz")
        nine = load(OUT/f"inbound/{label}_refined.npz")
        samples = np.concatenate((bundle["samples"], nine["corner_samples"]), axis=0)
        p0 = samples[:, 0, :3]
        q0 = 1000.*(p0-start) @ basis[:, 1:]
        kt0 = samples[:, 0, 3:6] @ basis[:, 1:]
        desired = initial["tangent_rad_m"] + q0 @ initial["hessian_rad_m2"].T
        metric(metrics, f"{label}_curved_launch_kt_max_rad_m", np.max(np.abs(kt0-desired)), 1e-9)
        p_end = samples[:, -1, :3]
        metric(metrics, f"{label}_common_window_plane_max_m",
               np.max(np.abs(1000.*(p_end-target) @ basis[:, 0])), 1e-4)
        metric(metrics, f"{label}_shell_residual", float(bundle["max_ray_shell_residual"]), 1e-8)

    # Reapply the complete S4l matrix to this new input, independently of A/B feedback.
    source = window["source"]
    n = len(source)//2
    for kind in ("bg", "total"):
        expected = (full_wave[f"S_{kind}"] @ source)[n:]
        metric(metrics, f"{kind}_feedback_vs_full_S", relative(feedback[f"rx_{kind}"], expected), 1e-10)
    scaled = recompute_blocks(source*np.sqrt(1000.), frozen)
    for kind in ("bg", "total"):
        metric(metrics, f"{kind}_feedback_1000_scaling", relative(scaled[f"rx_{kind}"],
               feedback[f"rx_{kind}"]*np.sqrt(1000.)), 1e-11)
    boost = VectorVacuumSource(GroundSourceCase(incident=case, source_power_W=1000.,
        gaussian_radius_m=case.source_radius_m, grid_width_m=case.source_grid_width_m,
        grid_size=case.source_grid_size))
    boost_field = evaluate_at_ecef(boost, initial["position_ecef_km"], basis[:, 1:])
    metric(metrics, "source_1000_E_scaling", relative(boost_field["electric_ecef_V_m"], expected_e*np.sqrt(1000.)), 1e-10)
    metric(metrics, "source_1000_H_scaling", relative(boost_field["magnetic_ecef_A_m"], expected_h*np.sqrt(1000.)), 1e-10)

    reference = {k[len("reference_"):]: v for k, v in receiver.items() if k.startswith("reference_template_")}
    for kind in ("total", "delta"):
        hybrid = _project(receiver[f"exact_{kind}"], reference)
        full = _project(receiver[f"reference_field_{kind}"], reference)
        for name in ("central", "side"):
            c = _comparison(hybrid[name], full[name], kind)
            key = f"{name}_{kind}"
            metrics[f"receiver_{key}_criterion"] = {
                "value": c["relative"] if c["criterion"] == "relative_5_percent" else c["absolute"],
                "limit": .05 if c["criterion"] == "relative_5_percent" else 5e-6,
                "pass": bool(c["pass"]), "criterion": c["criterion"]}
            saved = complex(*summary["response"][f"exact_{kind}"][name])
            metric(metrics, f"receiver_{key}_response_replay", abs(hybrid[name]-saved), 1e-12)
    failed = [key for key, value in metrics.items() if not value["pass"]]
    result = {"format": "s4o_source_receiver_replay_v1", "status": "PASS" if not failed else "FAIL",
              "test_count": len(metrics), "passed_count": len(metrics)-len(failed),
              "tests": metrics, "failed": failed,
              "scope": "Ideal 1 W source to specified finite template; not a ground RX antenna or full reflection chain."}
    (OUT/"source_receiver_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("S4o source-to-receiver replay:", result["status"], result["passed_count"], "/", result["test_count"])
    for name in failed:
        print("FAIL", name, metrics[name])
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
