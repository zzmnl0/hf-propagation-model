"""Propagate sampled S4t physical and sampling estimates into joint-pulse L2.

Three/five-frequency and five-time samples bound neither unsampled frequency
nor time; inherited S4s 8 MHz phase/EH terms remain a controlled estimate.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.ecef_dynamic_ground import OUT, PILOT_HZ, PILOT_TIMES_S, _point_path, _z  # noqa: E402
from ray_wave_oneway.ecef_wideband_ground import REFERENCE_OUT  # noqa: E402


def _record(hz, t, grid, slices):
    return json.loads(_point_path(hz, t, grid, slices, "nominal").read_text(encoding="utf-8"))["actual"]


def _components(coarse, fine, ref):
    bg, delta = _z(fine["H_bg"]), _z(fine["DeltaH"])
    rho = fine["feedback_norm"]
    denom = 1.-rho
    op = ref["sampled_full_DeltaS_budget_margin"]*fine["window_delta_operator_norm"]
    non_o = fine["source_spectral_non_O_power_W"]
    margin = ref["source_spectral_non_O_power_margin"]
    tx, rx = ref["low_layer_sampled_tx_phase_indicator_rad"], ref["low_layer_sampled_rx_phase_indicator_rad"]
    delta_terms = {
        "grid_layer": abs(delta-_z(coarse["DeltaH"])),
        "split_screen": abs(delta)*fine["split_screen_relative"],
        "source_grid_8mhz": abs(delta)*ref["source_grid_DeltaH_relative"],
        "generated_modes_and_feedback": fine["window_omitted_rx_amplitude_bound"],
        "non_O_and_feedback": 2.*np.sqrt(margin*non_o)/denom,
        "background_return_cross": op*np.sqrt(fine["window_background_upgoing_power_W"])/denom**2,
        "source_EH_8mhz": ref["window_O_difference_to_DeltaH_bound_abs"],
        "tx_phase_8mhz": 2.*np.sin(tx/2.)*op/denom,
        "rx_phase_8mhz": 2.*np.sin(rx/2.)*fine["window_delta_field_norm"]/denom,
    }
    bg_terms = {
        "grid_layer": abs(bg-_z(coarse["H_bg"])),
        "window_reprojection": abs(bg-_z(fine["H_bg_direct"])),
        "source_grid_8mhz": abs(bg)*ref["source_grid_Hbg_relative"],
        "source_EH_8mhz": np.sqrt(ref["window_O_projection_difference_center_port_norm_W"]),
        "non_O": np.sqrt(margin*non_o),
        "background_generated_modes": np.sqrt(fine["window_background_X_power_W"]) +
                                      np.sqrt(fine["window_background_upgoing_power_W"])/denom,
        "low_layer_phase_8mhz": abs(bg)*(2.*np.sin(tx/2.)+2.*np.sin(rx/2.))/denom,
    }
    return {"delta_terms_abs": delta_terms, "bg_terms_abs": bg_terms,
            "delta_estimate_abs": float(sum(delta_terms.values())),
            "bg_estimate_abs": float(sum(bg_terms.values())),
            "delta_reference_abs": float(abs(delta)), "bg_reference_abs": float(abs(bg)),
            "feedback_norm": rho, "non_O_power_W": non_o,
            "scattered_X_power_W": fine["window_X_scattered_power_W"],
            "scattered_up_power_W": fine["window_upgoing_scattered_power_W"]}


def _grid_interpolate(values, f, t):
    values = np.asarray(values)
    inner = np.array([np.interp(t, PILOT_TIMES_S, values[i]) for i in range(len(PILOT_HZ))])
    return np.array([np.interp(f, PILOT_HZ, inner[:, j]) for j in range(len(t))]).T


def main():
    ref = json.loads((REFERENCE_OUT/"scatter_summary.json").read_text(encoding="utf-8"))
    pilot = json.loads((OUT/"pilot.json").read_text(encoding="utf-8"))
    convergence = json.loads((OUT/"sampling_convergence.json").read_text(encoding="utf-8"))
    domain = json.loads((OUT/"domain_check.json").read_text(encoding="utf-8"))
    samples = [[_components(_record(hz, t, 51, 5), _record(hz, t, 101, 9), ref)
                for t in PILOT_TIMES_S] for hz in PILOT_HZ]
    with np.load(OUT/"series_32_32.npz", allow_pickle=False) as s:
        f, t = s["frequency_hz"].copy(), s["slow_time_s"].copy()
        bg, delta = s["H_bg"].copy(), s["DeltaH"].copy()
    bg_errors = _grid_interpolate([[x["bg_estimate_abs"] for x in row] for row in samples], f, t)
    delta_errors = _grid_interpolate([[x["delta_estimate_abs"] for x in row] for row in samples], f, t)
    # Maximum observed holdout is a sampling estimate, not an unsampled-frequency bound.
    holdouts = [h for h in pilot["dynamic_held_out_checks"] if h["grid"] == 51]
    bg_interpolation = max(x["metrics"]["H_bg"]["absolute_source_normalized"] for x in holdouts)
    delta_interpolation = max(x["metrics"]["DeltaH"]["absolute_source_normalized"] for x in holdouts)
    bg_domain = max(x["metrics"]["H_bg"]["absolute_source_normalized"] for x in domain["checks"])
    delta_domain = max(x["metrics"]["DeltaH"]["absolute_source_normalized"] for x in domain["checks"])
    bg_errors += bg_interpolation+bg_domain
    delta_errors += delta_interpolation+delta_domain
    budget = {}
    for fw in ("rectangular", "hann"):
        for tw in ("rectangular", "hann"):
            label = fw+"_"+tw
            with np.load(OUT/f"joint_32_32_{label}.npz", allow_pickle=False) as d:
                weight = d["frequency_window"][:, None]*d["time_window"][None, :]
                norms = {key: float(np.linalg.norm(d[key])) for key in ("h_bg", "h_delta", "h_total")}
            errors = {"h_bg": bg_errors, "h_delta": delta_errors, "h_total": bg_errors+delta_errors}
            budget[label] = {}
            for key, errors_ft in errors.items():
                propagated = float(np.sqrt(np.mean((weight*errors_ft)**2)))
                time_record = convergence["checks"][label]["time_16_to_32"][key]
                frequency_record = convergence["checks"][label]["frequency_16_to_32"][key]
                time_sampling = time_record["full_axis_L2_error_abs"]
                frequency_sampling = frequency_record["full_axis_L2_error_abs"]
                combined = propagated+time_sampling+frequency_sampling
                budget[label][key] = {"physical_and_holdout_L2_abs": propagated,
                                      "time_sampling_common_axes_L2_abs": time_record["absolute_source_normalized"],
                                      "time_sampling_fine_outside_L2_abs": time_record["fine_outside_coarse_axes_L2_abs"],
                                      "time_sampling_full_axes_L2_abs": time_sampling,
                                      "frequency_sampling_common_axes_L2_abs": frequency_record["absolute_source_normalized"],
                                      "frequency_sampling_fine_outside_L2_abs": frequency_record["fine_outside_coarse_axes_L2_abs"],
                                      "frequency_sampling_full_axes_L2_abs": frequency_sampling,
                                      "combined_estimate_L2_abs": combined,
                                      "reference_L2": norms[key],
                                      "combined_estimate_L2_relative": combined/max(norms[key], 1.e-300)}
                if "frequency_32_to_64" in convergence["checks"][label]:
                    extra = convergence["checks"][label]["frequency_32_to_64"][key]
                    alternate = propagated+time_sampling+extra["full_axis_L2_error_abs"]
                    budget[label][key].update({
                        "frequency_32_to_64_common_axes_L2_abs": extra["absolute_source_normalized"],
                        "frequency_32_to_64_fine_outside_L2_abs": extra["fine_outside_coarse_axes_L2_abs"],
                        "frequency_32_to_64_full_axes_L2_abs": extra["full_axis_L2_error_abs"],
                        "combined_with_32_to_64_L2_relative": alternate/max(norms[key], 1.e-300)})
    relative_delta = np.array([[x["delta_estimate_abs"]/x["delta_reference_abs"] for x in row] for row in samples])
    result = {"scope": "finite 5-frequency x 5-time actual-window sampling, interpolated in both axes; 8 MHz S4s low-layer/EH/source-grid estimates inherited; sampling includes fine-grid energy outside the coarse axes; combined estimates are not rigorous continuous-domain bounds",
              "frequencies_hz": list(PILOT_HZ), "times_s": list(PILOT_TIMES_S), "samples": samples,
              "delta_sample_relative_range": [float(relative_delta.min()), float(relative_delta.max())],
              "heldout_bg_max_abs": bg_interpolation, "heldout_delta_max_abs": delta_interpolation,
              "domain_bg_max_abs": bg_domain, "domain_delta_max_abs": delta_domain,
              "joint_pulse_L2": budget}
    (OUT/"physical_error_estimates.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    np.savez_compressed(OUT/"physical_error_grid_32_32.npz", frequency_hz=f, slow_time_s=t,
                        bg_error_abs=bg_errors, delta_error_abs=delta_errors)
    print("physical sample DeltaH relative range:", result["delta_sample_relative_range"])
    print("joint pulse estimated L2:", json.dumps(budget))
    print("PASS: finite-sample physical and numerical error accounting")


if __name__ == "__main__":
    main()
