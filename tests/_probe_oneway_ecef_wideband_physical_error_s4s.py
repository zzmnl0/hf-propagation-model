"""Sample S4s physical-error estimates at three actual AH frequencies.

The frequency interpolation and inherited 8 MHz low-layer/EH indicators are
case-specific estimates, not a continuous-frequency or all-path O/X bound.
The stored frequency errors propagate to pulse L2 through windowed Parseval.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.ecef_wideband_ground import OUT, REFERENCE_OUT, run_frequency  # noqa: E402


def _z(record, key):
    return complex(*record[key])


def _check(error, value, source_amp):
    normalized_error = error/source_amp
    low = abs(value/source_amp)**2 < 1.e-8
    return {"error_abs_source_normalized": float(normalized_error),
            "reference_power_source_normalized_W": float(abs(value/source_amp)**2),
            "low_power_absolute": bool(low),
            "pass": bool(normalized_error <= 5.e-6 if low else error <= .05*abs(value))}


def main():
    reference = json.loads((REFERENCE_OUT/"scatter_summary.json").read_text(encoding="utf-8"))
    frequencies = (7.992, 8., 8.008)
    samples = []
    for mhz in frequencies:
        coarse = run_frequency(mhz, grid=61, slices=5, write_result=False)
        fine = run_frequency(mhz, grid=101, slices=9, write_result=False)
        bg, delta = _z(fine, "H_bg"), _z(fine, "DeltaH")
        rho = fine["feedback_norm"]
        denominator = 1.-rho
        if denominator <= 0.:
            raise ValueError("local feedback estimate exceeds stable regime")
        operator = reference["sampled_full_DeltaS_budget_margin"]*fine["window_delta_operator_norm"]
        non_o_power = fine["source_spectral_non_O_power_W"]
        non_o_margin = reference["source_spectral_non_O_power_margin"]
        residual_power = reference["window_O_projection_difference_center_port_norm_W"]
        tx_phase = reference["low_layer_sampled_tx_phase_indicator_rad"]
        rx_phase = reference["low_layer_sampled_rx_phase_indicator_rad"]

        delta_terms = {
            "grid_layer_61x5_to_101x9": abs(delta-_z(coarse, "DeltaH")),
            "split_screen": abs(delta)*fine["split_screen_relative"],
            "source_grid_reference_8mhz": abs(delta)*reference["source_grid_DeltaH_relative"],
            "generated_X_upgoing_with_feedback": fine["window_omitted_rx_amplitude_bound"],
            "non_O_input_with_feedback": 2.*np.sqrt(non_o_margin*non_o_power)/denominator,
            "background_return_deltaS_cross": operator*np.sqrt(fine["window_background_upgoing_power_W"])/denominator**2,
            "incident_EH_residual_reference_8mhz": reference["window_O_difference_to_DeltaH_bound_abs"],
            "low_layer_tx_phase_reference_8mhz": 2.*np.sin(tx_phase/2.)*operator/denominator,
            "low_layer_rx_phase_reference_8mhz": 2.*np.sin(rx_phase/2.)*fine["window_delta_field_norm"]/denominator,
        }
        bg_terms = {
            "grid_layer_61x5_to_101x9": abs(bg-_z(coarse, "H_bg")),
            "window_reprojection": abs(bg-_z(fine, "H_bg_direct")),
            "source_grid_reference_8mhz": abs(bg)*reference["source_grid_Hbg_relative"],
            "incident_EH_residual_reference_8mhz": np.sqrt(residual_power),
            "non_O_input": np.sqrt(non_o_margin*non_o_power),
            "background_X_and_upgoing": np.sqrt(fine["window_background_X_power_W"]) +
                                         np.sqrt(fine["window_background_upgoing_power_W"])/denominator,
            "low_layer_phase_reference_8mhz": abs(bg)*(2.*np.sin(tx_phase/2.)+
                                                        2.*np.sin(rx_phase/2.))/denominator,
        }
        bg_error, delta_error = sum(bg_terms.values()), sum(delta_terms.values())
        source_amp = np.sqrt(fine["source_net_port_power_W"])
        samples.append({"frequency_hz": int(round(mhz*1.e6)),
                        "coarse_grid": [61, 5], "fine_grid": [101, 9],
                        "H_bg": fine["H_bg"], "DeltaH": fine["DeltaH"],
                        "X_scattered_power_W": fine["window_X_scattered_power_W"],
                        "upgoing_scattered_power_W": fine["window_upgoing_scattered_power_W"],
                        "background_upgoing_power_W": fine["window_background_upgoing_power_W"],
                        "non_O_input_power_W": non_o_power, "feedback_norm": rho,
                        "delta_terms_abs": delta_terms, "bg_terms_abs": bg_terms,
                        "delta_error_abs": float(delta_error), "bg_error_abs": float(bg_error),
                        "delta_acceptance": _check(delta_error, delta, source_amp),
                        "bg_acceptance": _check(bg_error, bg, source_amp),
                        "total_acceptance": _check(bg_error+delta_error, bg+delta, source_amp)})

    with np.load(OUT/"response_32.npz", allow_pickle=False) as data:
        f = data["frequency_hz"].copy()
        bg, delta = data["H_bg"].copy(), data["DeltaH"].copy()
    validation = json.loads((OUT/"products_summary.json").read_text(encoding="utf-8"))
    anchor_f = np.array([s["frequency_hz"] for s in samples])
    bg_anchor = np.array([s["bg_error_abs"] for s in samples])
    delta_anchor = np.array([s["delta_error_abs"] for s in samples])
    # The two independent holdouts estimate anchor-interpolation sensitivity.
    bg_interp = max(validation["bg_complex_relative_error"])*abs(bg)
    delta_interp = max(validation["delta_complex_relative_error"])*abs(delta)
    bg_error = np.interp(f, anchor_f, bg_anchor)+bg_interp
    delta_error = np.interp(f, anchor_f, delta_anchor)+delta_interp
    pulse = {}
    for name in ("rectangular", "hann"):
        with np.load(OUT/f"pdp_32_{name}.npz", allow_pickle=False) as data:
            w = data["window"].copy()
            norms = {key: float(np.linalg.norm(data[key])) for key in ("h_bg", "h_delta", "h_total")}
        estimates = {"h_bg": float(np.sqrt(np.mean((w*bg_error)**2))),
                     "h_delta": float(np.sqrt(np.mean((w*delta_error)**2))),
                     "h_total": float(np.sqrt(np.mean((w*(bg_error+delta_error))**2)))}
        pulse[name] = {key: {"estimated_L2_abs": value,
                             "estimated_L2_relative": value/max(norms[key], 1.e-300),
                             "reference_L2": norms[key]}
                       for key, value in estimates.items()}
    result = {"scope": "three actual AH samples with 61x5/101x9 local windows; central 8 MHz phase/EH/source-grid indicators reused across band; linear interpolation and holdout sensitivity; controlled-model finite-sampling estimates, not continuous-frequency or all-path O/X bounds",
              "samples": samples, "pulse_l2": pulse,
              "interpolation_holdout_max_relative": {"H_bg": max(validation["bg_complex_relative_error"]),
                                                       "DeltaH": max(validation["delta_complex_relative_error"])}}
    (OUT/"physical_error_samples.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    np.savez_compressed(OUT/"physical_error_frequency_32.npz", frequency_hz=f,
                        bg_error_abs=bg_error, delta_error_abs=delta_error,
                        bg_anchor_error_abs=bg_anchor, delta_anchor_error_abs=delta_anchor,
                        anchor_frequency_hz=anchor_f)
    for s in samples:
        print(f"{s['frequency_hz']} Hz: DeltaH estimated {s['delta_error_abs']/abs(complex(*s['DeltaH'])):.6g}; "
              f"Hbg estimated {s['bg_error_abs']/abs(complex(*s['H_bg'])):.6g}; "
              f"accepted={s['delta_acceptance']['pass'] and s['bg_acceptance']['pass'] and s['total_acceptance']['pass']}")
    print("windowed pulse L2 estimates:", json.dumps(pulse))
    if not all(s[k]["pass"] for s in samples for k in ("delta_acceptance", "bg_acceptance", "total_acceptance")):
        raise ValueError("sampled physical error estimate exceeds S4s criterion")
    print("PASS: sampled physical error estimates")


if __name__ == "__main__":
    main()
