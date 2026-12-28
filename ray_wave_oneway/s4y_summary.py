"""Compile the three 8 MHz full-path comparisons and sampled error budget.

All error terms are amplitudes in sqrt(W).  These finite comparisons do not
constitute rigorous bounds on the continuous ray-wave approximation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .s4y_fullpath import CASES, OUT, acceptance


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _z(value):
    return complex(*value)


def _difference(a, b, field):
    return float(abs(_z(a[field]) - _z(b[field])))


def _pair(value):
    return [float(value.real), float(value.imag)]


def compile_summary():
    """Use saved cases only; mark unavailable comparisons explicitly pending."""
    cases = {}
    pending_global = []
    with np.load(OUT / "source_smooth.npz", allow_pickle=False) as source:
        common_source = {key: source[key].copy() for key in
                         ("coordinates_m", "electric_ecef_V_m", "magnetic_ecef_A_m")}
    for name in CASES:
        stem = f"case_{name}_g101_s480_src51"
        main = _load(OUT / f"{stem}.json")
        coarse = _load(OUT / f"case_{name}_g51_s480_src51.json")
        split = _load(OUT / f"case_{name}_g51_s480_src51_split.json")
        short = _load(OUT / f"case_{name}_g101_s240_src51.json")
        sampling = _load(OUT / f"source_sampling_{name}.json")
        comparisons = [main, coarse, split, short]
        pending = []

        fine_path = OUT / f"case_{name}_g101_s480_src51_fine.json"
        fine = _load(fine_path) if fine_path.exists() else None
        if fine is None:
            pending.append("beam sections 200 m vs 100 m")
        else:
            comparisons.append(fine)

        long_path = OUT / f"case_{name}_g51_s960_src51.json"
        long = _load(long_path) if long_path.exists() else None
        span_path = OUT / f"case_{name}_g51_s640_src51.json"
        span = _load(span_path) if span_path.exists() else None
        if long is None:
            pending.append("window longitudinal 480 vs 960 layers")
        else:
            comparisons.append(long)
        if span is None:
            pending.append("window extent 6 vs 8 longitudinal sigma")
        elif span.get("span_sigma") != 8.0:
            raise ValueError(f"{span_path} is not the 8-sigma control")
        else:
            comparisons.append(span)

        metric_keys = ("screen_feedback_norm_bound", "screen_delta_operator_norm",
                       "screen_left_inverse_gain", "screen_right_inverse_gain",
                       "screen_background_up_power_W", "screen_background_X_power_W",
                       "screen_omitted_rx_amplitude_bound")
        metric_controls = [item for item in comparisons if all(key in item for key in metric_keys)]
        if len(metric_controls) != len(comparisons):
            pending.append("regenerate cases missing window modal diagnostics")
        if not metric_controls:
            raise ValueError(f"{name}: no window modal diagnostics available")
        rho = max(item["screen_feedback_norm_bound"] for item in metric_controls)
        if rho >= 1.0:
            raise ValueError(f"{name}: background feedback bound is not contractive")
        operator = 1.25 * max(item["screen_delta_operator_norm"] *
                              item["screen_left_inverse_gain"] * item["screen_right_inverse_gain"]
                              for item in metric_controls)
        background_up = max(item["screen_background_up_power_W"] for item in metric_controls)
        background_x = max(item["screen_background_X_power_W"] for item in metric_controls)
        source_bound = main["error_estimate"]["source_omitted_receiver_bound_sqrtW"]

        bg_terms = {
            "source_grid_31_to_51": sampling["H_bg_difference_abs"],
            "source_omitted_mode_and_aperture": source_bound,
            "direct_vs_window_composition": main["background_composition_residual_abs"],
            "background_X_and_return": float((np.sqrt(background_x)+np.sqrt(background_up))/(1.-rho)),
        }
        delta_terms = {
            "transverse_grid_51_to_101": _difference(main, coarse, "delta_H"),
            "longitudinal_layers_240_to_480": _difference(main, short, "delta_H"),
            "source_grid_31_to_51": sampling["delta_H_difference_abs"],
            "source_sampling_masked_field_bound": sampling["masked_reference_field_norm_bound_sqrtW"],
            "split_screen": float(abs(_z(split["split_delta_H"])-_z(split["delta_H"]))),
            "generated_X_and_return": max(item["screen_omitted_rx_amplitude_bound"] for item in metric_controls),
            "source_omitted_mode_and_aperture": 2.*source_bound,
            "background_return_cross": float(operator*np.sqrt(background_up)/(1.-rho)**2),
        }
        if fine is not None:
            bg_terms["beam_section_200m_to_100m"] = _difference(main, fine, "H_bg")
            delta_terms["beam_section_200m_to_100m"] = _difference(main, fine, "delta_H")
        if long is not None:
            delta_terms["longitudinal_layers_480_to_960"] = _difference(coarse, long, "delta_H")
        if span is not None:
            delta_terms["longitudinal_span_6_to_8_sigma"] = _difference(coarse, span, "delta_H")

        # One estimate per retained field; terms are summed, not RSS-combined.
        bg_error = float(sum(bg_terms.values()))
        delta_error = float(sum(delta_terms.values()))
        h_bg, delta = _z(main["H_bg"]), _z(main["delta_H"])
        h_total = h_bg + delta
        main["results_file"] = str((OUT / f"{stem}.npz").resolve())
        main["error_estimate"] = {
            "background_terms_abs": bg_terms,
            "delta_terms_abs": delta_terms,
            "background_estimate_abs": bg_error,
            "delta_estimate_abs": delta_error,
            "delta_estimate_relative": delta_error/max(abs(delta), 1.e-300),
            "status": "PENDING" if pending else "FINITE_SAMPLING_ESTIMATE",
            "pending_comparisons": pending,
        }
        main["acceptance_checks"] = {
            "H_bg": acceptance(h_bg, bg_error),
            "delta_H": acceptance(delta, delta_error),
            "H_total": acceptance(h_total, bg_error+delta_error),
        }
        main["H_total"] = _pair(h_total)
        with np.load(OUT / f"source_{name}.npz", allow_pickle=False) as source:
            main["common_source_max_abs_difference"] = {
                key: float(np.max(np.abs(source[key]-value)))
                for key, value in common_source.items()
            }
        with np.load(OUT / f"beam_{name}.npz", allow_pickle=False) as beam:
            phase = np.imag(beam["log_det_Q"])
            connection = np.imag(beam["connection_integral"])
            main["beam_diagnostics"] = {
                "power_min_W": float(np.min(beam["beam_power_W"])),
                "power_max_W": float(np.max(beam["beam_power_W"])),
                "max_symplectic_residual": float(np.max(beam["symplectic_residual"])),
                "max_logdet_phase_step_rad": float(np.max(np.abs(np.diff(phase)))),
                "max_connection_phase_step_rad": float(np.max(np.abs(np.diff(connection)))),
                "max_ray_shell_residual": float(np.max(beam["max_ray_shell_residual"])),
            }
        with np.load(OUT / f"{stem}.npz", allow_pickle=False) as saved:
            width = saved["window_incident"].shape[0]
            edge = np.zeros((width, width), dtype=bool)
            edge[0, :] = edge[-1, :] = True
            edge[:, 0] = edge[:, -1] = True
            main["window_edge_max_over_peak"] = {
                key: float(np.max(np.abs(saved[key])[edge]) / max(np.max(np.abs(saved[key])), 1.e-300))
                for key in ("window_incident", "window_delta_field")
            }
        cases[name] = main
        pending_global.extend(f"{name}: {item}" for item in pending)

    result = {
        "task": "AH3D-ONEWAY-HYBRID-20261105-S4y",
        "status": "PENDING" if pending_global else "FINITE_SAMPLING_ESTIMATE_READY_FOR_REVIEW",
        "usage": ("Controlled parameterized anisotropic Gaussian electron-density perturbation; "
                  "no specific observed event is claimed. All backgrounds share the same fixed "
                  "ECEF position, axes, and absolute spatial delta-Ne distribution."),
        "parameterized_perturbation": {
            "type": "anisotropic Gaussian electron-density perturbation",
            "definition": ("delta_Ne(r)=0.05*Ne_smooth(r)*exp(-((r-r0).e_s/200m)^2"
                           "-((r-r0).e_parallel/4000m)^2-((r-r0).e_perpendicular/1200m)^2)"),
            "reference_density": "same smooth-background Ne evaluated at each position",
            "fixed_across_backgrounds": ["ECEF center", "ECEF axes", "absolute delta_Ne(r)"],
            "scale_definition": "e-folding lengths for the stated exponent, not standard deviations",
            "observed_event": False,
        },
        "frequency_mhz": 8.0,
        "cases": cases,
        "pending_comparisons": pending_global,
        "estimate_scope": ("Summed finite-sample amplitude differences and modal terms in sqrt(W); "
                           "not a rigorous continuous-error bound. O-mode adiabatic/paraxial transport, "
                           "a fixed unit-power RX mode, and one parameterized body are assumed."),
    }
    path = OUT / "summary.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("S4Y_SUMMARY", path, result["status"], flush=True)
    return result


if __name__ == "__main__":
    compile_summary()
