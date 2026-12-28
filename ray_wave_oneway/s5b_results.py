"""S5b fixed-receiver coherent budget and numerical evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from .s4y_fullpath import OUT as S4Y_OUT, _load_full_path, acceptance
from .s4y_receiver import fixed_receiver, forward_receiver_kernel
from .ecef_receiver_integral import grid_integral
from .s5a_suite import coherent_budget
from .s5b_background import OUT, case_model


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _z(pair):
    return complex(*pair)


def compile_results(output_dir=OUT):
    output_dir = Path(output_dir)
    load_case = lambda suffix: _json(output_dir / ("case_bubble_" + suffix + ".json"))
    main = load_case("g101_s480_src51")
    coarse = load_case("g51_s480_src51")
    split = load_case("g51_s480_src51_split")
    short = load_case("g101_s240_src51")
    long = load_case("g51_s960_src51")
    span = load_case("g51_s640_src51")
    fine = load_case("g101_s480_src51_fine")
    sampling = _json(output_dir / "source_sampling_bubble.json")
    controls = [main, coarse, split, short, long, span, fine]
    rho = max(item["screen_feedback_norm_bound"] for item in controls)
    if rho >= 1. or span["span_sigma"] != 8.:
        raise ValueError("feedback bound or longitudinal extent control is invalid")
    operator = 1.25*max(item["screen_delta_operator_norm"]*item["screen_left_inverse_gain"]*
                        item["screen_right_inverse_gain"] for item in controls)
    bg_up = max(item["screen_background_up_power_W"] for item in controls)
    bg_x = max(item["screen_background_X_power_W"] for item in controls)
    bound = main["error_estimate"]["source_omitted_receiver_bound_sqrtW"]
    difference = lambda a, b, key: float(abs(_z(a[key])-_z(b[key])))
    bg_terms = {"source_grid_31_to_51": sampling["H_bg_difference_abs"],
                "source_omitted_mode_and_aperture": bound,
                "direct_vs_window_composition": main["background_composition_residual_abs"],
                "background_X_and_return": float((np.sqrt(bg_x)+np.sqrt(bg_up))/(1.-rho)),
                "beam_section_200m_to_100m": difference(main, fine, "H_bg")}
    delta_terms = {"transverse_grid_51_to_101": difference(main, coarse, "delta_H"),
                   "longitudinal_layers_240_to_480": difference(main, short, "delta_H"),
                   "longitudinal_layers_480_to_960": difference(coarse, long, "delta_H"),
                   "longitudinal_span_6_to_8_sigma": difference(coarse, span, "delta_H"),
                   "source_grid_31_to_51": sampling["delta_H_difference_abs"],
                   "source_sampling_masked_field_bound": sampling["masked_reference_field_norm_bound_sqrtW"],
                   "split_screen": float(abs(_z(split["split_delta_H"])-_z(split["delta_H"]))),
                   "generated_X_and_return": max(item["screen_omitted_rx_amplitude_bound"] for item in controls),
                   "source_omitted_mode_and_aperture": 2.*bound,
                   "background_return_cross": float(operator*np.sqrt(bg_up)/(1.-rho)**2),
                   "beam_section_200m_to_100m": difference(main, fine, "delta_H")}
    h_bg, delta = _z(main["H_bg"]), _z(main["delta_H"])
    bg_error, delta_error = float(sum(bg_terms.values())), float(sum(delta_terms.values()))
    with np.load(output_dir / "source_bubble.npz", allow_pickle=False) as source:
        budget = coherent_budget(h_bg, delta, float(source["source_power_W"]))
        source_fields = {k: source[k].copy() for k in ("coordinates_m", "electric_ecef_V_m", "magnetic_ecef_A_m")}
    with np.load(S4Y_OUT / "source_smooth.npz", allow_pickle=False) as source:
        source_differences = {k: float(np.max(np.abs(value-source[k]))) for k, value in source_fields.items()}

    path = _load_full_path("bubble", data_dir=output_dir, model_factory=case_model)
    receiver = fixed_receiver(path["beam"], path["arrays"], path["rx_geometry"])
    kernel = forward_receiver_kernel(path["beam"], path["arrays"], path["window_index"], receiver)
    with np.load(output_dir / "case_bubble_g101_s480_src51.npz", allow_pickle=False) as data:
        incoming = data["window_incident_left"]
        middle = np.einsum("...ij,...j->...i", data["window_left_to_mid"], incoming)
        transfer = data["window_S"]-data["window_S0"]
        right = np.einsum("...ij,...j->...i", transfer[..., 2:, :2], incoming)
        recovered = np.linalg.solve(data["window_right_to_mid"], right[..., None])[..., 0]
        q = data["window_q_m"]
        delta_rebuilt = grid_integral(kernel, recovered[..., 0], q, float(q[1, 0, 0]-q[0, 0, 0]))
        incident_error = float(np.max(np.abs(middle[..., 0]-data["window_incident"])))
        field_error = float(np.max(np.abs(recovered[..., 0]-data["window_delta_field"])))
        rx_error = float(abs(delta_rebuilt-complex(data["delta_H"])))
    with np.load(output_dir / "case_bubble_g101_s2_src51_strength0.npz", allow_pickle=False) as zero:
        zero_field = float(abs(complex(zero["delta_H"])))
        zero_operator = float(np.max(np.abs(zero["window_S"]-zero["window_S0"])))
        zero_bg_error = float(abs(complex(zero["H_bg"])-h_bg))
    checks = {"H_bg": acceptance(h_bg, bg_error), "delta_H": acceptance(delta, delta_error),
              "H_total": acceptance(h_bg+delta, bg_error+delta_error)}
    verification = {"incident_reconstruction_max_abs": incident_error,
                    "delta_field_reconstruction_max_abs": field_error,
                    "rx_integral_reconstruction_abs": rx_error,
                    "zero_scatter_delta_abs": zero_field, "zero_scatter_operator_max_abs": zero_operator,
                    "zero_scatter_background_abs_difference": zero_bg_error,
                    "common_source_max_abs_difference": source_differences}
    ph_path = output_dir / "pharlap/comparison.json"
    result = {"case": "bubble", "scope": "one-way, 8 MHz O mode, fixed simulated RX port",
              "H_bg": main["H_bg"], "delta_H": main["delta_H"], "coherent_budget": budget,
              "error_estimate": {"background_terms_abs": bg_terms, "delta_terms_abs": delta_terms,
                                  "background_estimate_abs": bg_error, "delta_estimate_abs": delta_error,
                                  "status": "FINITE_SAMPLING_ESTIMATE"},
              "acceptance_checks": checks, "operator_verification": verification,
              "pharlap": _json(ph_path) if ph_path.exists() else {"status": "NOT_RUN_OR_FAILED"},
              "density_checks": _json(output_dir / "density_checks.json"),
              "rays": _json(output_dir / "rays_summary.json")}
    (output_dir / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("S5B_RESULT", json.dumps({"budget": budget, "acceptance": checks, "verification": verification}), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    compile_results(parser.parse_args().output_dir)
