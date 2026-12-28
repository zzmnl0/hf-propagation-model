"""Compile X-to-X fixed-port powers, convergence and independent path evidence."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import numpy as np

from .s5c_modes import OUT, load_beam, _output_dir
from .s4y_fullpath import acceptance, _window_context, _case_model
from .ecef_tid_ground import _window_index
from .ecef_receiver_integral import grid_integral
from .s4y_receiver import fixed_receiver, forward_receiver_kernel
from .s5a_suite import coherent_budget
from .pharlap_validation import arrival


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _z(pair):
    return complex(*pair)


def compile_results(output_dir=None, background="smooth", allow_legacy_smooth=False):
    output_dir = _output_dir(output_dir, background)
    load = lambda suffix: _json(output_dir / f"case_x_{background}_{suffix}.json")
    main, coarse, split = load("g101_s480_src51"), load("g51_s480_src51"), load("g51_s480_src51_split")
    short, long, span, fine = (load(x) for x in ("g101_s240_src51", "g51_s960_src51",
                                                  "g51_s640_src51", "g101_s480_src51_fine"))
    sampling = _json(output_dir / f"source_sampling_x_{background}.json")
    controls = [main, coarse, split, short, long, span, fine]
    rho = max(item["screen_feedback_norm_bound"] for item in controls)
    if rho >= 1. or span["span_sigma"] != 8.:
        raise ValueError("invalid feedback or longitudinal extent control")
    operator = 1.25*max(x["screen_delta_operator_norm"]*x["screen_left_inverse_gain"]*
                        x["screen_right_inverse_gain"] for x in controls)
    bg_up = max(x["screen_background_up_power_W"] for x in controls)
    bg_other = max(x["screen_background_O_power_W"] for x in controls)
    source_bound = main["error_estimate"]["source_omitted_receiver_bound_sqrtW"]
    difference = lambda a,b,key: float(abs(_z(a[key])-_z(b[key])))
    bg_terms = {"source_grid_31_to_51":sampling["H_bg_difference_abs"],
                "source_omitted_mode_and_aperture":source_bound,
                "direct_vs_window_composition":main["background_composition_residual_abs"],
                "background_other_mode_and_return":float((np.sqrt(bg_other)+np.sqrt(bg_up))/(1.-rho)),
                "beam_section_200m_to_100m":difference(main,fine,"H_bg")}
    delta_terms = {"transverse_grid_51_to_101":difference(main,coarse,"delta_H"),
                   "longitudinal_layers_240_to_480":difference(main,short,"delta_H"),
                   "longitudinal_layers_480_to_960":difference(coarse,long,"delta_H"),
                   "longitudinal_span_6_to_8_sigma":difference(coarse,span,"delta_H"),
                   "source_grid_31_to_51":sampling["delta_H_difference_abs"],
                   "source_sampling_masked_field_bound":sampling["masked_reference_field_norm_bound_sqrtW"],
                   "split_screen":float(abs(_z(split["split_delta_H"])-_z(split["delta_H"]))),
                   "generated_other_mode_and_return":max(x["screen_omitted_rx_amplitude_bound"] for x in controls),
                   "source_omitted_mode_and_aperture":2.*source_bound,
                   "background_return_cross":float(operator*np.sqrt(bg_up)/(1.-rho)**2),
                   "beam_section_200m_to_100m":difference(main,fine,"delta_H")}
    h, delta = _z(main["H_bg"]), _z(main["delta_H"])
    bg_error, delta_error = float(sum(bg_terms.values())), float(sum(delta_terms.values()))
    budget = coherent_budget(h, delta, 1.)
    # A conservative algebraic bound for the power change, including both
    # background and delta amplitude uncertainties. This may straddle zero.
    effect = budget["power_total_W"]-budget["power_bg_W"]
    effect_bound = (2.*(abs(h)*delta_error + abs(delta)*bg_error + bg_error*delta_error) +
                    2.*abs(delta)*delta_error + delta_error**2)
    resolved = bool(abs(effect) > effect_bound)
    checks = {"H_bg":acceptance(h,bg_error), "delta_H":acceptance(delta,delta_error),
              "H_total":acceptance(h+delta,bg_error+delta_error)}

    case, model, frozen, source, beam, arrays, rx_contract, _ = load_beam(
        output_dir, background=background, allow_legacy_smooth=allow_legacy_smooth)
    from .s5d_contract import window_contract, check_saved_contract
    _, reference, _ = _case_model("smooth")
    fine_arrays = load_beam(output_dir, beam_tag="_fine", background=background,
                            allow_legacy_smooth=allow_legacy_smooth)[5]
    specs = [("g101_s480_src51", main, 101, 480, 6., .05, False, arrays),
             ("g51_s480_src51", coarse, 51, 480, 6., .05, False, arrays),
             ("g51_s480_src51_split", split, 51, 480, 6., .05, True, arrays),
             ("g101_s240_src51", short, 101, 240, 6., .05, False, arrays),
             ("g51_s960_src51", long, 51, 960, 6., .05, False, arrays),
             ("g51_s640_src51", span, 51, 640, 8., .05, False, arrays),
             ("g101_s480_src51_fine", fine, 101, 480, 6., .05, False, fine_arrays),
             ("g101_s2_src51_strength0", load("g101_s2_src51_strength0"), 101, 2, 6., 0., False, arrays)]
    for suffix, record, grid, slices, span_sigma, strength, split_flag, beam_arrays in specs:
        beam_spec = (json.loads(str(beam_arrays["beam_contract_json"]))
                     if "beam_contract_json" in beam_arrays else {"legacy_smooth_replay": True})
        expected = window_contract(beam_spec, reference.provider, grid=grid, slices=slices,
            source_grid=51, strength=strength, span_sigma=span_sigma, extent_factor=6., with_split=split_flag)
        check_saved_contract(record, "window_contract", expected, background=background,
                             context=f"window {suffix}", allow_legacy_smooth=allow_legacy_smooth)
        with np.load(output_dir / f"case_x_{background}_{suffix}.npz", allow_pickle=False) as saved:
            check_saved_contract(saved, "window_contract_json", expected, background=background,
                                 context=f"window arrays {suffix}", allow_legacy_smooth=allow_legacy_smooth)
    if "window_contract" in sampling and sampling["window_contract"] is not None:
        check_saved_contract(sampling, "window_contract", specs[0][1]["window_contract"],
                             background=background, context="source sampling", allow_legacy_smooth=allow_legacy_smooth)
    elif not (background == "smooth" and allow_legacy_smooth):
        raise ValueError("source sampling has no window contract")
    index = _window_index(case, arrays, beam, frozen["body"])
    rx = fixed_receiver(beam, arrays, rx_contract)
    kernel = forward_receiver_kernel(beam, arrays, index, rx)
    with np.load(output_dir / f"case_x_{background}_g101_s480_src51.npz", allow_pickle=False) as f:
        incoming = f["window_incident_left"]
        middle = np.einsum("...ij,...j->...i", f["window_left_to_mid"], incoming)
        transfer = f["window_S"]-f["window_S0"]
        right = np.einsum("...ij,...j->...i", transfer[...,2:,:2], incoming)
        recovered = np.linalg.solve(f["window_right_to_mid"], right[...,None])[...,0]
        q = f["window_q_m"]
        rebuilt = grid_integral(kernel, recovered[...,1], q, float(q[1,0,0]-q[0,0,0]))
        verification = {"selected_incident_reconstruction_max_abs":float(np.max(np.abs(middle[...,1]-f["window_incident"]))),
                        "other_incident_max_abs":float(np.max(np.abs(middle[...,0]))),
                        "selected_delta_field_reconstruction_max_abs":float(np.max(np.abs(recovered[...,1]-f["window_delta_field"]))),
                        "rx_delta_reconstruction_abs":float(abs(rebuilt-complex(f["delta_H"])))}
    with np.load(output_dir / f"case_x_{background}_g101_s2_src51_strength0.npz", allow_pickle=False) as f:
        verification.update({"zero_scatter_delta_abs":float(abs(complex(f["delta_H"]))),
                             "zero_scatter_operator_max_abs":float(np.max(np.abs(f["window_S"]-f["window_S0"]))),
                             "zero_scatter_background_abs_difference":float(abs(complex(f["H_bg"])-h))})
    ph = _json(output_dir / "pharlap/comparison.json")
    with np.load(output_dir / f"rays_projected_x_{background}_part0.npz", allow_pickle=False) as ray:
        position = ray["trajectory_ecef_km"]
        phase_az, phase_el = arrival(position[-1], ray["wavevector_ecef_rad_km"][-1])
        observables = {"frequency_MHz":8., "branch":"X", "receive_branch":"X",
            "geometric_path_km":float(ray["path_km"][-1]),
            "group_delay_ms":float(ray["group_time_s"][-1]*1000.),
            "reflection_apex_km":float(np.max(np.linalg.norm(position,axis=1))-6371.),
            "rx_plane_offset_km":float(np.linalg.norm(position[-1]-ray["rx_center"])),
            "arrival_phase_azimuth_deg":phase_az, "arrival_phase_elevation_deg":phase_el,
            "received_background_W":budget["power_bg_W"], "received_total_W":budget["power_total_W"],
            "effective_scatter_loss_dB":budget["L_sc_eff_dB"], "total_effective_loss_dB":budget["L_total_dB"],
            "estimated_power_change_W":effect, "power_change_error_bound_W":effect_bound,
            "power_change_sign_resolved":resolved, "doppler_status":"not calculated in this static case"}
    with (output_dir / "observables.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(observables))
        writer.writeheader()
        writer.writerow(observables)
    result = {"case":background, "branch":"X", "receive_branch":"X",
              "scope":"single-frequency fixed simulated receiver; local X-to-X response",
              "H_bg":main["H_bg"], "delta_H":main["delta_H"], "coherent_budget":budget,
              "power_change_resolution":{"estimated_change_W":effect, "absolute_error_bound_W":effect_bound,
                  "sign_resolved_by_budget":resolved,
                  "note":"Conditional on the existing finite-sampling bounds; local other-mode output is not RX power."},
              "error_estimate":{"background_terms_abs":bg_terms, "delta_terms_abs":delta_terms,
                                "background_estimate_abs":bg_error, "delta_estimate_abs":delta_error,
                                "status":"FINITE_SAMPLING_ESTIMATE"},
              "acceptance_checks":checks, "operator_verification":verification,
              "branch_diagnostics":_json(output_dir / "branch_diagnostics.json"),
              "source":_json(output_dir / "x_source.json"), "beam":_json(output_dir / f"beam_x_{background}.json"),
              **({"medium_consistency":_json(output_dir / "medium_consistency.json")}
                 if background != "smooth" else {}),
              "rays":_json(output_dir / "rays_summary.json"), "pharlap":ph, "observables":observables}
    (output_dir / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("S5C_SUMMARY", json.dumps({"acceptance":checks, "power_change_resolution":result["power_change_resolution"],
          "operator_verification":verification}), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--background", choices=("smooth", "tid05", "bubble05"), default="smooth")
    parser.add_argument("--allow-legacy-smooth", action="store_true")
    args = parser.parse_args()
    compile_results(args.output_dir, args.background, args.allow_legacy_smooth)
