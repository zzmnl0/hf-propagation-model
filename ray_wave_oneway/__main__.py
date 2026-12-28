"""Standalone controlled one-way reflection/scattering observables."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict

import numpy as np

from .cases import run_controlled_case
from .config import ControlledCase, ONEWAY_AH_FD_SETTINGS, ONEWAY_L2_SETTINGS
from .observables import doppler_hz


def main():
    if sys.argv[1:3] == ["--case", "fullpath-x"]:
        from .s5c_modes import main as x_main
        x_main(sys.argv[3:])
        return 0
    if sys.argv[1:3] == ["--case", "fullpath-bubble"]:
        from .s5b_background import main as bubble_main
        bubble_main(sys.argv[3:])
        return 0
    if sys.argv[1:3] == ["--case", "fullpath-oneway"]:
        from .s5a_suite import main as fullpath_main
        return fullpath_main(sys.argv[3:])
    if sys.argv[1:] == ["--case", "ecef-ah-ground-tid05-corrected"]:
        from .ecef_tid05_corrected import run_complete
        run_complete()
        return 0
    if sys.argv[1:] == ["--case", "ecef-ah-ground-tid-oneway"]:
        from .ecef_tid_ground import run_complete
        run_complete()
        return 0
    if sys.argv[1:] == ["--case", "ecef-ah-ground-delay-doppler"]:
        from .ecef_dynamic_ground import run_complete
        run_complete()
        return 0
    if len(sys.argv) == 5 and sys.argv[1:3] == ["--case", "ecef-ah-ground-delay-doppler-grid"]:
        from .ecef_dynamic_ground import run_series
        run_series(int(sys.argv[3]), int(sys.argv[4]))
        return 0
    if sys.argv[1:] == ["--case", "ecef-ah-ground-delay-doppler-pilot"]:
        from .ecef_dynamic_ground import run_pilot
        result = run_pilot()
        return 0 if result["grid_pass"] and result["held_out_pass"] else 1
    if sys.argv[1:] == ["--case", "ecef-ah-ground-wideband"]:
        from .ecef_wideband_ground import run_wideband
        run_wideband()
        return 0
    if sys.argv[1:] == ["--case", "ecef-ah-ground-wideband-local-grid"]:
        from .ecef_wideband_ground import run_local_grid
        run_local_grid()
        return 0
    if sys.argv[1:] == ["--case", "ecef-ah-ground-wideband-products"]:
        from .ecef_wideband_ground import run_products
        run_products()
        return 0
    if (len(sys.argv) == 5 and sys.argv[1:3] == ["--case", "ecef-ah-ground-wideband-local"]
            and sys.argv[3] == "--frequency-mhz"):
        from .ecef_wideband_ground import run_local_maxwell
        run_local_maxwell(float(sys.argv[4]))
        return 0
    if (len(sys.argv) == 5 and sys.argv[1:3] == ["--case", "ecef-ah-ground-wideband-frequency"]
            and sys.argv[3] == "--frequency-mhz"):
        from .ecef_wideband_ground import run_frequency
        run_frequency(float(sys.argv[4]))
        return 0
    if sys.argv[1:] == ["--case", "ecef-ah-ground-hybrid"]:
        from .ecef_ground_source_link import prepare_ground_source_and_rays
        from .ecef_ground_source_design import design_ground_source
        from .ecef_ground_receiver import run_ground_background
        from .ecef_actual_source import sample_actual_source
        from .ecef_actual_ground_scatter import run_actual_ground_scatter
        prepare_ground_source_and_rays()
        design_ground_source()
        run_ground_background()
        sample_actual_source(n=21)
        sample_actual_source(n=31)
        run_actual_ground_scatter()
        return 0
    if sys.argv[1:] in (["--case", "ecef-ah-natural-gaussian"], ["--case", "ecef-ah-gaussian"]):
        from .ecef_natural_case import run_ecef_natural_case
        run_ecef_natural_case()
        return 0
    if sys.argv[1:] == ["--case", "ecef-ah-parallel-diagnostic"]:
        from .ecef_gaussian_case import run_ecef_gaussian_case
        run_ecef_gaussian_case()
        return 0
    if sys.argv[1:] == ["--case", "ground-localized-full-b"]:
        from .ground_localized_full_b import run_ground_localized
        run_ground_localized()
        return 0
    if sys.argv[1:] == ["--case", "ground-gaussian-full-b"]:
        from .ground_gaussian_full_b import run_gaussian_background
        run_gaussian_background()
        return 0
    if sys.argv[1:] == ["--case", "ground-periodic-full-b"]:
        from .ground_periodic_full_b import run_ground_periodic
        run_ground_periodic()
        return 0
    if sys.argv[1:] == ["--case", "source-incident"]:
        from .source_incident import run_source_incident
        return 0 if run_source_incident() else 1
    if sys.argv[1:] == ["--case", "ground-source"]:
        from .ground_source import run_ground_source
        return 0 if run_ground_source() else 1
    if len(sys.argv) >= 3 and sys.argv[1] == "--case" and sys.argv[2] in (
            "parameterized-transport-1km-reference", "parameterized-transport-1km",
            "parameterized-transport-1km-refine"):
        args = sys.argv[3:]
        if not args:
            branches = ("O",)
        elif len(args) == 2 and args[0] == "--branch" and args[1] in ("O", "X"):
            branches = (args[1],)
        else:
            print("Use --case parameterized-transport-1km[-reference|-refine] [--branch O|X]", file=sys.stderr)
            return 2
        from .parameterized_transport_long import build_reference, run
        if sys.argv[2].endswith("-reference"):
            success = build_reference(branches=branches)
        else:
            success = run(branches=branches, refine=sys.argv[2].endswith("-refine"))
        return 0 if success else 1
    if len(sys.argv) >= 3 and sys.argv[1:3] == ["--case", "parameterized-transport-refine"]:
        args = sys.argv[3:]
        if not args:
            branches = ("O", "X")
        elif len(args) == 2 and args[0] == "--branch" and args[1] in ("O", "X"):
            branches = (args[1],)
        else:
            print("Use --case parameterized-transport-refine [--branch O|X]", file=sys.stderr)
            return 2
        from .parameterized_transport import run_transport_refinement
        return 0 if run_transport_refinement(branches=branches) else 1
    if len(sys.argv) >= 3 and sys.argv[1] == "--case" and sys.argv[2] in (
            "parameterized-transport", "parameterized-transport-probe"):
        args = sys.argv[3:]
        if not args:
            branches = ("O", "X")
        elif len(args) == 2 and args[0] == "--branch" and args[1] in ("O", "X"):
            branches = (args[1],)
        else:
            print("Use --case parameterized-transport[-probe] [--branch O|X]", file=sys.stderr)
            return 2
        from .parameterized_transport import run_parameterized_transport
        return 0 if run_parameterized_transport(
            branches=branches, probe=sys.argv[2].endswith("-probe")) else 1
    if sys.argv[1:] == ["--case", "parameterized-receiver-refine"]:
        from .parameterized_receiver import append_matched_cutoff_reference
        return 0 if append_matched_cutoff_reference() else 1
    if sys.argv[1:] == ["--case", "parameterized-receiver"]:
        from .parameterized_receiver import run_parameterized_receiver
        return 0 if run_parameterized_receiver() else 1
    if sys.argv[1:] == ["--case", "parameterized-incident"]:
        from .parameterized_incident import run_parameterized_incident
        return 0 if run_parameterized_incident() else 1
    if sys.argv[1:] == ["--case", "joint-delay-doppler-grid7"]:
        from .joint_delay_doppler import run_grid7_reference
        return 0 if run_grid7_reference() else 1
    if sys.argv[1:] == ["--case", "joint-delay-doppler"]:
        from .joint_delay_doppler import run_joint_delay_doppler
        return 0 if run_joint_delay_doppler() else 1
    if sys.argv[1:] == ["--case", "wideband-ah"]:
        from .wideband_ah import run_wideband_ah
        return 0 if run_wideband_ah() else 1
    if sys.argv[1:] == ["--case", "wideband-delay"]:
        from .wideband import run_wideband
        return 0 if run_wideband() else 1
    if sys.argv[1:] == ["--case", "moving-irregularity"]:
        from .moving_irregularity import run_moving_irregularity
        return 0 if run_moving_irregularity() else 1
    if sys.argv[1:] == ["--case", "nonlinear-background"]:
        from .nonlinear_background import run_nonlinear_background
        return 0 if run_nonlinear_background() else 1
    if sys.argv[1:] == ["--case", "two-transverse-reflection"]:
        from .two_transverse import run_two_transverse_case
        return 0 if run_two_transverse_case() else 1
    if sys.argv[1:] == ["--case", "reflection"]:
        from .reflection import run_reflection_case
        return 0 if run_reflection_case() else 1
    args = sys.argv[1:]
    if args[:2] == ["--case", "magnetic-reflection"]:
        if len(args) == 2:
            branches = ("O", "X")
        elif len(args) == 4 and args[2] == "--branch" and args[3] in ("O", "X"):
            branches = (args[3],)
        else:
            print("Use --case magnetic-reflection [--branch O|X]", file=sys.stderr)
            return 2
        from .reflection import ReflectionCase, run_reflection_case
        results = [run_reflection_case(ReflectionCase(magnetic_field_v_T=45e-6, branch=branch))
                   for branch in branches]
        return 0 if all(results) else 1
    if len(sys.argv) != 1:
        print("Use the default case, --case reflection, --case magnetic-reflection, "
              "--case two-transverse-reflection, --case nonlinear-background, "
              "or --case moving-irregularity", file=sys.stderr)
        return 2
    case = ControlledCase()
    output = case.output_dir
    output.mkdir(parents=True, exist_ok=True)
    data = run_controlled_case(case)
    np.savez_compressed(output / "observables.npz", **data)
    center = case.sweep_count // 2
    slow_center = case.slow_time_count // 2
    frequency_spacing = float(data["frequency_grid_hz"][1] - data["frequency_grid_hz"][0])
    delay_bin_s = 1 / (case.sweep_count * frequency_spacing)
    doppler_bin_hz = 1 / (case.slow_time_count * case.slow_time_step_s)
    side_u_doppler = doppler_hz(data["slow_delta_u"], data["slow_time_s"])
    side_v_doppler = doppler_hz(data["slow_delta_v"], data["slow_time_s"])
    expected_u = data["slow_delta_u"][slow_center] * np.exp(-2j * np.pi * data["slow_time_s"] / 8)
    expected_v = data["slow_delta_v"][slow_center] * np.exp(-2j * np.pi * data["slow_time_s"] / 10)
    translation_u = float(np.max(np.abs(data["slow_delta_u"] - expected_u)) / abs(expected_u[slow_center]))
    translation_v = float(np.max(np.abs(data["slow_delta_v"] - expected_v)) / abs(expected_v[slow_center]))
    budget = (1 - data["frequency_reflected_power"] - data["frequency_transmitted_power"]
              - data["frequency_absorbed_power"])
    summary = {
        "route_id": "ray_wave_oneway_controlled_periodic_s4a",
        "status": "CONTROLLED_CASE_COMPUTED",
        "scope": "uniform magnetized exterior and deterministic drifting periodic Ne layer",
        "field_convention": "exp(+i*k.r-i*omega*t)",
        "frequency_phase_delay": "+d(arg H)/d(omega)",
        "physical_doppler": "f_out-f_in = -d(arg H)/dt/(2*pi)",
        "input_normalization": "source and receiver projected to current power ports and normalized to 1 W",
        "H_definition": "complex RX amplitude for 1 W projected input and unit-power RX mode",
        "physical_template_power": "Pin=source_projection_norm^2 W; Prx=abs(H)^2*Pin",
        "reference_frequency_hz": case.frequency_hz,
        "background_Ne_m3_constant_across_frequency": case.background_Ne_m3,
        "frequency_grid_hz": data["frequency_grid_hz"].tolist(),
        "frequency_spacing_hz": frequency_spacing,
        "frequency_span_hz": float(data["frequency_grid_hz"][-1] - data["frequency_grid_hz"][0]),
        "delay_fft_bin_s": delay_bin_s,
        "delay_aperture_resolution_s": 1 / float(data["frequency_grid_hz"][-1] - data["frequency_grid_hz"][0]),
        "delay_unambiguous_period_s": 1 / frequency_spacing,
        "delay_transform": "rectangular window, negative-exponent DFT, power sums to mean frequency power",
        "delay_broadening_status": "UNRESOLVED_AT_FINITE_BANDWIDTH",
        "group_delay_1khz_s": float(data["group_delay_1khz_s"]),
        "group_delay_500hz_s": float(data["group_delay_500hz_s"]),
        "reference_Pin_physical_template_W": float(data["frequency_Pin_physical_template_W"][center]),
        "reference_Prx_physical_source_W": float(data["frequency_Prx_physical_source_W"][center]),
        "reference_Prx_per_Pin": float(data["frequency_Prx_per_Pin"][center]),
        "slow_time_s": data["slow_time_s"].tolist(),
        "slow_time_step_s": case.slow_time_step_s,
        "doppler_fft_bin_hz": doppler_bin_hz,
        "doppler_transform": "rectangular window, positive-exponent DFT, power sums to mean slow-time power",
        "doppler_fft_resolution_status": "SUB_BIN_SHIFT_UNRESOLVED_BY_FFT",
        "receiver_doppler_phase_derivative_hz": float(data["slow_doppler_hz"][slow_center]),
        "u_sideband_doppler_phase_derivative_hz": float(side_u_doppler[slow_center]),
        "v_sideband_doppler_phase_derivative_hz": float(side_v_doppler[slow_center]),
        "u_translation_relative_error": translation_u,
        "v_translation_relative_error": translation_v,
        "max_frequency_power_budget_residual_W": float(np.max(np.abs(budget))),
    }
    manifest = {
        "route_id": summary["route_id"],
        "command": "python -m ray_wave_oneway",
        "parameters": asdict(case),
        "oneway_numerics": {
            "integration_L2": dict(ONEWAY_L2_SETTINGS),
            "ah_spatial_derivative": dict(ONEWAY_AH_FD_SETTINGS),
        },
        "periodic_density": "Ne_bg*(1+eta*(cos(2*pi*(u-vu*t)/Lu)+0.6*cos(2*pi*(v-vv*t)/Lv)))",
        "velocity_u_m_s": case.period_u_m / 8, "velocity_v_m_s": case.period_v_m / 10,
        "actual_medium_time_s": case.medium_time_s,
        "output": {"observables.npz": sorted(data), "summary.json": "physical definitions and headline observables"},
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    print(f"ray-wave results: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
