"""S5c X-mode source and full-medium paths, independent of the legacy AH route."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
from types import MethodType

import numpy as np

from models.geomagnetic_field_3d import GYRO_MHZ_PER_T
from models.ray_tracer_ah_3d_ecef import project_dispersion_ah3d_ecef
from .ah_adapter import trace_to_plane
from .ecef_ground_source_design import _o_spectral_polarization
from .full_path_validation import PH_C, PH_G
from .ground_source import VectorVacuumSource
from .ground_source_config import GroundSourceCase
from .local_wave import MediumSnapshot
from .local_wave import modal_ports
from .parameterized_incident import _model
from .s4y_fullpath import (_case_model, _limiting_electric_pair, _unit_x_susceptibility,
                          _window_context, continuous_field_sampler, frozen_fullpath_contract, ground_source,
                          physical_aperture)
from .ecef_natural_gaussian import sample_natural_gaussian
from .ecef_tid_ground import _window_index
from .ecef_actual_field_integral import propagate_to_section
from .ecef_receiver_integral import grid_integral
from .ecef_tid05_corrected import corrected_screen
from .ray_bundle_transport import normal_poynting
from .s4y_receiver import fixed_receiver, forward_receiver_kernel
from models.vector_pe_3d import ETA0_OHM

OUT = Path(__file__).resolve().parents[1] / "output2/ray_wave_oneway/s5/s5c_modes"
BACKGROUND_OUT = OUT.parent / "s5d_x_backgrounds"


def _output_dir(path, background):
    return Path(path) if path is not None else (OUT if background == "smooth" else BACKGROUND_OUT / background)


def x_context(source_grid=51, background="smooth"):
    """Build the same geometry and scalar wavefront, with a 1 W X vector source."""
    from dataclasses import replace

    if background == "bubble05":
        from .s5b_background import bubble_model
        case, background_model, _, _ = bubble_model(delta_max=0.05)
    elif background in ("smooth", "tid05"):
        case, background_model, _ = _case_model(background)
    else:
        raise ValueError(f"unsupported X background: {background}")
    model = _model(case, background_model.provider, "X")
    model.plasma_coefficient = PH_C
    original_field = model._magnetic_field

    def matched_field(self, point, t=0.):
        gyro, direction = original_field(point, t=t)
        return gyro * (PH_G/GYRO_MHZ_PER_T), direction

    model._magnetic_field = MethodType(matched_field, model)
    frozen = frozen_fullpath_contract()
    prototype = ground_source(case, frozen, background_model)
    raw = MediumSnapshot.from_ah_model(model, prototype.origin_ecef_km, case.medium_time_s)
    snapshot = replace(raw, B_ecef_T=raw.B_ecef_T*(PH_G/GYRO_MHZ_PER_T))
    # The physical ground density is ~5e-312 m^-3 and O/X are numerically
    # degenerate there. A low-density reference determines only the limiting
    # polarization gauge; ray tracing still uses the true background density.
    reference = replace(snapshot, Ne_m3=1.e6)
    polarization = _o_spectral_polarization(prototype, reference, frozen["arrays"]["input_basis"],
                                            frozen["arrays"]["source_tangent_rad_m"], branch="X")
    source = VectorVacuumSource(GroundSourceCase(incident=case), polarization=prototype.polarization,
        initial_complex_hessian_rad_m2=prototype.initial_complex_hessian_rad_m2,
        initial_linear_rad_m=prototype.initial_linear_rad_m, spectral_polarization=polarization)
    electric = source._inverse(source.e_spectrum)
    anchor = source.basis_ecef @ electric[source.case.grid_size//2, source.case.grid_size//2]
    # The existing helper selects its FIRST limiting eigenvector by reference;
    # here this reference is X, so its historical O_* names denote selected X.
    aperture = physical_aperture(case, model, source, anchor, n=source_grid)
    selected_power = float(aperture["O_full_spectral_power_W"])
    other_power = float(aperture["X_full_spectral_power_W"])
    total_power = float(aperture["source_power_W"])
    if abs(total_power-1.) > 1e-10 or selected_power < .99*total_power:
        raise ValueError(f"X source spectral projection invalid: selected={selected_power} other={other_power}")
    if abs(selected_power+other_power-total_power) > 1e-10:
        raise ValueError("source O/X spectral powers do not close")
    return case, model, frozen, source, aperture, anchor


def source_metadata(output_dir=None, background="smooth"):
    output_dir = _output_dir(output_dir, background)
    output_dir.mkdir(parents=True, exist_ok=True)
    case, model, frozen, source, aperture, anchor = x_context(background=background)
    from .s5d_contract import ray_contract
    meta = {"branch": "X", "frequency_mhz": case.frequency_mhz,
            "earth_radius_km": case.earth_radius_km, "source_power_W": float(aperture["source_power_W"]),
            "X_spectral_power_W": float(aperture["O_full_spectral_power_W"]),
            "O_spectral_power_W": float(aperture["X_full_spectral_power_W"]),
            "source_origin_ecef_km": source.origin_ecef_km.tolist(),
            "source_basis_ecef": source.basis_ecef.tolist(),
            "source_tangent_rad_m": aperture["source_tangent_rad_m"].tolist(),
            "source_anchor_E_ecef": [[float(z.real), float(z.imag)] for z in anchor],
            "rx_center_ecef_km": frozen["rx"]["center_ecef_km"].tolist(),
            "rx_basis_ecef": frozen["rx"]["basis_ecef"].tolist(),
            "source_wavefront": "same scalar Hessian, linear term and aperture as accepted smooth O; X vector polarization",
            "physical_source_Ne_m3": float(model.provider.get_Ne_ecef(source.origin_ecef_km, case.earth_radius_km,
                                                                      t=case.medium_time_s)),
            "polarization_reference_Ne_m3": 1.e6,
            "polarization_reference_scope": "low-density gauge only; propagation keeps physical Provider",
            "background": {"foF2_MHz":case.fof2_mhz, "hmF2_km":case.hmf2_km, "ymF2_km":case.ymf2_km,
                           "magnetic_field_T":case.magnetic_field_t, "dip_deg":case.dip_deg,
                           "medium_time_s":case.medium_time_s, "collision_s":float(model.collision_s)},
            "plasma_coefficient_si": PH_C, "gyro_mhz_per_t": PH_G}
    meta["background_name"] = background
    meta["ray_contract"] = ray_contract(background, case, model, frozen, source, aperture)
    meta["ray_v1_fixed_numerics"] = {"near_cutoff_n2": model.near_cutoff_n2,
                                     "spatial_fd_scales": list(model.spatial_fd_scales)}
    if background != "smooth":
        ref_case, ref_model, ref_frozen, ref_source, ref_aperture, ref_anchor = x_context()
        state_diff, density_diff = [], []
        for i in range(9):
            current, _ = _initial_state(i, case, model, source, aperture)
            reference_state, _ = _initial_state(i, ref_case, ref_model, ref_source, ref_aperture)
            state_diff.append(float(np.max(np.abs(current-reference_state))))
            p = current[:3]
            density_diff.append(abs(float(model.provider.get_Ne_ecef(p, case.earth_radius_km, t=case.medium_time_s))
                - float(ref_model.provider.get_Ne_ecef(p, ref_case.earth_radius_km, t=ref_case.medium_time_s))))
        rx, _ = x_receiver(case, model, frozen)
        ref_rx, _ = x_receiver(ref_case, ref_model, ref_frozen)
        compatibility = {"states_compared": 9, "launch_state_max_abs": max(state_diff),
                         "source_Ne_max_abs_m3": max(density_diff),
                         "source_anchor_max_abs": float(np.max(np.abs(anchor-ref_anchor))),
                         "rx_template_max_abs": float(np.max(np.abs(rx["template_ecef"]-ref_rx["template_ecef"])))}
        compatibility["pass"] = bool(compatibility["launch_state_max_abs"] < 1.e-8
            and compatibility["source_Ne_max_abs_m3"] < 1.e-8
            and compatibility["source_anchor_max_abs"] < 1.e-10
            and compatibility["rx_template_max_abs"] < 1.e-10)
        if not compatibility["pass"]:
            raise ValueError(f"fixed source/RX is incompatible with {background}: {compatibility}")
        meta["smooth_source_compatibility"] = compatibility
    (output_dir / "x_source.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    print("S5C_SOURCE", json.dumps({k:meta[k] for k in ("branch", "source_power_W", "X_spectral_power_W",
          "O_spectral_power_W", "source_tangent_rad_m")}), flush=True)
    return meta


def _initial_state(index, case, model, source, aperture):
    if not 0 <= index < 9:
        raise ValueError("ray index must be 0..8")
    d, neighbor_m = 2.e-5, 30.
    offsets = np.array([[0., 0.], [neighbor_m, 0.], [-neighbor_m, 0.], [0., neighbor_m],
                        [0., -neighbor_m], [0., 0.], [0., 0.], [0., 0.], [0., 0.]])
    increments = np.array([[0., 0.], [0., 0.], [0., 0.], [0., 0.], [0., 0.],
                           [d, 0.], [-d, 0.], [0., d], [0., -d]])
    position = source.origin_ecef_km + source.basis_ecef[:, 1:] @ offsets[index] / 1000.
    transverse = 1000.*(aperture["source_tangent_rad_m"]+increments[index])
    normal_sq = model.k0**2 - float(transverse @ transverse)
    if normal_sq <= 0.:
        raise ValueError("X source gradient is outside the propagating cone")
    initial_k = source.basis_ecef @ np.r_[np.sqrt(normal_sq), transverse]
    state, correction, ok = project_dispersion_ah3d_ecef(np.r_[position, initial_k, 0.], model, t=case.medium_time_s)
    if not ok or np.linalg.norm(source.basis_ecef[:, 1:].T @ (state[3:6]-initial_k)) > 1e-8:
        raise ValueError("X source projection did not preserve tangential wavevector")
    return state, correction


def trace_part(index, output_dir=None, background="smooth"):
    output_dir = _output_dir(output_dir, background)
    output_dir.mkdir(parents=True, exist_ok=True)
    case, model, frozen, source, aperture, _ = x_context(background=background)
    from .s5d_contract import ray_contract, contract_json
    contract = ray_contract(background, case, model, frozen, source, aperture)
    state, correction = _initial_state(index, case, model, source, aperture)
    position = state[:3]
    rx = frozen["rx"]
    ray = trace_to_plane(model, state[:3], state[3:6], rx["center_ecef_km"], rx["basis_ecef"][:, 0],
                         max_path_km=1000., direction=1, max_step_km=.5, medium_time_s=case.medium_time_s)
    if ray["termination_status"] != "receiver_plane_crossed":
        raise RuntimeError(f"X ray {index} did not reach fixed RX: {ray['termination_status']}")
    keys = ("path_km", "trajectory_ecef_km", "wavevector_ecef_rad_km", "group_time_s", "action_rad",
            "max_normalized_dispersion_residual", "endpoint_ecef_km")
    np.savez_compressed(output_dir / f"rays_projected_x_{background}_part{index}.npz",
                        **{key:ray[key] for key in keys}, launch_position=position, launch_k=state[3:6],
                        rx_center=rx["center_ecef_km"], max_step_km=.5, branch="X",
                        source_tangent_rad_m=aperture["source_tangent_rad_m"],
                        plasma_coefficient_si=PH_C, gyro_mhz_per_t=PH_G,
                        background=background, medium_contract_json=contract_json(contract))
    print("S5C_RAY_COMPLETE", index, "branch", "X", "path_km", float(ray["path_km"][-1]),
          "projection_correction", correction, flush=True)


def launch_other_rays(output_dir=None, workers=3, background="smooth", allow_legacy_smooth=False):
    output_dir = _output_dir(output_dir, background).resolve()
    source_path = output_dir / "x_source.json"
    if not source_path.exists():
        raise FileNotFoundError("compute and save the X source first")
    meta = json.loads(source_path.read_text(encoding="utf-8"))
    case, model, frozen, source, aperture, _ = x_context(background=background)
    from .s5d_contract import ray_contract, check_saved_contract
    expected_contract = ray_contract(background, case, model, frozen, source, aperture)
    check_saved_contract(meta, "ray_contract", expected_contract, background=background, context="source",
                         allow_legacy_smooth=allow_legacy_smooth)
    if (meta["branch"] != "X" or
            not np.allclose(source.origin_ecef_km, meta["source_origin_ecef_km"], rtol=0, atol=1e-11) or
            not np.allclose(aperture["source_tangent_rad_m"], meta["source_tangent_rad_m"], rtol=0, atol=1e-13)):
        raise ValueError("saved X source does not match the physical source")
    center_file = output_dir / f"rays_projected_x_{background}_part0.npz"
    with np.load(center_file, allow_pickle=False) as center:
        if (str(center["branch"]) != "X" or float(center["max_step_km"]) != .5 or
                not np.allclose(center["rx_center"], meta["rx_center_ecef_km"], rtol=0, atol=1e-11)):
            raise ValueError("central X ray does not match the fixed receiver contract")
    with np.load(center_file, allow_pickle=False) as center:
        check_saved_contract(center, "medium_contract_json", expected_contract, background=background,
                             context="central ray", allow_legacy_smooth=allow_legacy_smooth)
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def run_one(i):
        part = output_dir / f"rays_projected_x_{background}_part{i}.npz"
        if part.exists():
            expected, _ = _initial_state(i, case, model, source, aperture)
            with np.load(part, allow_pickle=False) as saved:
                check_saved_contract(saved, "medium_contract_json", expected_contract, background=background,
                                     context=f"ray {i}", allow_legacy_smooth=allow_legacy_smooth)
                valid = (str(saved["branch"]) == "X" and float(saved["max_step_km"]) == .5 and
                    "source_tangent_rad_m" in saved and
                    np.allclose(saved["source_tangent_rad_m"], meta["source_tangent_rad_m"], rtol=0, atol=1e-13) and
                    np.allclose(saved["rx_center"], meta["rx_center_ecef_km"], rtol=0, atol=1e-11) and
                    np.allclose(saved["launch_position"], expected[:3], rtol=0, atol=1e-11) and
                    np.allclose(saved["launch_k"], expected[3:6], rtol=0, atol=1e-10) and
                    float(saved["plasma_coefficient_si"]) == PH_C and float(saved["gyro_mhz_per_t"]) == PH_G)
                if not valid:
                    raise ValueError(f"existing X ray does not match physical inputs: {part}")
            return i, "reused"
        with (output_dir / f"ray_{i}.log").open("w", encoding="utf-8") as log:
            cmd = [sys.executable, "-u", "-m", "ray_wave_oneway.s5c_modes", "--ray", str(i),
                   "--output-dir", str(output_dir), "--background", background]
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, check=False)
        if result.returncode:
            raise RuntimeError(f"X ray {i} exited {result.returncode}; see ray_{i}.log")
        return i, "fresh"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_one, i) for i in range(1, 9)]
        for future in as_completed(futures):
            i, provenance = future.result()
            print("S5C_RAY_STATUS", i, provenance, flush=True)


def assemble_rays(output_dir=None, background="smooth", allow_legacy_smooth=False):
    output_dir = _output_dir(output_dir, background)
    case, model, frozen, source, aperture, _ = x_context(background=background)
    from .s5d_contract import ray_contract, check_saved_contract, contract_json
    expected_contract = ray_contract(background, case, model, frozen, source, aperture)
    rx = frozen["rx"]
    keys = ("path_km", "trajectory_ecef_km", "wavevector_ecef_rad_km", "group_time_s", "action_rad",
            "max_normalized_dispersion_residual")
    arrays = {"source_origin_ecef_km": source.origin_ecef_km, "source_basis_ecef": source.basis_ecef,
              "source_tangent_rad_m": aperture["source_tangent_rad_m"], "rx_center_ecef_km": rx["center_ecef_km"],
              "rx_basis_ecef": rx["basis_ecef"], "body_center_ecef_km": frozen["body"]["center_ecef_km"],
              "neighbor_m": 30., "momentum_step_rad_m": 2.e-5, "max_step_km": .5, "branch": "X",
              "background": background, "medium_contract_json": contract_json(expected_contract)}
    rows = []
    legacy_replay = False
    for i in range(9):
        expected, _ = _initial_state(i, case, model, source, aperture)
        with np.load(output_dir / f"rays_projected_x_{background}_part{i}.npz", allow_pickle=False) as ray:
            legacy_replay = legacy_replay or "medium_contract_json" not in ray
            check_saved_contract(ray, "medium_contract_json", expected_contract, background=background,
                                 context=f"ray {i}", allow_legacy_smooth=allow_legacy_smooth)
            if (str(ray["branch"]) != "X" or float(ray["max_step_km"]) != .5 or
                    not np.allclose(ray["rx_center"], rx["center_ecef_km"], rtol=0, atol=1e-11) or
                    not np.allclose(ray["launch_position"], expected[:3], rtol=0, atol=1e-11) or
                    not np.allclose(ray["launch_k"], expected[3:6], rtol=0, atol=1e-10)):
                raise ValueError(f"X ray {i} violates receiver contract")
            for key in keys:
                arrays[f"ray_{i}_{key}"] = ray[key].copy()
            positions = ray["trajectory_ecef_km"]
            height = np.linalg.norm(positions, axis=1)-case.earth_radius_km
            body_dist = np.linalg.norm(positions-frozen["body"]["center_ecef_km"], axis=1)
            rows.append({"index": i, "path_km": float(ray["path_km"][-1]),
                         "apex_km": float(np.max(height)), "closest_body_distance_km": float(np.min(body_dist)),
                         "max_normalized_dispersion_residual": float(ray["max_normalized_dispersion_residual"])})
    arrays["legacy_smooth_replay"] = legacy_replay
    np.savez_compressed(output_dir / f"rays_x_{background}.npz", **arrays)
    (output_dir / "rays_summary.json").write_text(json.dumps({"branch":"X", "background":background, "rays": rows}, indent=2)+"\n",
                                                   encoding="utf-8")
    print("S5C_ASSEMBLED", len(rows), "center", rows[0], flush=True)
    return arrays


def x_receiver(case, model, frozen):
    """X polarization at the original fixed RX center and spatial carrier."""
    from dataclasses import replace
    rx = dict(frozen["rx"])
    basis, tangent = rx["basis_ecef"], rx["carrier_tangent_rad_m"]
    k0 = model.k0/1000.
    k_hat = (basis @ np.r_[np.sqrt(k0*k0-float(tangent@tangent)), tangent])/k0
    raw = MediumSnapshot.from_ah_model(model, rx["center_ecef_km"], case.medium_time_s)
    _, x_electric, _ = _limiting_electric_pair(k_hat, _unit_x_susceptibility(raw), rx["template_ecef"])
    field = np.r_[x_electric, np.cross(k_hat, x_electric)/ETA0_OHM]
    field /= np.sqrt(normal_poynting(field, basis[:, 0]))
    # Nondegenerate reference checks the X label without changing physical Ne.
    snapshot = replace(raw, Ne_m3=1.e6, B_ecef_T=raw.B_ecef_T*(PH_G/GYRO_MHZ_PER_T))
    ports = modal_ports(snapshot, basis, *tangent)
    x_ref, o_ref = ports.forward[1].electric_ecef, ports.forward[0].electric_ecef
    overlap_x = float(abs(np.vdot(field[:3], x_ref))/(np.linalg.norm(field[:3])*np.linalg.norm(x_ref)))
    overlap_o = float(abs(np.vdot(field[:3], o_ref))/(np.linalg.norm(field[:3])*np.linalg.norm(o_ref)))
    if overlap_x < .99 or overlap_o > .05:
        raise ValueError(f"fixed RX limiting X template disagrees with X reference: {overlap_x}, {overlap_o}")
    rx["template_ecef"] = field
    return rx, {"selected_branch":"X", "flux_W": float(normal_poynting(field, basis[:, 0])),
                "reference_X_overlap": overlap_x, "reference_O_overlap": overlap_o,
                "carrier_tangent_rad_m": tangent.tolist(), "radius_m": rx["radius_m"]}


def build_beam(output_dir=None, source_grid=51, max_spacing_m=200., beam_tag="", background="smooth",
               allow_legacy_smooth=False):
    import time
    output_dir = _output_dir(output_dir, background)
    started = time.perf_counter()
    case, model, frozen, source, aperture, anchor = x_context(source_grid, background)
    from .s5d_contract import ray_contract, beam_contract, contract_json, check_saved_contract
    expected_ray = ray_contract(background, case, model, frozen, source, aperture)
    with np.load(output_dir / f"rays_x_{background}.npz", allow_pickle=False) as saved:
        check_saved_contract(saved, "medium_contract_json", expected_ray, background=background,
                             context="assembled rays", allow_legacy_smooth=allow_legacy_smooth)
        legacy_replay = ("medium_contract_json" not in saved or
                         ("legacy_smooth_replay" in saved and bool(saved["legacy_smooth_replay"])))
        keys = ("path_km", "trajectory_ecef_km", "wavevector_ecef_rad_km", "group_time_s", "action_rad",
                "max_normalized_dispersion_residual")
        if (str(saved["branch"]) != "X" or not np.allclose(saved["source_tangent_rad_m"],
                aperture["source_tangent_rad_m"], rtol=0, atol=1e-13)):
            raise ValueError("X beam input does not match source ray gradient")
        rays = [{key: saved[f"ray_{i}_{key}"].copy() for key in keys} for i in range(9)]
        for ray in rays:
            ray["endpoint_ecef_km"] = ray["trajectory_ecef_km"][-1]
            ray["termination_status"] = "receiver_plane_crossed"
    rx, rx_info = x_receiver(case, model, frozen)
    z0 = aperture["source_Z"]
    beam = sample_natural_gaussian(model, rays, source.origin_ecef_km, source.basis_ecef,
        rx["basis_ecef"][:, 0], "X", power_W=aperture["O_full_spectral_power_W"],
        neighbor_m=30., momentum_step_rad_m=2.e-5, initial_hessian_rad_m2=z0.real,
        initial_imaginary_hessian_rad_m2=z0.imag, max_spacing_m=max_spacing_m,
        medium_time_s=case.medium_time_s, output_direction_cos_min=.05,
        transported_frame=True, field_sampler=continuous_field_sampler)
    snapshot = MediumSnapshot.from_ah_model(model, source.origin_ecef_km, case.medium_time_s)
    k = rays[0]["wavevector_ecef_rad_km"][0]/1000.
    limiting_x, _, _ = _limiting_electric_pair(k, _unit_x_susceptibility(snapshot), anchor)
    overlap = np.vdot(beam["fields_ecef"][0, 0, :3], limiting_x)
    overlap_norm = float(abs(overlap)/(np.linalg.norm(beam["fields_ecef"][0, 0, :3])*np.linalg.norm(limiting_x)))
    if overlap_norm < .99:
        raise ValueError(f"source X polarization and X beam disagree: {overlap_norm}")
    gauge = overlap/abs(overlap)
    aperture["O_envelope"] *= gauge
    aperture["source_coefficient_O"] *= gauge
    arrays = {"start_ecef_km":source.origin_ecef_km, "input_basis":source.basis_ecef,
              "output_normal":rx["basis_ecef"][:, 0], "source_Z":z0,
              "source_coefficient":aperture["source_coefficient_O"],
              "source_X_power_W":aperture["O_full_spectral_power_W"],
              "source_tangent_rad_m":aperture["source_tangent_rad_m"],
              "rx_template_ecef":rx["template_ecef"], "branch":"X"}
    source_values = {"coordinates_m":aperture["coordinates_m"], "weights_m2":aperture["weights_m2"],
        "electric_ecef_V_m":aperture["electric_ecef_V_m"], "magnetic_ecef_A_m":aperture["magnetic_ecef_A_m"],
        "X_envelope":aperture["O_envelope"], "source_coefficient_X":aperture["source_coefficient_O"],
        "source_Z":z0, "source_tangent_rad_m":aperture["source_tangent_rad_m"],
        "X_full_spectral_power_W":aperture["O_full_spectral_power_W"],
        "O_full_spectral_power_W":aperture["X_full_spectral_power_W"],
        "X_grid_power_W":aperture["O_grid_power_W"], "grid_spacing_m":aperture["grid_spacing_m"],
        "source_power_W":aperture["source_power_W"], "branch":"X"}
    contract = beam_contract(expected_ray, source, rx, source_grid, max_spacing_m)
    arrays["beam_contract_json"] = contract_json(contract)
    arrays["background"] = background
    arrays["legacy_smooth_replay"] = legacy_replay
    np.savez_compressed(output_dir / f"beam_x_{background}{beam_tag}.npz", **beam,
                        **{f"array_{key}":value for key,value in arrays.items()})
    np.savez_compressed(output_dir / f"source_x_{background}{beam_tag}.npz", **source_values)
    info = {"branch":"X", "source_mode_overlap":overlap_norm, "rx_template":rx_info,
            "sections":len(beam["planes_m"]), "section_spacing_max_m":max_spacing_m,
            "elapsed_s":time.perf_counter()-started}
    info["background"] = background
    info["beam_contract"] = contract
    (output_dir / f"beam_x_{background}{beam_tag}.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
    print("S5C_BEAM_COMPLETE", json.dumps({k: v for k, v in info.items() if k != "beam_contract"}), flush=True)
    return info


def load_beam(output_dir=None, source_grid=51, beam_tag="", background="smooth", allow_legacy_smooth=False):
    output_dir = _output_dir(output_dir, background)
    case, model, frozen, source, aperture, _ = x_context(source_grid, background)
    with np.load(output_dir / f"beam_x_{background}{beam_tag}.npz", allow_pickle=False) as saved:
        beam = {key: saved[key].copy() for key in saved.files if not key.startswith("array_")}
        arrays = {key[6:]: saved[key].copy() for key in saved.files if key.startswith("array_")}
    if str(arrays["branch"]) != "X":
        raise ValueError("X branch metadata missing from saved beam")
    phase = complex(arrays["source_coefficient"])/aperture["source_coefficient_O"]
    phase /= abs(phase)
    aperture["O_envelope"] *= phase
    aperture["source_coefficient_O"] *= phase
    rx, rx_info = x_receiver(case, model, frozen)
    from .s5d_contract import ray_contract, beam_contract, check_saved_contract
    if "beam_contract_json" in arrays:
        stored = json.loads(str(arrays["beam_contract_json"]))
        expected_ray = ray_contract(background, case, model, frozen, source, aperture)
        # The stored beam remains fixed while source quadrature may be refined.
        expected = beam_contract(expected_ray, source, rx, stored["source_grid"], stored["max_spacing_m"])
        check_saved_contract(arrays, "beam_contract_json", expected, background=background, context="beam",
                             allow_legacy_smooth=allow_legacy_smooth)
        # Validate the actual sampled vector source as well as scalar setup: the
        # spectral O/X polarization depends on the frozen source-frame basis.
        reference_aperture = (aperture if source_grid == stored["source_grid"] else
                              x_context(stored["source_grid"], background)[4])
        with np.load(output_dir / f"source_x_{background}{beam_tag}.npz", allow_pickle=False) as source_data:
            for key in ("coordinates_m", "electric_ecef_V_m", "magnetic_ecef_A_m", "source_Z", "source_tangent_rad_m"):
                if not np.allclose(source_data[key], reference_aperture[key], rtol=1.e-12, atol=1.e-15):
                    raise ValueError(f"beam source {key}: sampled vector source contract mismatch")
    elif not (background == "smooth" and allow_legacy_smooth):
        raise ValueError("beam: no physical contract; legacy smooth replay requires explicit opt-in")
    np.testing.assert_allclose(arrays["rx_template_ecef"], rx["template_ecef"], rtol=1e-12, atol=1e-12)
    return case, model, frozen, aperture, beam, arrays, rx, rx_info


def run_window(output_dir=None, *, grid=101, slices=480, source_grid=51, beam_tag="",
               strength=.05, span_sigma=6., extent_factor=6., with_split=False, background="smooth",
               allow_legacy_smooth=False):
    import time
    output_dir = _output_dir(output_dir, background)
    started = time.perf_counter()
    case, model, frozen, source, beam, arrays, rx_contract, rx_info = load_beam(
        output_dir, source_grid, beam_tag, background, allow_legacy_smooth)
    index = _window_index(case, arrays, beam, frozen["body"])
    rx = fixed_receiver(beam, arrays, rx_contract)
    kernel0 = forward_receiver_kernel(beam, arrays, 0, rx)
    q0, field0 = source["coordinates_m"], source["O_envelope"]
    h_bg = complex(grid_integral(kernel0, field0, q0, source["grid_spacing_m"]))
    context = _window_context(case, model, arrays, beam, index, selected_branch="X")
    radius = float(np.sqrt(2./np.min(np.linalg.eigvalsh(beam["Z_rad_m2"][index].imag))))
    axis = np.linspace(-extent_factor*radius, extent_factor*radius, grid)
    u, v = np.meshgrid(axis, axis, indexing="ij")
    q = np.stack((u, v), axis=-1)
    incident = propagate_to_section(beam, arrays, index, q0, field0, q)["field"]
    kernel = forward_receiver_kernel(beam, arrays, index, rx)
    h_from_window = grid_integral(kernel, incident, q, float(axis[1]-axis[0]))
    _, smooth, _ = _case_model("smooth")
    from .s5d_contract import window_contract, contract_json
    legacy_replay = ("beam_contract_json" not in arrays or
                     ("legacy_smooth_replay" in arrays and bool(arrays["legacy_smooth_replay"])))
    beam_spec = (json.loads(str(arrays["beam_contract_json"])) if "beam_contract_json" in arrays
                 else {"legacy_smooth_replay": True})
    window_spec = window_contract(beam_spec, smooth.provider, grid=grid, slices=slices,
        source_grid=source_grid, strength=strength, span_sigma=span_sigma,
        extent_factor=extent_factor, with_split=with_split)
    screen = corrected_screen(beam, arrays, context, q, incident, kernel, frozen["body"], smooth.provider,
                              slices=slices, span_sigma=span_sigma, strength=strength, with_split=with_split)
    delta = complex(screen["delta_H"])
    total = h_bg+delta
    omitted_power = max(0., source["X_full_spectral_power_W"]+source["O_full_spectral_power_W"]-
                        source["O_grid_power_W"])
    source_bound = float(np.sqrt(omitted_power))
    power = {"bg":abs(h_bg)**2, "delta":abs(delta)**2,
             "cross":2.*float(np.real(h_bg*np.conj(delta))), "total":abs(total)**2}
    pair = lambda z: [float(np.real(z)), float(np.imag(z))]
    distance = float(np.linalg.norm(context["center"]-frozen["body"]["center_ecef_km"]))
    result = {"case":f"x_{background}", "background":background, "branch":"X", "receive_branch":"X", "frequency_mhz":case.frequency_mhz,
              "H_bg":pair(h_bg), "delta_H":pair(delta), "H_total":pair(total), "power_components_W":power,
              "H_bg_via_window":pair(h_from_window),
              "background_composition_residual_abs":float(abs(h_from_window-h_bg)),
              "error_estimate":{"source_omitted_power_W":omitted_power,
                  "source_omitted_receiver_bound_sqrtW":source_bound,
                  "delta_omitted_receiver_bound_sqrtW":2.*source_bound},
              "grid":grid, "slices":slices, "source_grid":source_grid, "span_sigma":span_sigma,
              "strength":strength, "with_split":with_split, "window_contract":window_spec,
              "legacy_smooth_replay":legacy_replay,
              "window_extent_factor":extent_factor, "window_index":index,
              "window_center_ecef_km":context["center"].tolist(), "window_body_distance_km":distance,
              "body_center_ecef_km":frozen["body"]["center_ecef_km"].tolist(),
              "source_origin_ecef_km":arrays["start_ecef_km"].tolist(),
              "rx_center_ecef_km":rx_contract["center_ecef_km"].tolist(),
              "rx_plane_crossing_ecef_km":rx["intersection_ecef_km"].tolist(),
              "rx_plane_residual_m":rx["plane_residual_m"],
              "group_time_s":float(beam["samples_relative_m"][0, -1, 6]),
              "source_X_power_W":float(source["O_full_spectral_power_W"]),
              "source_O_power_W":float(source["X_full_spectral_power_W"]),
              "source_grid_X_power_W":float(source["O_grid_power_W"]),
              "screen_O_power_W":float(screen["other_forward_power_W"]),
              "screen_up_power_W":float(screen["up_power_W"]),
              "screen_background_O_power_W":float(screen["background_other_forward_power_W"]),
              "screen_background_up_power_W":float(screen["background_up_power_W"]),
              "other_channel_scope":"local outgoing power, not received O-mode power",
              "screen_unitarity_residual":float(screen["unitary_error"]),
              "background_screen_unitarity_residual":float(screen["S0_unitary_error"]),
              "screen_omitted_rx_amplitude_bound":float(screen["omitted_rx_amplitude_bound"]),
              "screen_feedback_norm_bound":float(screen["feedback_norm_bound"]),
              "screen_left_inverse_gain":float(screen["left_inverse_gain"]),
              "screen_right_inverse_gain":float(screen["right_inverse_gain"]),
              "screen_delta_operator_norm":float(np.linalg.svd(screen["S"]-screen["S0"], compute_uv=False)[...,0].max()),
              "screen_delta_field_norm":float(np.linalg.norm(screen["delta_field"])*screen["grid_spacing_m"]),
              "screen_conversion_residual":float(screen["conversion_residual"]),
              "rx_template":rx_info, "elapsed_s":time.perf_counter()-started}
    if with_split:
        result["split_delta_H"] = pair(screen["split_delta_H"])
    suffix = f"x_{background}_g{grid}_s{slices}_src{source_grid}{beam_tag}"
    if strength != .05:
        suffix += f"_strength{strength:.6g}"
    if with_split:
        suffix += "_split"
    (output_dir / f"case_{suffix}.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    with np.load(output_dir / f"rays_projected_x_{background}_part0.npz", allow_pickle=False) as ray:
        np.savez_compressed(output_dir / f"case_{suffix}.npz", H_bg=h_bg, delta_H=delta, H_total=total,
            path_ecef_km=ray["trajectory_ecef_km"], path_geom_km=ray["path_km"],
            path_group_time_s=ray["group_time_s"], source_origin_ecef_km=arrays["start_ecef_km"],
            source_basis_ecef=arrays["input_basis"], rx_center_ecef_km=rx_contract["center_ecef_km"],
            rx_basis_ecef=rx_contract["basis_ecef"], rx_intersection_ecef_km=rx["intersection_ecef_km"],
            rx_template_ecef=rx_contract["template_ecef"], body_center_ecef_km=frozen["body"]["center_ecef_km"],
            body_basis_ecef=np.column_stack((frozen["body"]["longitudinal_ecef"], frozen["body"]["parallel_ecef"],
                                            frozen["body"]["perpendicular_ecef"])),
            window_q_m=q, window_incident=incident, window_delta_field=screen["delta_field"],
            window_incident_left=screen["incident_left"], window_left_to_mid=screen["left_to_mid"],
            window_right_to_mid=screen["right_to_mid"], window_S=screen["S"], window_S0=screen["S0"],
            branch="X", receive_branch="X", background=background,
            beam_contract_json=arrays.get("beam_contract_json", ""),
            window_contract_json=contract_json(window_spec), legacy_smooth_replay=legacy_replay)
    print("S5C_CASE_COMPLETE", suffix, "H_bg", h_bg, "delta", delta,
          "composition_error", result["background_composition_residual_abs"],
          "elapsed_s", result["elapsed_s"], flush=True)
    return result


def source_control(output_dir=None, background="smooth", allow_legacy_smooth=False):
    output_dir = _output_dir(output_dir, background)
    with np.load(output_dir / f"case_x_{background}_g101_s480_src51.npz", allow_pickle=False) as data:
        q, incident, delta_field = (data[k].copy() for k in ("window_q_m", "window_incident", "window_delta_field"))
        h_ref, delta_ref = complex(data["H_bg"]), complex(data["delta_H"])
        saved_window = data["window_contract_json"].copy() if "window_contract_json" in data else None
    case, model, frozen, source, beam, arrays, contract, _ = load_beam(
        output_dir, source_grid=31, background=background, allow_legacy_smooth=allow_legacy_smooth)
    if saved_window is not None:
        from .s5d_contract import window_contract, check_contract
        _, smooth, _ = _case_model("smooth")
        beam_spec = (json.loads(str(arrays["beam_contract_json"])) if "beam_contract_json" in arrays
                     else {"legacy_smooth_replay": True})
        expected = window_contract(beam_spec, smooth.provider, grid=101, slices=480, source_grid=51,
                                   strength=.05, span_sigma=6., extent_factor=6., with_split=False)
        check_contract(saved_window, expected, context="source quadrature window")
    elif not (background == "smooth" and allow_legacy_smooth):
        raise ValueError("source quadrature window has no physical contract")
    index = _window_index(case, arrays, beam, frozen["body"])
    rx = fixed_receiver(beam, arrays, contract)
    kernel0 = forward_receiver_kernel(beam, arrays, 0, rx)
    h_coarse = grid_integral(kernel0, source["O_envelope"], source["coordinates_m"], source["grid_spacing_m"])
    coarse_incident = propagate_to_section(beam, arrays, index, source["coordinates_m"],
                                            source["O_envelope"], q)["field"]
    good = np.abs(incident) > 1.e-12*np.max(np.abs(incident))
    transfer = np.zeros_like(delta_field)
    transfer[good] = delta_field[good]/incident[good]
    spacing = float(q[1, 0, 0]-q[0, 0, 0])
    kernel = forward_receiver_kernel(beam, arrays, index, rx)
    delta_coarse = grid_integral(kernel, transfer*coarse_incident, q, spacing)
    result = {"H_bg_difference_abs":float(abs(h_ref-h_coarse)),
              "delta_H_difference_abs":float(abs(delta_ref-delta_coarse)),
              "masked_reference_field_norm_bound_sqrtW":float(np.linalg.norm(delta_field[~good])*spacing),
              "coarse_grid":31, "fine_grid":51, "branch":"X",
              "method":"same stored window operator and receiver; source quadrature only"}
    result["window_contract"] = json.loads(str(saved_window)) if saved_window is not None else None
    (output_dir / f"source_sampling_x_{background}.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print("S5C_SOURCE_CONTROL", json.dumps(result), flush=True)
    return result


def branch_diagnostics(output_dir=None, background="smooth"):
    """Check native X dispersion and its continued Maxwell beam polarization."""
    from dataclasses import replace
    output_dir = _output_dir(output_dir, background)
    case, model, _, _, _, _ = x_context(background=background)
    with np.load(output_dir / f"rays_projected_x_{background}_part0.npz", allow_pickle=False) as data:
        pos, k = data["trajectory_ecef_km"].copy(), data["wavevector_ecef_rad_km"].copy()
    height = np.linalg.norm(pos, axis=1)-case.earth_radius_km
    apex = int(np.argmax(height))
    ray_indices = []
    for altitude in (230., 250., 260.):
        for candidates in (np.arange(apex+1), np.arange(apex, len(height))):
            ray_indices.append(int(candidates[np.argmin(abs(height[candidates]-altitude))]))
    ray_indices.append(apex)
    ray_checks = []
    for i in ray_indices:
        roots = model.roots(pos[i], k[i], t=case.medium_time_s)
        n2 = float(k[i]@k[i])/model.k0**2
        ray_checks.append({"height_km":float(height[i]), "normalized_X_residual":float(abs(n2-roots["X"])),
                           "normalized_O_residual":float(abs(n2-roots["O"]))})
    with np.load(output_dir / f"beam_x_{background}.npz", allow_pickle=False) as data:
        samples, basis, tangent, fields = (data[k].copy() for k in
            ("samples_relative_m", "basis_suv_ecef", "p_rad_m", "fields_ecef"))
        start = data["array_start_ecef_km"].copy()
        beam_power = data["beam_power_W"].copy()
    s = samples[0]
    bh = np.linalg.norm(start+s[:, :3]/1000., axis=1)-case.earth_radius_km
    ba = int(np.argmax(bh))
    beam_indices = []
    for altitude in (230., 250., 260.):
        for candidates in (np.arange(ba+1), np.arange(ba, len(bh))):
            beam_indices.append(int(candidates[np.argmin(abs(bh[candidates]-altitude))]))
    beam_indices.append(ba)
    beam_checks = []
    for i in beam_indices:
        position = start+s[i, :3]/1000.
        raw = MediumSnapshot.from_ah_model(model, position, case.medium_time_s)
        snap = replace(raw, B_ecef_T=raw.B_ecef_T*(PH_G/GYRO_MHZ_PER_T))
        port = modal_ports(snap, basis[i], *tangent[0, i]).forward[1]
        electric = fields[0, i, :3]
        overlap = abs(np.vdot(electric, port.electric_ecef))/(np.linalg.norm(electric)*np.linalg.norm(port.electric_ecef))
        kv = s[i, 3:6]
        wave_residual = np.cross(kv, np.cross(kv, electric)) + (model.k0/1000.)**2*(snap.epsilon()@electric)
        residual = float(np.linalg.norm(wave_residual)/((model.k0/1000.)**2*np.linalg.norm(electric)))
        beam_checks.append({"height_km":float(bh[i]), "X_E_overlap":float(overlap),
                            "maxwell_relative_residual":residual,
                            "port_vs_ray_wavevector_rad_km":float(np.linalg.norm(port.k_ecef_rad_km-kv*1000.))})
    result = {"branch":"X", "native_dispersion":ray_checks, "beam_maxwell":beam_checks,
              "beam_power_min_W":float(np.min(beam_power)), "beam_power_max_W":float(np.max(beam_power)),
              "note":"Checks sample nondegenerate upward, turning and downward sections; interpolated beam residual includes interpolation error."}
    (output_dir / "branch_diagnostics.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print("S5C_BRANCH_DIAGNOSTICS", json.dumps({"max_X_residual":max(x["normalized_X_residual"] for x in ray_checks),
          "min_O_residual":min(x["normalized_O_residual"] for x in ray_checks),
          "min_X_overlap":min(x["X_E_overlap"] for x in beam_checks),
          "max_Maxwell_residual":max(x["maxwell_relative_residual"] for x in beam_checks)}), flush=True)
    return result


def medium_diagnostics(output_dir=None, background="smooth", allow_legacy_smooth=False):
    """Compare vector window sampling to the scalar ray Provider on both domains."""
    from .ecef_tid05_corrected import _batch_ne
    output_dir = _output_dir(output_dir, background)
    case, model, frozen, _, beam, arrays, _, _ = load_beam(
        output_dir, background=background, allow_legacy_smooth=allow_legacy_smooth)
    with np.load(output_dir / f"rays_projected_x_{background}_part0.npz", allow_pickle=False) as data:
        path = data["trajectory_ecef_km"].copy()
    path_points = path[np.unique(np.linspace(0, len(path)-1, 31, dtype=int))]
    index = _window_index(case, arrays, beam, frozen["body"])
    context = _window_context(case, model, arrays, beam, index, selected_branch="X")
    with np.load(output_dir / f"case_x_{background}_g101_s480_src51.npz", allow_pickle=False) as data:
        q = data["window_q_m"]
        ix = (0, q.shape[0]//2, q.shape[0]-1)
        selected = np.array([q[i, j] for i in ix for j in ix])
    window_points = np.concatenate([
        context["center"] + selected @ context["basis"][:, 1:].T / 1000.
        + offset * context["basis"][:, 0] / 1000.
        for offset in (-1200., 0., 1200.)], axis=0)
    def compare(points):
        scalar = np.array([model.provider.get_Ne_ecef(p, case.earth_radius_km,
                            t=case.medium_time_s) for p in points])
        vector = np.asarray(_batch_ne(case, model.provider, points))
        difference = np.abs(vector-scalar)
        return {"samples": len(points), "max_absolute_m3": float(np.max(difference)),
                "max_scaled_error": float(np.max(difference/np.maximum(np.abs(scalar), 1.)))}
    gyro, direction = model._magnetic_field(context["center"], t=case.medium_time_s)
    snapshot_b = context["snapshot"].B_ecef_T
    b_gyro = GYRO_MHZ_PER_T*np.linalg.norm(snapshot_b)
    b_direction = snapshot_b/np.linalg.norm(snapshot_b)
    result = {"background": background, "path": compare(path_points),
              "window": compare(window_points),
              "window_gyro_absolute_MHz": float(abs(gyro-b_gyro)),
              "window_B_direction_error": float(np.linalg.norm(direction-b_direction)),
              "density_note": "same Provider, scalar ray and vector local-window evaluation"}
    result["pass"] = bool(max(result["path"]["max_scaled_error"],
                               result["window"]["max_scaled_error"]) < 1.e-10
                          and result["window_gyro_absolute_MHz"] < 1.e-12
                          and result["window_B_direction_error"] < 1.e-12)
    (output_dir / "medium_consistency.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print("S5D_MEDIUM", json.dumps(result), flush=True)
    if not result["pass"]:
        raise ValueError("ray and window medium sampling disagree")
    return result


def o_regression(output_dir=OUT):
    from .s4y_fullpath import OUT as O_OUT, run_case
    output_dir = Path(output_dir)
    target = output_dir / "o_regression"
    run_case("smooth", grid=31, slices=40, output_dir=target)
    keys = ("H_bg", "delta_H", "H_total", "window_S", "window_S0", "window_incident", "window_delta_field")
    with np.load(O_OUT / "case_smooth_g31_s40_src51.npz", allow_pickle=False) as original, np.load(
            target / "case_smooth_g31_s40_src51.npz", allow_pickle=False) as rerun:
        differences = {key:float(np.max(np.abs(original[key]-rerun[key]))) for key in keys}
    result = {"scope":"smooth O 31x31/40-layer source, receiver and window replay",
              "max_abs_difference":differences, "pass":bool(max(differences.values()) < 1e-12)}
    (output_dir / "o_regression.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    if not result["pass"]:
        raise AssertionError("O-mode regression mismatch")
    print("S5C_O_REGRESSION", json.dumps(result), flush=True)
    return result


def run_controls(output_dir=None, workers=2, background="smooth", allow_legacy_smooth=False):
    output_dir = _output_dir(output_dir, background).resolve()
    jobs = {"transverse":[["--window", "--grid", "51", "--slices", "480"]],
            "longitudinal":[["--window", "--grid", "101", "--slices", "240"]],
            "longitudinal_fine":[["--window", "--grid", "51", "--slices", "960"]],
            "split":[["--window", "--grid", "51", "--slices", "480", "--with-split"]],
            "span":[["--window", "--grid", "51", "--slices", "640", "--span-sigma", "8"]],
            "zero":[["--window", "--grid", "101", "--slices", "2", "--strength", "0"]],
            "fine_beam":[["--beam", "--max-spacing-m", "100", "--beam-tag", "_fine"],
                         ["--window", "--beam-tag", "_fine"]],
            "source":[["--source-control"]]}
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def execute(item):
        name, commands = item
        with (output_dir / f"control_{name}.log").open("w", encoding="utf-8") as log:
            for arguments in commands:
                cmd = [sys.executable, "-u", "-m", "ray_wave_oneway.s5c_modes"] + arguments + ["--output-dir", str(output_dir), "--background", background]
                if allow_legacy_smooth:
                    cmd.append("--allow-legacy-smooth")
                process = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, check=False)
                if process.returncode:
                    raise RuntimeError(f"control {name} exited {process.returncode}; see control_{name}.log")
        return name

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(execute, item) for item in jobs.items()]
        for future in as_completed(futures):
            print("S5C_CONTROL_COMPLETE", future.result(), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--source", action="store_true")
    group.add_argument("--ray", type=int)
    group.add_argument("--other-rays", action="store_true")
    group.add_argument("--assemble", action="store_true")
    group.add_argument("--beam", action="store_true")
    group.add_argument("--window", action="store_true")
    group.add_argument("--source-control", action="store_true")
    group.add_argument("--controls", action="store_true")
    group.add_argument("--branch-diagnostics", action="store_true")
    group.add_argument("--medium-diagnostics", action="store_true")
    group.add_argument("--o-regression", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--background", choices=("smooth", "tid05", "bubble05"), default="smooth")
    parser.add_argument("--allow-legacy-smooth", action="store_true",
                        help="explicitly replay uncontracted historical smooth data")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--source-grid", type=int, default=51)
    parser.add_argument("--max-spacing-m", type=float, default=200.)
    parser.add_argument("--beam-tag", default="")
    parser.add_argument("--grid", type=int, default=101)
    parser.add_argument("--slices", type=int, default=480)
    parser.add_argument("--strength", type=float, default=.05)
    parser.add_argument("--span-sigma", type=float, default=6.)
    parser.add_argument("--with-split", action="store_true")
    args = parser.parse_args(argv)
    args.output_dir = _output_dir(args.output_dir, args.background)
    if args.source:
        source_metadata(args.output_dir, args.background)
    elif args.other_rays:
        launch_other_rays(args.output_dir, args.workers, args.background, args.allow_legacy_smooth)
    elif args.assemble:
        assemble_rays(args.output_dir, args.background, args.allow_legacy_smooth)
    elif args.beam:
        build_beam(args.output_dir, args.source_grid, args.max_spacing_m, args.beam_tag, args.background,
                   args.allow_legacy_smooth)
    elif args.window:
        run_window(args.output_dir, grid=args.grid, slices=args.slices, source_grid=args.source_grid,
                   beam_tag=args.beam_tag, strength=args.strength, span_sigma=args.span_sigma,
                   with_split=args.with_split, background=args.background,
                   allow_legacy_smooth=args.allow_legacy_smooth)
    elif args.source_control:
        source_control(args.output_dir, args.background, args.allow_legacy_smooth)
    elif args.controls:
        run_controls(args.output_dir, args.workers, args.background, args.allow_legacy_smooth)
    elif args.branch_diagnostics:
        branch_diagnostics(args.output_dir, args.background)
    elif args.medium_diagnostics:
        medium_diagnostics(args.output_dir, args.background, args.allow_legacy_smooth)
    elif args.o_regression:
        o_regression(args.output_dir)
    else:
        trace_part(args.ray, args.output_dir, args.background)


if __name__ == "__main__":
    main()
