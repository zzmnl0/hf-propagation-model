"""Fixed-source one-way AH/local-Maxwell comparison in a TID background."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.constants import c

from models.ne_provider_geocentric import (GeocentricParameterizedIonosphere3DProvider,
                                           geocentric_to_ecef)
from .ah_adapter import trace_to_plane
from .ecef_actual_field_integral import propagate_to_section
from .ecef_ground_receiver import _continued_gaussian
from .ecef_ground_scatter_screen import _context, _operators, _ports, _sample_ne, _screen
from .ecef_ground_source_link import controlled_model
from .ecef_ground_source_link import OUT as SOURCE_OUT, _low_layer_bound, _normal
from .ecef_actual_source import project_sampled_source_spectrum
from .ecef_natural_gaussian import sample_natural_gaussian, trace_natural_rays
from .ecef_receiver_integral import _blocks, grid_integral, receiver_kernel
from .ecef_selected_mode import selected_forward_mode
from .ecef_wideband_ground import fixed_contract, _fixed_receiver
from .local_wave import MediumSnapshot

OUT = Path(__file__).resolve().parents[1]/"output2/ray_wave_oneway/s4/s4u_tid"


def _models(amplitude=.05):
    case, smooth = controlled_model()
    params = {"enable": True, "n_components": 1, "amplitude_list": [float(amplitude)],
              "lambda_h_km_list": [300.], "period_s_list": [2400.],
              "az_deg_list": [45.], "z0_km": 280., "sigma_z_km": 70.,
              "phase_rad_list": [1.], "link_bearing_deg": case.bearing_deg}
    provider = GeocentricParameterizedIonosphere3DProvider(
        smooth.provider, tx_lat_deg=case.tx_lat_deg, tx_lon_deg=case.tx_lon_deg,
        link_bearing_deg=case.bearing_deg, earth_radius_km=case.earth_radius_km,
        tid_params=params)
    _, tid = controlled_model(provider=provider)
    return case, smooth, tid, params


def run_pilot(amplitude=.05):
    """Trace the actual TID center ray to the frozen receiver plane."""
    started = time.perf_counter()
    reference = fixed_contract()
    case, _, model, params = _models(amplitude)
    a, rx = reference["arrays"], reference["rx"]
    snapshot = MediumSnapshot.from_ah_model(model, a["start_ecef_km"], case.medium_time_s)
    port, _ = selected_forward_mode(snapshot, a["input_basis"], a["source_tangent_rad_m"], "O")
    ray = trace_to_plane(model, a["start_ecef_km"], port.k_ecef_rad_km,
                         a["target_ecef_km"], a["output_normal"], max_path_km=600.,
                         direction=1, max_step_km=.5, medium_time_s=case.medium_time_s)
    result = {"amplitude": float(amplitude), "parameters": params,
              "termination_status": ray["termination_status"],
              "elapsed_s": time.perf_counter()-started}
    if ray["termination_status"] == "receiver_plane_crossed":
        end = ray["trajectory_ecef_km"][-1]
        direction = ray["wavevector_ecef_rad_km"][-1]
        direction = direction/np.linalg.norm(direction)
        normal = rx["basis_ecef"][:, 0]
        denominator = float(np.dot(direction, normal))
        distance_km = float(np.dot(rx["center_ecef_km"]-end, normal)/denominator)
        intersection = end+distance_km*direction
        offset = 1000.*rx["basis_ecef"][:, 1:].T@(intersection-rx["center_ecef_km"])
        result.update({"rx_intersection_ecef_km": intersection.tolist(),
                       "rx_offset_m": offset.tolist(), "rx_offset_norm_m": float(np.linalg.norm(offset)),
                       "vacuum_distance_km": distance_km, "rx_forward_cosine": denominator})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/f"pilot_{int(round(amplitude*100)):02d}.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    print("S4u pilot", json.dumps(result), flush=True)
    return result


def _physical_source(n=21):
    with np.load(SOURCE_OUT/f"source_actual_{n}.npz", allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def build_tid_beam(amplitude=.05, *, neighbor_m=30., momentum_step_rad_m=2.e-5,
                   variant="standard", output_dir=None):
    """Reproject the frozen physical E/H then trace nine TID-background rays."""
    started = time.perf_counter()
    reference = fixed_contract()
    case, smooth, model, params = _models(amplitude)
    arrays = dict(reference["arrays"])
    source = _physical_source()
    smooth_spectral = project_sampled_source_spectrum(source, arrays, case, smooth)
    spectral = project_sampled_source_spectrum(source, arrays, case, model)
    middle = source["coordinates_m"].shape[0]//2
    ratio = spectral["O_envelope"][middle, middle]/smooth_spectral["O_envelope"][middle, middle]
    power_ratio = spectral["port_power_W"][0]/smooth_spectral["port_power_W"][0]
    arrays["source_coefficient_O"] = arrays["source_coefficient_O"]*ratio
    arrays["source_O_power_W"] = float(arrays["source_O_power_W"]*power_ratio)
    print("S4u TID source projection and nine AH rays", flush=True)
    rays = trace_natural_rays(model, arrays["start_ecef_km"], arrays["input_basis"],
                              arrays["source_tangent_rad_m"], arrays["target_ecef_km"],
                              arrays["output_normal"], "O", neighbor_m=neighbor_m,
                              momentum_step_rad_m=momentum_step_rad_m, medium_time_s=case.medium_time_s)
    z = arrays["source_Z"]
    beam = sample_natural_gaussian(
        model, rays, arrays["start_ecef_km"], arrays["input_basis"],
        arrays["output_normal"], "O", waist_m=5000., power_W=float(arrays["source_O_power_W"]),
        neighbor_m=neighbor_m, momentum_step_rad_m=momentum_step_rad_m, initial_hessian_rad_m2=z.real,
        initial_imaginary_hessian_rad_m2=z.imag, max_spacing_m=150.,
        max_phase_step=.03, medium_time_s=case.medium_time_s)
    output_dir = OUT if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = {"beam__"+key: value for key, value in beam.items()}
    data.update({"center_path_ecef_km": rays[0]["trajectory_ecef_km"],
                 "source_coefficient_O": arrays["source_coefficient_O"],
                 "source_O_power_W": arrays["source_O_power_W"],
                 "source_center_ratio": ratio, "source_power_ratio": power_ratio,
                 "amplitude": float(amplitude), "neighbor_m": neighbor_m,
                 "momentum_step_rad_m": momentum_step_rad_m,
                 "tid_parameters_json": json.dumps(params, sort_keys=True),
                 "source_start_ecef_km": arrays["start_ecef_km"],
                 "source_target_ecef_km": arrays["target_ecef_km"]})
    suffix = "" if variant == "standard" else f"_{variant}"
    np.savez_compressed(output_dir/f"tid_beam_{int(round(amplitude*100)):02d}{suffix}.npz", **data)
    print(f"S4u TID beam saved in {time.perf_counter()-started:.1f} s; "
          f"source power ratio={power_ratio:.9g}", flush=True)
    return beam


def _beam_for(name, reference, amplitude, variant="standard"):
    arrays = dict(reference["arrays"])
    if name == "smooth":
        return arrays, reference["beam"]
    suffix = "" if variant == "standard" else f"_{variant}"
    path = OUT/f"tid_beam_{int(round(amplitude*100)):02d}{suffix}.npz"
    with np.load(path, allow_pickle=False) as data:
        if float(data["amplitude"]) != float(amplitude):
            raise ValueError("TID beam amplitude does not match requested background")
        if "tid_parameters_json" not in data:
            raise ValueError("cached beam lacks TID scenario metadata; rebuild it")
        _, _, _, expected = _models(amplitude)
        if json.loads(str(data["tid_parameters_json"])) != expected:
            raise ValueError("cached TID parameters differ from current background")
        if not (np.array_equal(data["source_start_ecef_km"], arrays["start_ecef_km"])
                and np.array_equal(data["source_target_ecef_km"], arrays["target_ecef_km"])):
            raise ValueError("cached AH source or target plane has changed")
        beam = {key[6:]: data[key] for key in data.files if key.startswith("beam__")}
        arrays["source_coefficient_O"] = data["source_coefficient_O"]
        arrays["source_O_power_W"] = float(data["source_O_power_W"])
    return arrays, beam


def _window_index(case, arrays, beam, body):
    positions = arrays["start_ecef_km"]+beam["samples_relative_m"][0, :, :3]/1000.
    heights = np.linalg.norm(positions, axis=1)-case.earth_radius_km
    apex = int(np.argmax(heights))
    # Place the naturally moving transverse plane at the fixed body's projection.
    normal = beam["basis_suv_ecef"][:, :, 0]
    signed = np.einsum("ij,ij->i", positions-body["center_ecef_km"], normal)
    return apex+int(np.argmin(abs(signed[apex:])))


def _complex(value):
    return [float(np.real(value)), float(np.imag(value))]


def _arrival(case, arrays, beam, rx):
    direction = beam["samples_relative_m"][0, -1, 3:6].copy()
    direction /= np.linalg.norm(direction)
    up = rx["intersection_ecef_km"]/np.linalg.norm(rx["intersection_ecef_km"])
    lon = np.arctan2(up[1], up[0])
    east = np.array([-np.sin(lon), np.cos(lon), 0.])
    north = np.cross(up, east)
    bearing = float(np.degrees(np.arctan2(np.dot(-direction, east),
                                          np.dot(-direction, north))) % 360.)
    elevation = float(np.degrees(np.arcsin(np.clip(np.dot(-direction, up), -1., 1.))))
    pos = arrays["start_ecef_km"]+beam["samples_relative_m"][0, :, :3]/1000.
    return bearing, elevation, float(np.max(np.linalg.norm(pos, axis=1)-case.earth_radius_km))


def run_scenario(name, grid=51, slices=5, amplitude=.05, strength=.05, extent_factor=4.5,
                 beam_variant="standard"):
    """One background: compare the same local absolute perturbation with S0."""
    if name not in ("smooth", "tid"):
        raise ValueError("background must be smooth or tid")
    started = time.perf_counter()
    reference = fixed_contract()
    case, smooth, tid, params = _models(amplitude)
    model = smooth if name == "smooth" else tid
    arrays, beam = _beam_for(name, reference, amplitude, beam_variant)
    body = reference["body"]
    source = _physical_source()
    spectral = project_sampled_source_spectrum(source, arrays, case, model)
    sampled = spectral["O_envelope"]
    rx = _fixed_receiver(beam, arrays, case, reference["rx"])
    j = _window_index(case, arrays, beam, body)
    context = _context(beam, arrays, case=case, model=model, index_override=j)
    q0 = source["coordinates_m"]
    dx0 = q0[1, 0, 0]-q0[0, 0, 0]
    kernel0 = receiver_kernel(beam, arrays, 0, rx=rx, frequency_mhz=case.frequency_mhz)
    h_bg = grid_integral(kernel0, sampled, q0, dx0)
    radius = np.sqrt(2./np.min(np.linalg.eigvalsh(beam["Z_rad_m2"][j].imag)))
    axis = np.linspace(-extent_factor*radius, extent_factor*radius, grid)
    u, v = np.meshgrid(axis, axis, indexing="ij")
    q = np.stack((u, v), axis=-1)
    incident = propagate_to_section(beam, arrays, j, q0, sampled, q)["field"]
    kernel = receiver_kernel(beam, arrays, j, rx=rx, frequency_mhz=case.frequency_mhz)
    h_bg_window = grid_integral(kernel, incident, q, axis[1]-axis[0])
    screen = _screen(beam, arrays, context, grid, slices, strength=strength,
                     incident_override=incident, H_bg_override=h_bg,
                     fixed_body=body, receiver_kernel_override=kernel,
                     perturbation_reference_provider=smooth.provider, extent_factor=extent_factor)
    delta = screen["delta_H"]
    total = h_bg+delta
    powers = np.array([abs(h_bg)**2, abs(delta)**2,
                       2.*np.real(h_bg*np.conj(delta)), abs(total)**2])
    body_offset = 1000.*(context["center"]-body["center_ecef_km"])
    bearing, elevation, height = _arrival(case, arrays, beam, rx)
    k0 = 2.*np.pi*case.frequency_mhz*1.e6/c
    z_ground, _, gouy_step = _continued_gaussian(beam["Z_rad_m2"][-1],
                                                rx["vacuum_distance_m"], k0)
    radii = np.sqrt(2./np.linalg.eigvalsh(.5*(z_ground.imag+z_ground.imag.T)))
    end = arrays["start_ecef_km"]+beam["samples_relative_m"][0, -1, :3]/1000.
    direction = beam["samples_relative_m"][0, -1, 3:6]
    direction = direction/np.linalg.norm(direction)
    exit_radius = np.sqrt(2./np.min(np.linalg.eigvalsh(
        .5*(beam["Z_rad_m2"][-1].imag+beam["Z_rad_m2"][-1].imag.T))))
    rx_bound = _low_layer_bound(model, end, -direction, rx["intersection_ecef_km"],
                                -reference["rx"]["basis_ecef"][:, 0],
                                beam["basis_suv_ecef"][-1, :, 1:], exit_radius,
                                case.medium_time_s)
    tx = geocentric_to_ecef(case.tx_lat_deg, case.tx_lon_deg, 0., case.earth_radius_km)
    start_normal = _normal(model, arrays["start_ecef_km"],
                           beam["samples_relative_m"][0, 0, 3:6]*1000., case.medium_time_s)
    tx_bound = _low_layer_bound(model, arrays["start_ecef_km"], start_normal,
                                tx, tx/np.linalg.norm(tx), arrays["input_basis"][:, 1:],
                                5000., case.medium_time_s)
    body_ne_smooth = float(_sample_ne(case, smooth.provider, body["center_ecef_km"]))
    body_ne_background = float(_sample_ne(case, model.provider, body["center_ecef_km"]))
    info = {"background": name, "grid": int(grid), "slices": int(slices),
            "extent_factor": float(extent_factor),
            "tid_parameters": params, "H_bg": _complex(h_bg), "DeltaH": _complex(delta),
            "H_total": _complex(total), "split_DeltaH": _complex(screen["split_delta_H"]),
            "power_components_W": powers.tolist(),
            "ground_intersection_ecef_km": rx["intersection_ecef_km"].tolist(),
            "ground_offset_m": rx["receiver_offset_ground_m"].tolist(),
            "ground_beam_radii_m": radii.tolist(), "arrival_azimuth_deg": bearing,
            "arrival_elevation_deg": elevation, "reflection_apex_km": height,
            "group_time_ah_s": float(beam["samples_relative_m"][0, -1, 6]),
            "group_time_total_s": float(beam["samples_relative_m"][0, -1, 6] +
                (1000.*np.linalg.norm(arrays["start_ecef_km"]-tx)+rx["vacuum_distance_m"])/c),
            "low_layer_tx_bound_O_X_rad": np.asarray(tx_bound).tolist(),
            "low_layer_rx_bound_O_X_rad": np.asarray(rx_bound).tolist(),
            "vacuum_gouy_max_step_rad": float(gouy_step),
            "window_center_ecef_km": context["center"].tolist(),
            "window_center_minus_body_ecef_m": body_offset.tolist(),
            "window_body_center_longitudinal_offset_m": float(np.dot(body_offset, context["basis"][:, 0])),
            "window_background_transfer_relative_mismatch": float(abs(h_bg_window-h_bg)/max(abs(h_bg), 1.e-300)),
            "window_x_scattered_power_W": screen["X_power_W"],
            "window_up_scattered_power_W": screen["up_power_W"],
            "window_background_x_power_W": screen["background_X_power_W"],
            "window_background_up_power_W": screen["background_up_power_W"],
            "window_delta_operator_norm": float(np.linalg.svd(screen["S"]-screen["S0"],
                                                                 compute_uv=False)[..., 0].max()),
            "window_delta_field_norm": float(np.linalg.norm(screen["delta_field"])*screen["grid_spacing_m"]),
            "window_feedback_norm_bound": screen["feedback_norm_bound"],
            "window_omitted_rx_amplitude_bound": screen["omitted_rx_amplitude_bound"],
            "window_split_relative_error": screen["split_relative_error"],
            "window_angular_spectrum_999_sin_theta": screen["angular_spectrum_999_sin_theta"],
            "window_body_edge_max": float(max(np.max(screen["body"][[0, -1], :]), np.max(screen["body"][:, [0, -1]]))),
            "window_incident_edge_relative_max": float(max(np.max(abs(incident[[0, -1], :])), np.max(abs(incident[:, [0, -1]])))/max(np.max(abs(incident)), 1.e-300)),
            "source_non_O_positive_power_W": spectral["non_O_positive_power_W"],
            "source_sampled_normal_flux_W": spectral["sampled_normal_flux_W"],
            "source_O_port_power_W": float(spectral["port_power_W"][0]),
            "source_local_O_relative_l2": spectral["relative_to_local_O_l2"],
            "source_spectrum_reconstruction_relative": spectral["spectrum_state_reconstruction_relative"],
            "source_frozen_Ne_m3": spectral["frozen_source_Ne_m3"],
            "max_symplectic_residual": float(np.max(beam["symplectic_residual"])),
            "window_symplectic_residual": float(beam["symplectic_residual"][j]),
            "final_symplectic_residual": float(beam["symplectic_residual"][-1]),
            "max_symplectic_residual_height_km": float(np.linalg.norm(
                arrays["start_ecef_km"]+beam["samples_relative_m"][0,
                    int(np.argmax(beam["symplectic_residual"])), :3]/1000.)-case.earth_radius_km),
            "min_mode_gap_rad_m": float(np.min(beam["mode_gap_rad_m"])),
            "max_mode_wave_error_rad_m": float(beam["max_mode_wave_error_rad_m"]),
            "max_ray_shell_residual": float(beam["max_ray_shell_residual"]),
            "body_center_N0_m3": body_ne_smooth, "body_center_background_m3": body_ne_background,
            "body_center_deltaNe_m3": strength*body_ne_smooth,
            "body_center_total_Ne_m3": body_ne_background+strength*body_ne_smooth,
            "elapsed_s": time.perf_counter()-started}
    if grid >= 101:
        source31 = _physical_source(31)
        s31 = project_sampled_source_spectrum(source31, arrays, case, model)
        q31 = source31["coordinates_m"]
        dx31 = q31[1, 0, 0]-q31[0, 0, 0]
        h31 = grid_integral(kernel0, s31["O_envelope"], q31, dx31)
        incident31 = propagate_to_section(beam, arrays, j, q31, s31["O_envelope"], q)["field"]
        delta_ratio = (screen["S"]-screen["S0"])[..., 2, 0]/screen["S0"][..., 2, 0]
        d31 = grid_integral(kernel, incident31*delta_ratio, q, axis[1]-axis[0])
        # The archived pointwise O representation uses the same physical E/H.
        # Its source-plane medium is Chapman; record the TID Ne change below.
        local_field = propagate_to_section(beam, arrays, j, q0, source["O_envelope"], q)["field"]
        tangents = screen["tangents_rad_m"]
        operator = _operators(screen["mid_ne_m3"], tangents[..., 0], tangents[..., 1],
                              context["tensor"], context["snapshot"].omega)
        forward, backward = _ports(operator, context["references"])
        difference_eh = forward[..., :, 0]*(incident-local_field)[..., None]
        mid = grid//2
        center_ports = np.concatenate((forward[mid, mid], backward[mid, mid]), axis=-1)
        residual = np.linalg.solve(center_ports, difference_eh[..., None])[..., 0]
        residual_power = float(np.sum(abs(residual)**2)*(axis[1]-axis[0])**2)
        spectrum = np.fft.fft2(residual, axes=(0, 1))
        weight = np.sum(abs(spectrum)**2, axis=-1)
        k = 2.*np.pi*np.fft.fftfreq(grid, d=axis[1]-axis[0])
        ku, kv = np.meshgrid(k, k, indexing="ij")
        tail = float(np.sum(weight[np.hypot(ku, kv) > .042*k0])/max(np.sum(weight), 1.e-300))
        canonical = _blocks(beam, j)@np.linalg.inv(_blocks(beam, 0))
        source_extent = float(np.max(np.linalg.norm(q0, axis=-1)))
        mapped_cone = float(np.linalg.norm(canonical[2:, :2], 2)*source_extent/k0 +
                            np.linalg.norm(canonical[2:, 2:], 2)*.04)
        extent = float(q[-1, mid, 0]-q[mid, mid, 0])
        tangent_gradient = np.column_stack(((tangents[-1, mid]-tangents[mid, mid])/extent,
                                            (tangents[mid, -1]-tangents[mid, mid])/extent))
        inscribed_cone = float(extent*np.linalg.svd(tangent_gradient, compute_uv=False)[-1]/k0)
        margin = 1.25*info["window_delta_operator_norm"]
        residual_delta = (margin*np.sqrt(residual_power*max(0., 1.-tail))+
                          2.*np.sqrt(residual_power*tail))/(1.-info["window_feedback_norm_bound"])
        source_points = arrays["start_ecef_km"]+q0@arrays["input_basis"][:, 1:].T/1000.
        source_ne = _sample_ne(case, model.provider, source_points)
        source_ne0 = _sample_ne(case, smooth.provider, source_points)
        info.update({"source_grid31_H_bg": _complex(h31), "source_grid31_DeltaH": _complex(d31),
                     "source_grid21_to31_H_bg_abs": float(abs(h31-h_bg)),
                     "source_grid21_to31_DeltaH_abs": float(abs(d31-delta)),
                     "source_window_EH_residual_power_W": residual_power,
                     "source_window_EH_residual_outside_cone_fraction": tail,
                     "source_window_EH_residual_delta_estimate_abs": float(residual_delta),
                     "source_window_mapped_cone_sin": mapped_cone,
                     "window_sampled_tangent_inscribed_cone_sin": inscribed_cone,
                     "source_window_cone_valid": bool(inscribed_cone >= .042 and mapped_cone <= .042),
                     "source_plane_max_tid_delta_ne_m3": float(np.max(abs(source_ne-source_ne0))),
                     "source_same_center_EH_max_abs": float(max(
                         np.max(abs(source31["electric_ecef"][15, 15]-source["electric_ecef"][10, 10])),
                         np.max(abs(source31["magnetic_ecef"][15, 15]-source["magnetic_ecef"][10, 10]))))})
    OUT.mkdir(parents=True, exist_ok=True)
    label = name if name == "smooth" else f"{name}_{int(round(amplitude*100)):02d}"
    suffix = "" if abs(extent_factor-4.5) < 1.e-12 else f"_extent{extent_factor:g}"
    suffix += "" if beam_variant == "standard" else f"_{beam_variant}"
    stem = OUT/f"{label}_{grid}x{slices}{suffix}"
    stem.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    np.savez_compressed(stem.with_suffix(".npz"), H_bg=h_bg, DeltaH=delta, H_total=total,
                        power_components_W=powers, path_ecef_km=(arrays["start_ecef_km"]+
                        beam["samples_relative_m"][0, :, :3]/1000.),
                        rx_intersection_ecef_km=rx["intersection_ecef_km"],
                        window_coordinates_m=screen["coordinates_m"],
                        window_ne_m3=screen["mid_ne_m3"], window_body=screen["body"],
                        window_incident=incident, window_delta_field=screen["delta_field"],
                        window_S=screen["S"], window_S0=screen["S0"])
    print(f"S4u {name} {grid}x{slices}: Hbg={h_bg} delta={delta}; {info['elapsed_s']:.1f} s", flush=True)
    return info


def _as_complex(pair):
    return complex(float(pair[0]), float(pair[1]))


def _budget(coarse, fine):
    """Finite-sample estimate under the inherited single-O window contract."""
    d = _as_complex(fine["DeltaH"])
    h = _as_complex(fine["H_bg"])
    rho = fine["window_feedback_norm_bound"]
    if rho >= 1. or not fine["source_window_cone_valid"]:
        raise ValueError("feedback or sampled source cone contract is not satisfied")
    op = 1.25*fine["window_delta_operator_norm"]
    non_o = 2.*fine["source_non_O_positive_power_W"]
    tx = float(np.max(fine["low_layer_tx_bound_O_X_rad"]))
    rx = float(np.max(fine["low_layer_rx_bound_O_X_rad"]))
    delta_terms = {
        "spatial_grid_and_layers": abs(d-_as_complex(coarse["DeltaH"])),
        "source_grid_21_to_31": fine["source_grid21_to31_DeltaH_abs"],
        "split_screen": abs(d-_as_complex(fine["split_DeltaH"])),
        "generated_X_up_with_feedback": fine["window_omitted_rx_amplitude_bound"],
        "non_O_input": 2.*np.sqrt(non_o)/(1.-rho),
        "background_return_cross": op*np.sqrt(fine["window_background_up_power_W"])/(1.-rho)**2,
        "source_EH_residual": fine["source_window_EH_residual_delta_estimate_abs"],
        "low_layer_tx": 2.*np.sin(tx/2.)*op/(1.-rho),
        "low_layer_rx": 2.*np.sin(rx/2.)*fine["window_delta_field_norm"]/(1.-rho),
    }
    bg_terms = {
        "window_transfer": abs(h)*fine["window_background_transfer_relative_mismatch"],
        "source_grid_21_to_31": fine["source_grid21_to31_H_bg_abs"],
        "source_EH_residual": np.sqrt(fine["source_window_EH_residual_power_W"]),
        "non_O_input": np.sqrt(non_o),
        "background_X_up": (np.sqrt(fine["window_background_x_power_W"])+
                            np.sqrt(fine["window_background_up_power_W"]))/(1.-rho),
        "low_layers": abs(h)*(2.*np.sin(tx/2.)+2.*np.sin(rx/2.))/(1.-rho),
    }
    delta_terms = {key: float(value) for key, value in delta_terms.items()}
    bg_terms = {key: float(value) for key, value in bg_terms.items()}
    delta_abs, bg_abs = sum(delta_terms.values()), sum(bg_terms.values())
    return {"delta_terms_abs": delta_terms, "background_terms_abs": bg_terms,
            "delta_estimate_abs": delta_abs, "background_estimate_abs": bg_abs,
            "delta_estimate_relative": float(delta_abs/max(abs(d), 1.e-300)),
            "background_estimate_relative": float(bg_abs/max(abs(h), 1.e-300))}


def compile_results(amplitude=.01, *, status="in_progress", extra_tid_error=0.,
                    extra_tid_bg_error=0.):
    """Publish four amplitudes and fixed physical geometry for plots and review."""
    def read_json(stem):
        return json.loads((OUT/f"{stem}.json").read_text(encoding="utf-8"))
    smooth_coarse, smooth_fine = read_json("smooth_51x5"), read_json("smooth_101x9")
    label = f"tid_{int(round(amplitude*100)):02d}"
    tid_coarse, tid_fine = read_json(f"{label}_51x5"), read_json(f"{label}_101x9")
    smooth_budget, tid_budget = _budget(smooth_coarse, smooth_fine), _budget(tid_coarse, tid_fine)
    domain_path = OUT/f"{label}_135x9_extent6.json"
    domain_difference = 0.
    if domain_path.exists():
        domain = json.loads(domain_path.read_text(encoding="utf-8"))
        domain_difference = abs(_as_complex(domain["DeltaH"])-_as_complex(tid_fine["DeltaH"]))
    tid_budget["delta_terms_abs"]["larger_window"] = float(domain_difference)
    tid_budget["delta_terms_abs"]["neighbor_ray_refinement"] = float(extra_tid_error)
    tid_budget["delta_estimate_abs"] += float(extra_tid_error)+float(domain_difference)
    tid_budget["background_terms_abs"]["neighbor_ray_refinement"] = float(extra_tid_bg_error)
    tid_budget["background_estimate_abs"] += float(extra_tid_bg_error)
    tid_budget["delta_estimate_relative"] = tid_budget["delta_estimate_abs"]/max(
        abs(_as_complex(tid_fine["DeltaH"])), 1.e-300)
    tid_budget["background_estimate_relative"] = tid_budget["background_estimate_abs"]/max(
        abs(_as_complex(tid_fine["H_bg"])), 1.e-300)
    reference = fixed_contract()
    case, smooth, tid, params = _models(amplitude)
    body = reference["body"]
    body_basis = np.column_stack((body["longitudinal_ecef"], body["parallel_ecef"],
                                  body["perpendicular_ecef"]))
    parallel = np.linspace(-12000., 12000., 101)
    perpendicular = np.linspace(-3600., 3600., 101)
    u, v = np.meshgrid(parallel, perpendicular, indexing="ij")
    q = np.stack((u, v), axis=-1)
    points = body["center_ecef_km"]+q@body_basis[:, 1:].T/1000.
    ne_smooth = _sample_ne(case, smooth.provider, points)
    ne_tid = _sample_ne(case, tid.provider, points)
    delta_ne = .05*ne_smooth*np.exp(-(u/4000.)**2-(v/1200.)**2)
    with np.load(OUT/"smooth_101x9.npz", allow_pickle=False) as s, \
         np.load(OUT/f"{label}_101x9.npz", allow_pickle=False) as t:
        h00, h01, ds = complex(s["H_bg"]), complex(s["H_total"]), complex(s["DeltaH"])
        h10, h11, dt = complex(t["H_bg"]), complex(t["H_total"]), complex(t["DeltaH"])
        tx = geocentric_to_ecef(case.tx_lat_deg, case.tx_lon_deg, 0., case.earth_radius_km)
        np.savez_compressed(OUT/"results.npz", earth_radius_km=case.earth_radius_km,
            frequency_mhz=case.frequency_mhz, smooth_path_ecef_km=s["path_ecef_km"],
            tid_path_ecef_km=t["path_ecef_km"], tx_ecef_km=tx,
            rx_ecef_km=reference["rx"]["center_ecef_km"],
            body_center_ecef_km=body["center_ecef_km"], body_basis_ecef=body_basis,
            body_plane_coordinates_m=q, body_plane_ne_smooth_m3=ne_smooth,
            body_plane_ne_tid_m3=ne_tid, body_plane_delta_ne_m3=delta_ne,
            smooth_rx_intersection_ecef_km=s["rx_intersection_ecef_km"],
            tid_rx_intersection_ecef_km=t["rx_intersection_ecef_km"],
            H00=h00, H01=h01, H10=h10, H11=h11, delta_H_smooth=ds, delta_H_tid=dt,
            power_smooth_W=s["power_components_W"], power_tid_W=t["power_components_W"],
            delta_error_abs_smooth=smooth_budget["delta_estimate_abs"],
            delta_error_abs_tid=tid_budget["delta_estimate_abs"])
    interaction = dt-ds
    error_sum = smooth_budget["delta_estimate_abs"]+tid_budget["delta_estimate_abs"]
    summary = {"status": status, "frequency_mhz": case.frequency_mhz,
               "tid_parameters": params, "source_contract": "fixed sampled physical E/H at 8 MHz",
               "source_EH_residual_reference": {
                   "actual_spectral_projection": "each background uses its own actual source-plane port",
                   "pointwise_O_comparison": "archived Chapman pointwise-O representation of the same physical E/H",
                   "tid_source_plane_max_abs_delta_Ne_m3": tid_fine["source_plane_max_tid_delta_ne_m3"],
                   "tid_source_plane_max_abs_delta_plasma_X": float(
                       tid.plasma_coefficient*tid_fine["source_plane_max_tid_delta_ne_m3"]/
                       (case.frequency_mhz*1.e6)**2),
                   "scope": "finite low-layer approximation indicator, not a recomputed TID pointwise-O field"},
               "receiver_contract": "fixed ECEF center, plane, aperture, polarization and carrier",
               "local_body_contract": "same absolute deltaNe=N0*eta at fixed ECEF position",
               "smooth": smooth_fine, "tid": tid_fine,
               "responses": {"H00": _complex(h00), "H01": _complex(h01),
                             "H10": _complex(h10), "H11": _complex(h11),
                             "DeltaH_smooth": _complex(ds), "DeltaH_tid": _complex(dt),
                             "interaction": _complex(interaction), "interaction_abs": float(abs(interaction))},
               "smooth_error_estimate": smooth_budget, "tid_error_estimate": tid_budget,
               "interaction_error_estimate_abs_sum": float(error_sum),
               "interaction_over_estimate": float(abs(interaction)/max(error_sum, 1.e-300)),
               "estimate_scope": "Finite spatial/source samples, sampled 4-port cone and single-O "
                                 "adiabatic paraxial thin-window approximation; not a rigorous continuous bound."}
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("S4u results saved; delta relative estimates:", smooth_budget["delta_estimate_relative"],
          tid_budget["delta_estimate_relative"], "interaction/error", summary["interaction_over_estimate"], flush=True)
    return summary


def run_complete():
    """Reproduce the frozen 1% comparison and its one ray-spacing check."""
    amplitude = .01
    reference = fixed_contract()
    for variant, neighbor, momentum in (("standard", 30., 2.e-5), ("refined", 15., 1.e-5)):
        suffix = "" if variant == "standard" else f"_{variant}"
        path = OUT/f"tid_beam_01{suffix}.npz"
        if path.exists():
            _beam_for("tid", reference, amplitude, variant)
        else:
            build_tid_beam(amplitude, neighbor_m=neighbor,
                           momentum_step_rad_m=momentum, variant=variant)
    run_scenario("smooth", 51, 5, amplitude)
    run_scenario("smooth", 101, 9, amplitude)
    run_scenario("tid", 51, 5, amplitude)
    standard = run_scenario("tid", 101, 9, amplitude)
    run_scenario("tid", 135, 9, amplitude, extent_factor=6.)
    refined = run_scenario("tid", 101, 9, amplitude, beam_variant="refined")
    return _finalize(standard, refined, amplitude)


def _finalize(standard, refined, amplitude=.01):
    delta_error = abs(_as_complex(refined["DeltaH"])-_as_complex(standard["DeltaH"]))
    bg_error = abs(_as_complex(refined["H_bg"])-_as_complex(standard["H_bg"]))
    summary = compile_results(amplitude, status="pending_independent_review",
                              extra_tid_error=delta_error, extra_tid_bg_error=bg_error)
    summary["neighbor_ray_refinement"] = {
        "standard": {"neighbor_m": 30., "momentum_step_rad_m": 2.e-5,
                     "max_symplectic_residual": standard["max_symplectic_residual"],
                     "max_symplectic_residual_height_km": standard["max_symplectic_residual_height_km"],
                     "window_symplectic_residual": standard["window_symplectic_residual"],
                     "final_symplectic_residual": standard["final_symplectic_residual"]},
        "refined": {"neighbor_m": 15., "momentum_step_rad_m": 1.e-5,
                    "max_symplectic_residual": refined["max_symplectic_residual"],
                    "max_symplectic_residual_height_km": refined["max_symplectic_residual_height_km"],
                    "window_symplectic_residual": refined["window_symplectic_residual"],
                    "final_symplectic_residual": refined["final_symplectic_residual"]},
        "background_difference_abs": float(bg_error), "delta_difference_abs": float(delta_error)}
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_pilot()
