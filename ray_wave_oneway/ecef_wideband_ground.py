"""Fixed-source, fixed-body and fixed-RX one-way AH wideband response.

Each frequency is an independent O-branch calculation in the accepted
adiabatic/paraxial contract. No frequency-specific source design or receiver
repositioning is performed.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.constants import c

from models.vector_pe_3d import ETA0_OHM
from .ecef_actual_field_integral import propagate_to_section
from .ecef_actual_source import project_sampled_source_spectrum
from .ecef_ground_receiver import _continued_gaussian, ground_response
from .ecef_ground_scatter_screen import _context, _screen
from .ecef_ground_source_design import _o_spectral_polarization
from .ecef_ground_source_link import OUT as REFERENCE_OUT, _state, controlled_model, load_ground_rays
from .ecef_natural_gaussian import sample_natural_gaussian, trace_natural_rays
from .ecef_receiver_integral import grid_integral, receiver_kernel
from .ecef_selected_mode import selected_forward_mode
from .ground_source import VectorVacuumSource, _geometry
from .ground_source_config import GroundSourceCase
from .ground_source_oblique import evaluate_at_ecef
from .local_wave import MediumSnapshot, modal_ports
from .ray_bundle_transport import normal_poynting


OUT = Path(__file__).resolve().parents[1]/"output2/ray_wave_oneway/s4/s4s_wideband"
F0_MHZ = 8.
AH_SOURCE_CACHE_CONTRACT = "s4s-fixed-source-ah-v1"
RX_CARRIER_CONTRACT = "s4s-fixed-rx-tilted-carrier-v2"


def _complex(value):
    return [float(np.real(value)), float(np.imag(value))]


def fixed_contract():
    """Load the accepted 8 MHz physical source, ground RX and ECEF body."""
    arrays, rays = load_ground_rays()
    with np.load(REFERENCE_OUT/"background_fine.npz") as file:
        beam = {name: file[name] for name in file.files}
    rx = ground_response(beam, arrays)
    context = _context(beam, arrays)
    basis = context["basis"]
    body = {"center_ecef_km": context["center"].copy(),
            "longitudinal_ecef": basis[:, 0].copy(),
            "parallel_ecef": basis[:, 1:]@context["parallel"],
            "perpendicular_ecef": basis[:, 1:]@context["perpendicular"]}
    frozen_rx = {"center_ecef_km": rx["ground_ecef_km"].copy(),
                 "basis_ecef": rx["ground_basis"].copy(),
                 "template_ecef": rx["receiver_template_ecef"].copy(),
                 "carrier_tangent_rad_m": rx["ground_basis"][:, 1:].T@beam["samples_relative_m"][0, -1, 3:6],
                 "radius_m": 5000.}
    reference = json.loads((REFERENCE_OUT/"background_summary.json").read_text(encoding="utf-8"))
    return {"arrays": arrays, "rays": rays, "beam": beam, "body": body, "rx": frozen_rx,
            "reference_delay_s": float(reference["group_time_ms"])/1000.}


def save_contract():
    """Persist the common source, physical RX and irregularity before products."""
    reference = fixed_contract()
    a, body, rx = reference["arrays"], reference["body"], reference["rx"]
    case, _ = controlled_model(F0_MHZ)
    source_case = GroundSourceCase(incident=case)
    origin, source_basis = _geometry(source_case)
    k0 = 2.*np.pi*F0_MHZ*1.e6/c
    z, linear = a["source_Z_ground"], a["source_linear"]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT/"physical_contract.npz", frequency_reference_mhz=F0_MHZ,
        source_origin_ecef_km=origin, source_basis_ecef=source_basis,
        source_amplitude_hessian_m2=z.imag, source_amplitude_linear_m=linear.imag,
        source_opl_hessian_m_inverse=z.real/k0, source_opl_linear=linear.real/k0,
        source_carrier_opl_linear=np.array([np.cos(np.deg2rad(case.elevation_deg)), 0.]),
        source_reference_polarization=a["source_spectral_polarization"],
        source_matching_plane_ecef_km=a["start_ecef_km"], source_matching_basis_ecef=a["input_basis"],
        receiver_center_ecef_km=rx["center_ecef_km"], receiver_basis_ecef=rx["basis_ecef"],
        receiver_template_ecef=rx["template_ecef"], receiver_radius_m=rx["radius_m"],
        receiver_carrier_tangent_rad_m=rx["carrier_tangent_rad_m"],
        body_center_ecef_km=body["center_ecef_km"], body_longitudinal_ecef=body["longitudinal_ecef"],
        body_parallel_ecef=body["parallel_ecef"], body_perpendicular_ecef=body["perpendicular_ecef"],
        body_sigma_m=200., body_thickness_m=1200., body_parallel_radius_m=4000.,
        body_perpendicular_radius_m=1200., body_fraction_peak=.05,
        reference_delay_s=reference["reference_delay_s"])
    summary = {"frequency_reference_mhz": F0_MHZ, "source_power_W_each_frequency": 1.,
               "source_contract": "fixed scalar A0 and geometric L0; predetermined O polarization per k/f",
               "receiver_center_ecef_km": rx["center_ecef_km"].tolist(),
               "receiver_carrier_contract": RX_CARRIER_CONTRACT,
               "receiver_carrier_tangent_rad_m": rx["carrier_tangent_rad_m"].tolist(),
               "receiver_radius_m": rx["radius_m"], "body_center_ecef_km": body["center_ecef_km"].tolist(),
               "body_sigma_m": 200., "body_thickness_m": 1200.,
               "body_parallel_radius_m": 4000., "body_perpendicular_radius_m": 1200.,
               "body_fraction_peak": .05, "reference_delay_s": reference["reference_delay_s"],
               "scope": "controlled single O adiabatic source and reflection path; not general O/X conversion"}
    (OUT/"physical_contract.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def _fixed_source(case, model, reference):
    """Fixed A0 and L0; frequency-dependent predetermined O polarization."""
    a = reference["arrays"]
    ratio = case.frequency_mhz/F0_MHZ
    z8 = a["source_Z_ground"]
    l8 = a["source_linear"]
    z = ratio*z8.real+1j*z8.imag
    linear = ratio*l8.real+1j*l8.imag
    source_case = GroundSourceCase(incident=case)
    kwargs = dict(polarization=a["source_polarization"], initial_complex_hessian_rad_m2=z,
                  initial_linear_rad_m=linear)
    prototype = VectorVacuumSource(source_case, **kwargs)
    snapshot = MediumSnapshot.from_ah_model(model, a["start_ecef_km"], case.medium_time_s)
    polarization = _o_spectral_polarization(prototype, snapshot, a["input_basis"],
                                             ratio*a["source_tangent_rad_m"])
    ref_pol = a["source_spectral_polarization"]
    overlap = np.sum(ref_pol.conj()*polarization, axis=-1)
    if np.any(abs(overlap) < 1.e-10):
        raise ValueError("fixed-source O spectral gauge is not continuously defined")
    polarization *= np.exp(-1j*np.angle(overlap))[..., None]
    source = VectorVacuumSource(source_case, spectral_polarization=polarization, **kwargs)
    return source, z, linear


def _source_input(case, model, reference, source, n=21):
    a = reference["arrays"]
    center, basis = a["start_ecef_km"], a["input_basis"]
    center_field = evaluate_at_ecef(source, center[None], basis[:, 1:])
    if not center_field["phase_valid"][0]:
        raise ValueError("fixed source is invalid on the matching plane")
    tangent = center_field["phase_gradient_transverse_rad_m"][0]
    z = (center_field["phase_hessian_transverse_rad_m2"][0]
         -1j*center_field["log_amplitude_hessian_transverse_m2"][0])
    snapshot = MediumSnapshot.from_ah_model(model, center, case.medium_time_s)
    o, _ = selected_forward_mode(snapshot, basis, tangent, "O")
    x, _ = selected_forward_mode(snapshot, basis, tangent, "X")
    ports = modal_ports(snapshot, basis, *tangent)
    matrix = np.column_stack([_state(np.r_[p.electric_ecef, p.magnetic_ecef], basis)
                              for p in (o, x, *ports.backward)])
    physical = np.r_[center_field["electric_ecef_V_m"][0], center_field["magnetic_ecef_A_m"][0]]
    coefficients = np.linalg.solve(matrix, _state(physical, basis))
    power = float(abs(coefficients[0])**2*np.pi/np.sqrt(np.linalg.det(z.imag)))
    arrays = dict(a)
    arrays.update(source_Z=z, source_coefficient_O=coefficients[0], source_O_power_W=power,
                  source_tangent_rad_m=tangent)
    axis = np.linspace(-4000., 4000., n)
    u, v = np.meshgrid(axis, axis, indexing="ij")
    q = np.stack((u, v), axis=-1)
    positions = center+q@basis[:, 1:].T/1000.
    field = evaluate_at_ecef(source, positions.reshape(-1, 3), basis[:, 1:], chunk_size=16)
    electric = field["electric_ecef_V_m"].reshape(n, n, 3)
    magnetic = field["magnetic_ecef_A_m"].reshape(n, n, 3)
    strength = np.linalg.norm(electric, axis=-1)
    insignificant = strength <= strength.max()*1.e-8
    electric[insignificant] = 0.
    magnetic[insignificant] = 0.
    ne = np.array([model.provider.get_Ne_ecef(p, case.earth_radius_km, t=case.medium_time_s)
                   for p in positions.reshape(-1, 3)]).reshape(n, n)
    sampled = {"coordinates_m": q, "electric_ecef": electric, "magnetic_ecef": magnetic,
               "Ne_m3": ne, "O_envelope": np.zeros((n, n), complex)}
    spectral = project_sampled_source_spectrum(sampled, arrays, case, model)
    sampled["O_envelope"] = spectral["O_envelope"]
    return arrays, sampled, spectral


def _fixed_receiver(beam, arrays, case, contract):
    """Continue the ray to the SAME ground plane and project on fixed RX."""
    end = arrays["start_ecef_km"]+beam["samples_relative_m"][0, -1, :3]/1000.
    k = beam["samples_relative_m"][0, -1, 3:6]
    direction = k/np.linalg.norm(k)
    basis = contract["basis_ecef"]
    normal = basis[:, 0]
    denominator = float(np.dot(direction, normal))
    if denominator <= 0.:
        raise ValueError("frequency ray does not enter the fixed receiver plane")
    distance_km = float(np.dot(contract["center_ecef_km"]-end, normal)/denominator)
    if distance_km <= 0.:
        raise ValueError("fixed receiver plane lies behind the outgoing AH ray")
    intersection = end+distance_km*direction
    offset = 1000.*basis[:, 1:].T@(intersection-contract["center_ecef_km"])
    natural = beam["basis_suv_ecef"][-1]
    k0 = 2.*np.pi*case.frequency_mhz*1.e6/c
    _, vacuum_factor, _ = _continued_gaussian(beam["Z_rad_m2"][-1], 1000.*distance_km, k0)
    phase = arrays["source_coefficient_O"]/abs(arrays["source_coefficient_O"])
    amplitude = (beam["amplitude_sqrtW_m"][-1]*phase
                 *np.exp(1j*beam["samples_relative_m"][0, -1, 7])
                 *vacuum_factor*np.exp(1j*k0*1000.*distance_km))
    field = beam["fields_ecef"][0, -1]
    flux = float(normal_poynting(field, normal))
    template = contract["template_ecef"]
    overlap = .25*np.dot(normal, np.cross(template[:3].conj(), field[3:])
                         +np.cross(field[:3], template[3:].conj()))
    return {"center_amplitude": amplitude, "ground_flux": flux, "modal_overlap": overlap,
            "vacuum_distance_m": 1000.*distance_km, "natural_to_ground": natural[:, 1:].T@basis[:, 1:],
            "receiver_offset_ground_m": offset, "intersection_ecef_km": intersection,
            "carrier_current_ground_rad_m": basis[:, 1:].T@k,
            "carrier_reference_ground_rad_m": contract["carrier_tangent_rad_m"]}


def _save_ah_source_cache(path, frequency_mhz, source_grid, arrays, beam, sampled, spectral, z_ground, linear):
    names = ("start_ecef_km", "target_ecef_km", "input_basis", "output_normal", "source_Z",
             "source_coefficient_O", "source_O_power_W", "source_tangent_rad_m")
    data = {"cache_contract": AH_SOURCE_CACHE_CONTRACT, "frequency_mhz": float(frequency_mhz),
            "source_grid": source_grid, "source_Z_ground": z_ground, "source_linear": linear,
            "spectral_non_O_power_W": spectral["non_O_positive_power_W"],
            "spectral_net_power_W": spectral["net_port_power_W"]}
    data.update({"arrays__"+name: arrays[name] for name in names})
    data.update({"beam__"+name: value for name, value in beam.items()})
    data.update({"source__"+name: value for name, value in sampled.items()})
    np.savez_compressed(path, **data)


def _load_ah_source_cache(path, frequency_mhz, source_grid, reference):
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as file:
        if (str(file["cache_contract"]) != AH_SOURCE_CACHE_CONTRACT
                or float(file["frequency_mhz"]) != float(frequency_mhz)
                or int(file["source_grid"]) != source_grid):
            return None
        ratio = float(frequency_mhz)/F0_MHZ
        z8, l8 = reference["arrays"]["source_Z_ground"], reference["arrays"]["source_linear"]
        if (not np.allclose(file["source_Z_ground"], ratio*z8.real+1j*z8.imag, rtol=0., atol=1.e-18)
                or not np.allclose(file["source_linear"], ratio*l8.real+1j*l8.imag, rtol=0., atol=1.e-18)
                or not np.allclose(file["arrays__start_ecef_km"], reference["arrays"]["start_ecef_km"], rtol=0., atol=1.e-10)
                or not np.allclose(file["arrays__target_ecef_km"], reference["arrays"]["target_ecef_km"], rtol=0., atol=1.e-10)):
            return None
        arrays = {key[8:]: file[key] for key in file.files if key.startswith("arrays__")}
        beam = {key[6:]: file[key] for key in file.files if key.startswith("beam__")}
        sampled = {key[8:]: file[key] for key in file.files if key.startswith("source__")}
        spectral = {"non_O_positive_power_W": float(file["spectral_non_O_power_W"]),
                    "net_port_power_W": float(file["spectral_net_power_W"])}
        return arrays, beam, sampled, spectral, file["source_Z_ground"], file["source_linear"]


def run_frequency(frequency_mhz, *, grid=101, slices=9, source_grid=21,
                  strength=.05, source_factor=1., write_result=True, fixed_body=None,
                  extent_factor=4.5, capture_path=None):
    """Compute one actual-frequency Hbg/Htotal/DeltaH for the frozen contract."""
    if fixed_body is not None and write_result:
        raise ValueError("a moving body must use write_result=False to protect S4s assets")
    started = time.perf_counter()
    reference = fixed_contract()
    case, model = controlled_model(frequency_mhz)
    reference_arrays = reference["arrays"]
    OUT.mkdir(parents=True, exist_ok=True)
    cache_path = OUT/f"ah_source_{int(round(frequency_mhz*1.e6))}_g{source_grid}.npz"
    cached = _load_ah_source_cache(cache_path, frequency_mhz, source_grid, reference)
    cache_reused = cached is not None
    if abs(float(frequency_mhz)-F0_MHZ) < 1.e-12:
        arrays, beam = reference_arrays, reference["beam"]
        with np.load(REFERENCE_OUT/f"source_actual_{source_grid}.npz") as file:
            sampled = {name: file[name] for name in file.files}
        spectral = project_sampled_source_spectrum(sampled, arrays, case, model)
        sampled["O_envelope"] = spectral["O_envelope"]
        z_ground, linear = arrays["source_Z_ground"], arrays["source_linear"]
    elif cached is not None:
        arrays, beam, sampled, spectral, z_ground, linear = cached
        print(f"S4s {frequency_mhz:.6f} MHz: reuse fixed-source AH cache", flush=True)
    else:
        source, z_ground, linear = _fixed_source(case, model, reference)
        arrays, sampled, spectral = _source_input(case, model, reference, source, n=source_grid)
        print(f"S4s {frequency_mhz:.6f} MHz: tracing nine AH rays", flush=True)
        rays = trace_natural_rays(model, arrays["start_ecef_km"], arrays["input_basis"],
                                  arrays["source_tangent_rad_m"], arrays["target_ecef_km"],
                                  arrays["output_normal"], "O", neighbor_m=30.,
                                  momentum_step_rad_m=2.e-5, medium_time_s=case.medium_time_s)
        z = arrays["source_Z"]
        beam = sample_natural_gaussian(model, rays, arrays["start_ecef_km"], arrays["input_basis"],
                                       arrays["output_normal"], "O", waist_m=5000.,
                                       power_W=float(arrays["source_O_power_W"]), neighbor_m=30.,
                                       momentum_step_rad_m=2.e-5, initial_hessian_rad_m2=z.real,
                                       initial_imaginary_hessian_rad_m2=z.imag, max_spacing_m=150.,
                                       max_phase_step=.03, medium_time_s=case.medium_time_s)
        _save_ah_source_cache(cache_path, frequency_mhz, source_grid, arrays, beam, sampled,
                              spectral, z_ground, linear)
    source_factor = complex(source_factor)
    if not np.isfinite(source_factor):
        raise ValueError("source_factor must be finite")
    sampled = dict(sampled)
    sampled["O_envelope"] = source_factor * sampled["O_envelope"]
    rx = _fixed_receiver(beam, arrays, case, reference["rx"])
    context = _context(beam, arrays, frequency_mhz=case.frequency_mhz)
    j = context["index"]
    kernel0 = receiver_kernel(beam, arrays, 0, rx=rx, frequency_mhz=case.frequency_mhz)
    q0 = sampled["coordinates_m"]
    dx0 = q0[1, 0, 0]-q0[0, 0, 0]
    hbg = grid_integral(kernel0, sampled["O_envelope"], q0, dx0)
    radius = np.sqrt(2./np.min(np.linalg.eigvalsh(beam["Z_rad_m2"][j].imag)))
    axis = np.linspace(-extent_factor*radius, extent_factor*radius, grid)
    u, v = np.meshgrid(axis, axis, indexing="ij")
    q = np.stack((u, v), axis=-1)
    incident = propagate_to_section(beam, arrays, j, q0, sampled["O_envelope"], q)["field"]
    kernel = receiver_kernel(beam, arrays, j, rx=rx, frequency_mhz=case.frequency_mhz)
    body = reference["body"] if fixed_body is None else fixed_body
    screen = _screen(beam, arrays, context, grid, slices, strength=strength, incident_override=incident,
                     H_bg_override=hbg, fixed_body=body, receiver_kernel_override=kernel,
                     extent_factor=extent_factor)
    hbg_window = grid_integral(kernel, incident, q, screen["grid_spacing_m"])
    delta = screen["delta_H"]
    total = hbg_window+delta
    body_offset = 1000.*(context["center"]-body["center_ecef_km"])
    result = {"frequency_mhz": float(frequency_mhz), "receiver_carrier_contract": RX_CARRIER_CONTRACT,
              "AH_source_cache_reused": cache_reused, "H_bg": _complex(hbg_window),
              "H_total": _complex(total), "DeltaH": _complex(delta),
              "H_bg_direct": _complex(hbg), "receiver_offset_ground_m": rx["receiver_offset_ground_m"].tolist(),
              "receiver_current_carrier_ground_rad_m": rx["carrier_current_ground_rad_m"].tolist(),
              "receiver_reference_carrier_ground_rad_m": rx["carrier_reference_ground_rad_m"].tolist(),
              "body_center_offset_ecef_m": body_offset.tolist(), "window_center_ecef_km": context["center"].tolist(),
              "source_spectral_non_O_power_W": float(abs(source_factor)**2*spectral["non_O_positive_power_W"]),
              "source_net_port_power_W": float(abs(source_factor)**2*spectral["net_port_power_W"]),
              "window_X_scattered_power_W": screen["X_power_W"],
              "window_upgoing_scattered_power_W": screen["up_power_W"],
              "window_background_X_power_W": screen["background_X_power_W"],
              "window_background_upgoing_power_W": screen["background_up_power_W"],
              "window_omitted_rx_amplitude_bound": screen["omitted_rx_amplitude_bound"],
              "window_max_abs_S_minus_S0": float(np.max(abs(screen["S"]-screen["S0"]))),
              "window_delta_operator_norm": float(np.linalg.svd(screen["S"]-screen["S0"],
                                                                   compute_uv=False)[..., 0].max()),
              "window_delta_field_norm": float(np.linalg.norm(screen["delta_field"])*screen["grid_spacing_m"]),
              "window_extent_factor": float(extent_factor),
              "window_edge_body_max": float(max(np.max(screen["body"][[0, -1], :]),
                                                  np.max(screen["body"][:, [0, -1]]))),
              "window_edge_incident_relative_max": float(max(np.max(abs(incident[[0, -1], :])),
                                                               np.max(abs(incident[:, [0, -1]]))) /
                                                         max(np.max(abs(incident)), 1.e-300)),
              "source_ground_Z_real_rad_m2": z_ground.real.tolist(),
              "source_ground_Z_imag_rad_m2": z_ground.imag.tolist(),
              "source_ground_linear_real_rad_m": linear.real.tolist(),
              "source_ground_linear_imag_rad_m": linear.imag.tolist(),
              "window_grid": [grid, slices], "source_grid": source_grid,
              "source_center_coefficient_phase_rad": float(np.angle(arrays["source_coefficient_O"])),
              "ray_center_action_rad": float(beam["samples_relative_m"][0, -1, 7]),
              "ray_connection_phase_rad": float(np.imag(beam["connection_integral"][-1])),
              "receiver_vacuum_action_rad": float(2.*np.pi*case.frequency_mhz*1.e6/c*rx["vacuum_distance_m"]),
              "receiver_modal_overlap_phase_rad": float(np.angle(rx["modal_overlap"])),
              "window_background_reprojection_relative": float(abs(hbg_window-hbg)/max(abs(hbg), 1.e-30)),
              "split_screen_relative": screen["split_relative_error"],
              "feedback_norm": screen["feedback_norm_bound"],
              "reference_delay_s": reference["reference_delay_s"],
              "elapsed_s": time.perf_counter()-started}
    if capture_path is not None:
        capture_path = Path(capture_path)
        capture_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(capture_path, frequency_mhz=float(frequency_mhz),
            strength=float(strength), coordinates_m=screen["coordinates_m"],
            grid_spacing_m=screen["grid_spacing_m"], longitudinal_coordinates_m=screen["longitudinal_coordinates_m"],
            background_ne_mid_m3=screen["mid_ne_m3"], body_mid_fraction=screen["body"],
            S=screen["S"], S0=screen["S0"], incident=incident, delta_field=screen["delta_field"],
            window_center_ecef_km=context["center"], window_basis_ecef=context["basis"],
            body_center_ecef_km=body["center_ecef_km"], body_longitudinal_ecef=body["longitudinal_ecef"],
            body_parallel_ecef=body["parallel_ecef"], body_perpendicular_ecef=body["perpendicular_ecef"],
            sigma_s_m=screen["sigma_s_m"], parallel_radius_m=screen["parallel_radius_m"],
            perpendicular_radius_m=screen["perpendicular_radius_m"], receiver_kernel_factor=kernel["factor"],
            receiver_kernel_matrix=kernel["matrix"], receiver_kernel_linear=kernel["linear"],
            H_bg=hbg_window, DeltaH=delta, H_total=total)
    OUT.mkdir(parents=True, exist_ok=True)
    if write_result:
        path = OUT/f"f_{int(round(frequency_mhz*1.e6))}.json"
        path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(f"S4s {frequency_mhz:.6f} MHz: Hbg={hbg_window}, DeltaH={delta}, "
          f"elapsed={result['elapsed_s']:.1f}s", flush=True)
    return result


def _anchor_records():
    hz = (7_992_000, 8_000_000, 8_008_000)
    records = [json.loads((OUT/f"f_{value}.json").read_text(encoding="utf-8")) for value in hz]
    if any(record.get("receiver_carrier_contract") != RX_CARRIER_CONTRACT for record in records):
        raise ValueError("AH anchor response predates the fixed-RX carrier contract")
    return records


def run_local_maxwell(frequency_mhz, *, grid=101, slices=9, strength=.05,
                      source_factor=1., write_result=True, fixed_body=None):
    """Recompute local S/S0 at f using a smooth three-AH-anchor geometry.

    The accepted 8 MHz complex window illumination and ground functional are
    held as the local carrier reference.  The separately fitted complex AH
    correction restores actual source, ray and fixed-RX changes at the anchors.
    """
    if fixed_body is not None and write_result:
        raise ValueError("a moving body must use write_result=False to protect S4s assets")
    started = time.perf_counter()
    reference = fixed_contract()
    arrays, beam0 = reference["arrays"], reference["beam"]
    records = _anchor_records()
    x = (float(frequency_mhz)-F0_MHZ)/.008
    centers = np.array([r["window_center_ecef_km"] for r in records])
    coefficients = np.polynomial.polynomial.polyfit(np.array([-1., 0., 1.]), centers, 2)
    center = np.polynomial.polynomial.polyval(x, coefficients)
    ratio = float(frequency_mhz)/F0_MHZ
    beam = dict(beam0)
    z = beam0["Z_rad_m2"]
    beam["Z_rad_m2"] = ratio*z.real+1j*z.imag
    base_context = _context(beam0, arrays)
    j = base_context["index"]
    context = _context(beam, arrays, frequency_mhz=float(frequency_mhz), center_ecef_km=center,
                       tangent_rad_m=ratio*beam0["p_rad_m"][0, j])
    case8, _ = controlled_model(F0_MHZ)
    rx = _fixed_receiver(beam0, arrays, case8, reference["rx"])
    kernel = receiver_kernel(beam0, arrays, j, rx=rx, frequency_mhz=F0_MHZ)
    with np.load(REFERENCE_OUT/"scatter_fields.npz") as saved:
        q8 = saved["coordinates_m"]
        incident = complex(source_factor)*saved["incident"]
    if grid < 2 or (q8.shape[0]-1) % (grid-1):
        raise ValueError("local frequency grid must be nested in the accepted 8 MHz window")
    stride = (q8.shape[0]-1)//(grid-1)
    q8, incident = q8[::stride, ::stride], incident[::stride, ::stride]
    dx = float(q8[1, 0, 0]-q8[0, 0, 0])
    hbg = grid_integral(kernel, incident, q8, dx)
    body = reference["body"] if fixed_body is None else fixed_body
    screen = _screen(beam, arrays, context, grid, slices, strength=strength, incident_override=incident,
                     H_bg_override=hbg, fixed_body=body, receiver_kernel_override=kernel)
    if not np.allclose(screen["coordinates_m"], q8, rtol=0., atol=1.e-7):
        raise ValueError("local Maxwell window does not match the frozen carrier grid")
    delta = screen["delta_H"]
    OUT.mkdir(parents=True, exist_ok=True)
    hz = int(round(float(frequency_mhz)*1.e6))
    if write_result:
        np.savez_compressed(OUT/f"local_v2_{hz}.npz", frequency_mhz=float(frequency_mhz),
                            S=screen["S"], S0=screen["S0"], coordinates_m=q8,
                            body=screen["body"], delta_H=delta, center_ecef_km=center)
    result = {"frequency_mhz": float(frequency_mhz), "receiver_carrier_contract": RX_CARRIER_CONTRACT,
              "DeltaH_local": _complex(delta),
              "interpolated_AH_window_center_ecef_km": center.tolist(),
              "window_grid": [grid, slices], "split_screen_relative": screen["split_relative_error"],
              "elapsed_s": time.perf_counter()-started,
              "scope": "actual-frequency local Maxwell S/S0; interpolated 3-AH-anchor center, 8 MHz illumination and receiver carrier"}
    if write_result:
        (OUT/f"local_v2_{hz}.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(f"S4s local Maxwell {frequency_mhz:.6f} MHz: {delta}, {result['elapsed_s']:.1f}s", flush=True)
    return result


def run_local_grid(workers=4):
    """Compute each distinct local Maxwell system on the nested 16/32 grid."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    _anchor_records()  # Do not mix cached pre-carrier-fix AH responses.
    frequencies_hz = 8_000_000+500*np.arange(-16, 16)
    missing = [int(hz) for hz in frequencies_hz if not (OUT/f"local_v2_{int(hz)}.npz").exists()]
    print(f"S4s local Maxwell nested grid: {len(missing)} calculations pending", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(run_local_maxwell, hz/1.e6): hz for hz in missing}
        for future in as_completed(futures):
            future.result()
    return frequencies_hz


def _actual_record(hz, input_dir=OUT):
    result = json.loads((input_dir/f"f_{int(hz)}.json").read_text(encoding="utf-8"))
    if result.get("receiver_carrier_contract") != RX_CARRIER_CONTRACT:
        raise ValueError(f"actual {hz} Hz response predates the fixed-RX carrier contract")
    return result


def _local_record(hz, input_dir=OUT):
    result = json.loads((input_dir/f"local_v2_{int(hz)}.json").read_text(encoding="utf-8"))
    if result.get("receiver_carrier_contract") != RX_CARRIER_CONTRACT:
        raise ValueError(f"local {hz} Hz response predates the fixed-RX carrier contract")
    return result


def _z(record, key):
    return complex(*record[key])


def run_products(*, input_dir=OUT, output_dir=None):
    """Anchor-calibrated actual-frequency S/S0, nested H(f) and delay products."""
    from .wideband import _pulse

    input_dir = Path(input_dir)
    output_dir = input_dir if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    f0 = 8_000_000.
    anchors_hz = np.array([7_992_000., 8_000_000., 8_008_000.])
    check_hz = np.array([7_996_000., 8_004_000.])
    anchors = [_actual_record(hz, input_dir) for hz in anchors_hz]
    checks = [_actual_record(hz, input_dir) for hz in check_hz]
    anchor_local = np.array([_z(_local_record(hz, input_dir), "DeltaH_local") for hz in anchors_hz])
    check_local = np.array([_z(_local_record(hz, input_dir), "DeltaH_local") for hz in check_hz])
    low, high = _actual_record(7_999_900, input_dir), _actual_record(8_000_100, input_dir)
    phi = float(np.angle(_z(high, "H_bg")/_z(low, "H_bg")))
    baseline_tau = float(anchors[1]["reference_delay_s"])
    near_span_hz = 200.
    branch = int(np.rint((2.*np.pi*near_span_hz*baseline_tau-phi)/(2.*np.pi)))
    tau = (phi+2.*np.pi*branch)/(2.*np.pi*near_span_hz)
    if not (0. < tau < .005):
        raise ValueError("near-frequency delay lies outside the controlled 0--5 ms branch")

    ax = (anchors_hz-f0)/8000.
    bx = (check_hz-f0)/8000.
    anchor_bg = np.array([_z(r, "H_bg") for r in anchors])
    anchor_delta = np.array([_z(r, "DeltaH") for r in anchors])
    source_power = float(anchors[1]["source_net_port_power_W"])
    if not np.isfinite(source_power) or source_power <= 0.:
        raise ValueError("source-normalized checks require positive source power")
    source_amp = np.sqrt(source_power)  # one-watt reference amplitude
    phase = np.exp(-2j*np.pi*(anchors_hz-f0)*tau)
    bg_coeff = np.polynomial.polynomial.polyfit(ax, anchor_bg*phase, 2)
    if np.all(anchor_local == 0.) and np.all(anchor_delta == 0.):
        delta_method = "zero"
        delta_coeff = np.zeros(3, dtype=complex)
    elif (np.min(abs(anchor_local)/source_amp) < 1.e-4 or
          np.min(abs(anchor_delta)/source_amp) < 1.e-4):
        # Near zero, a ratio to the local scatter can be ill-conditioned.
        # Interpolate actual demodulated amplitudes, retaining the holdouts.
        delta_method = "direct_low_power"
        delta_coeff = np.polynomial.polynomial.polyfit(ax, anchor_delta*phase, 2)
    else:
        delta_method = "local_ratio"
        delta_coeff = np.polynomial.polynomial.polyfit(ax, anchor_delta*phase/anchor_local, 2)

    def predict(frequency_hz, local_delta):
        frequency_hz = np.asarray(frequency_hz, float)
        x = (frequency_hz-f0)/8000.
        carrier = np.exp(2j*np.pi*(frequency_hz-f0)*tau)
        bg = np.polynomial.polynomial.polyval(x, bg_coeff)*carrier
        delta = np.polynomial.polynomial.polyval(x, delta_coeff)*carrier
        if delta_method == "local_ratio":
            delta = delta*local_delta
        return bg, delta

    check_bg, check_delta = predict(check_hz, check_local)
    truth_bg = np.array([_z(r, "H_bg") for r in checks])
    truth_delta = np.array([_z(r, "DeltaH") for r in checks])
    def check_errors(predicted, truth):
        normalized_abs = abs(predicted-truth)/source_amp
        low_power = abs(truth/source_amp)**2 < 1.e-8
        relative = [float(error/abs(value)) if abs(value) else None
                    for error, value in zip(abs(predicted-truth), truth)]
        phase_error = [float(np.angle(p/t)) if abs(t) else None
                       for p, t in zip(predicted, truth)]
        passed = [bool(error <= 5.e-6) if low else bool(rel <= .05)
                  for error, low, rel in zip(normalized_abs, low_power, relative)]
        return relative, normalized_abs.tolist(), low_power.tolist(), phase_error, passed

    bg_errors, bg_abs_errors, bg_low, bg_phase, bg_pass = check_errors(check_bg, truth_bg)
    delta_errors, delta_abs_errors, delta_low, delta_phase, delta_pass = check_errors(check_delta, truth_delta)
    validation = {"anchor_hz": anchors_hz.tolist(), "independent_check_hz": check_hz.tolist(),
                  "near_delay_pair_hz": [7_999_900., 8_000_100.],
                  "near_phase_difference_rad": phi, "near_delay_branch": branch,
                  "reference_delay_s": tau, "ray_group_time_s": baseline_tau,
                  "bg_complex_relative_error": bg_errors,
                  "delta_complex_relative_error": delta_errors,
                  "bg_source_normalized_absolute_error": bg_abs_errors,
                  "delta_source_normalized_absolute_error": delta_abs_errors,
                  "bg_low_power_absolute_check": bg_low,
                  "delta_low_power_absolute_check": delta_low,
                  "bg_phase_error_rad": bg_phase, "delta_phase_error_rad": delta_phase,
                  "source_reference_power_W": source_power,
                  "delta_interpolation_method": delta_method,
                  "low_power_absolute_threshold": 5.e-6,
                  "interpolation": "quadratic in de-rotated Hbg; DeltaH method: "+delta_method,
                  "local_scope": "nominal grid frequencies recompute S/S0; three AH anchor centers; 8 MHz local carrier reference"}
    (output_dir/"anchor_validation.json").write_text(json.dumps(validation, indent=2, allow_nan=False), encoding="utf-8")
    if not all(bg_pass + delta_pass):
        raise ValueError("independent AH frequency check exceeds relative or low-power absolute criterion")

    products = {}
    for n in (16, 32):
        frequency = f0+(16_000./n)*np.arange(-n//2, n//2)
        local = np.array([_z(_local_record(hz, input_dir), "DeltaH_local") for hz in frequency])
        bg, delta = predict(frequency, local)
        total = bg+delta
        np.savez_compressed(output_dir/f"response_{n}.npz", frequency_hz=frequency,
                            H_bg=bg, H_total=total, DeltaH=delta, DeltaH_local=local,
                            reference_delay_s=tau)
        result = {}
        for name, window in (("rectangular", np.ones(n)),
                             ("hann", .5-.5*np.cos(2.*np.pi*np.arange(n)/n))):
            delay, hbg = _pulse(bg, frequency, window, tau, carrier_frequency_hz=f0)
            _, hdelta = _pulse(delta, frequency, window, tau, carrier_frequency_hz=f0)
            _, htotal = _pulse(total, frequency, window, tau, carrier_frequency_hz=f0)
            pbg, pdelta, ptotal = abs(hbg)**2, abs(hdelta)**2, abs(htotal)**2
            cross = 2.*np.real(hbg*hdelta.conj())
            parseval = float(abs(np.sum(ptotal)-np.mean(abs(window*total)**2))
                             /max(np.mean(abs(window*total)**2), 1.e-300))
            identity = float(np.max(abs(ptotal-pbg-pdelta-cross))/max(np.max(ptotal), 1.e-300))
            np.savez_compressed(output_dir/f"pdp_{n}_{name}.npz", delay_s=delay, h_bg=hbg,
                                h_total=htotal, h_delta=hdelta, P_bg=pbg, P_total=ptotal,
                                P_delta=pdelta, P_cross=cross, window=window)
            result[name] = {"delay_s": delay, "h_bg": hbg, "h_delta": hdelta,
                            "h_total": htotal, "parseval_error": parseval,
                            "power_identity_error": identity}
        products[n] = result

    comparisons, normalized_comparisons, nested_pass = {}, {}, []
    for name in ("rectangular", "hann"):
        coarse, fine = products[16][name], products[32][name]
        common = np.array([np.argmin(abs(fine["delay_s"]-d)) for d in coarse["delay_s"]])
        if np.max(abs(fine["delay_s"][common]-coarse["delay_s"])) > 1.e-12:
            raise ValueError("16/32 delay grids do not align")
        comparisons[name], normalized_comparisons[name] = {}, {}
        for key in ("h_bg", "h_delta", "h_total"):
            ref = fine[key][common]
            error_norm, ref_norm = np.linalg.norm(coarse[key]-ref), np.linalg.norm(ref)
            relative = float(error_norm/ref_norm) if ref_norm else (0. if error_norm == 0 else None)
            normalized = float(error_norm/source_amp)
            low_power = bool((ref_norm/source_amp)**2 < 1.e-8)
            comparisons[name][key] = relative
            normalized_comparisons[name][key] = {"absolute": normalized, "low_power": low_power}
            nested_pass.append(normalized <= 5.e-6 if low_power else relative <= .05)
    validation["nested_16_32_complex_relative"] = comparisons
    validation["nested_16_32_source_normalized_absolute"] = normalized_comparisons
    validation["parseval_max_relative"] = max(products[n][name]["parseval_error"]
                                                for n in (16, 32) for name in ("rectangular", "hann"))
    validation["power_identity_max_relative"] = max(products[n][name]["power_identity_error"]
                                                      for n in (16, 32) for name in ("rectangular", "hann"))
    validation["delay_resolution_s"] = 1./16_000.
    test_frequency = f0+500.*np.arange(-16, 16)
    test_delay = tau+3./16_000.
    test_signal = np.exp(2j*np.pi*(test_frequency-f0)*test_delay)
    test_axis, test_pulse = _pulse(test_signal, test_frequency, np.ones(32), tau,
                                   carrier_frequency_hz=f0)
    validation["known_positive_delay_peak_error_s"] = float(
        abs(test_axis[int(np.argmax(abs(test_pulse)))]-test_delay))
    validation["nested_16_32_pass_5pct"] = bool(all(nested_pass))
    validation["scope"] = "controlled O adiabatic path; intermediate AH/source/RX corrections use three true anchors, not full per-frequency ray tracing"
    (output_dir/"products_summary.json").write_text(json.dumps(validation, indent=2, allow_nan=False), encoding="utf-8")
    if (not validation["nested_16_32_pass_5pct"] or validation["parseval_max_relative"] > 1.e-10
            or validation["power_identity_max_relative"] > 1.e-10
            or validation["known_positive_delay_peak_error_s"] > 1.e-12):
        raise ValueError("wideband transform or nested-grid acceptance did not pass")
    print(f"S4s PDP: reference delay={tau*1000.:.6f} ms; independent DeltaH errors={delta_errors}; "
          f"16/32 rectangular={comparisons['rectangular']}", flush=True)
    return validation


def run_wideband():
    """Normal case entry; reuse physically compatible AH and local caches."""
    save_contract()
    for frequency in (7.992, 7.996, 7.9999, 8., 8.0001, 8.004, 8.008):
        run_frequency(frequency)
    # The +8 kHz anchor and the two held-out points are required by the
    # independent validation but +8 kHz is outside the 32-bin FFT grid.
    for frequency in (7.992, 7.996, 8., 8.004, 8.008):
        hz = int(round(frequency*1.e6))
        if not (OUT/f"local_v2_{hz}.npz").exists():
            run_local_maxwell(frequency)
    run_local_grid()
    return run_products()
