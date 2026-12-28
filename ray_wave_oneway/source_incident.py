"""Finite Gaussian source, curved AH incidence and common window coupling."""

from __future__ import annotations

from dataclasses import asdict, replace
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np

from models.vector_pe_3d import ETA0_OHM
from .galerkin import midpoint_grid
from .ground_source import GroundSourceCase, VectorVacuumSource
from .ground_source_oblique import evaluate_at_ecef
from .local_wave import MediumSnapshot, modal_ports
from .parameterized_incident import _model, _model_for_branch, _providers
from .parameterized_receiver import OUT as S4L_OUT, _field, _incident
from .parameterized_transport import (OUT as S4M_OUT, _comparison, _face_windows,
                                      _features, _fit, _project, numerical_settings,
                                      reconstruct_receiver_fields)
from .parameterized_transport_config import ParameterizedTransportCase
from .propagation import prepare_windows
from .ray_bundle_refine import refine_polarization
from .ray_bundle_transport import (align_phase, field_vector, select_mode,
                                   state_matrix, trace_bundle)
from .source_incident_config import SourceIncidentCase

OUT = Path(__file__).resolve().parents[1] / "output2/ray_wave_oneway/s4/s4o"


def _poynting(electric, magnetic):
    return .5*np.real(electric[..., 1]*np.conj(magnetic[..., 2]) -
                      electric[..., 2]*np.conj(magnetic[..., 1]))


def _ports_matrix(ports):
    return np.column_stack((state_matrix(ports, "forward"), state_matrix(ports, "backward")))


def _snapshot_match(snapshot, basis, tangent, electric_ecef, magnetic_ecef):
    """Local EH decomposition and forward-vacuum to forward-AH boundary."""
    ah = modal_ports(snapshot, basis, *tangent)
    vacuum = modal_ports(replace(snapshot, Ne_m3=0.), basis, *tangent)
    a, v = _ports_matrix(ah), _ports_matrix(vacuum)
    electric, magnetic = basis.T @ electric_ecef, basis.T @ magnetic_ecef
    y = np.r_[electric[1:], ETA0_OHM*magnetic[1:]]
    physical_ah = np.linalg.solve(a, y)
    ah_forward = a[:, :2] @ physical_ah[:2]
    vac_coeff = np.linalg.solve(v, y)
    forward = v[:, :2] @ vac_coeff[:2]
    boundary = np.column_stack((a[:, :2], -v[:, 2:]))
    result = np.linalg.solve(boundary, forward)
    scale = max(np.linalg.norm(y), 1e-30)
    return {"ah": ah, "physical_ah_coefficients": physical_ah,
            "transmitted": result[:2], "reflected": result[2:],
            "vacuum_coefficients": vac_coeff,
            "ah_four_state_residual_relative": float(np.linalg.norm(a @ physical_ah-y)/scale),
            "ah_forward_projection_relative": float(np.linalg.norm(ah_forward-y)/scale),
            "forward_projection_relative": float(np.linalg.norm(forward-y)/scale),
            "boundary_residual_relative": float(np.linalg.norm(boundary @ result-forward)/scale),
            "boundary_condition": float(np.linalg.cond(boundary))}


def source_geometry(case):
    """Use the frozen O-window plane and a parallel plane at central up=200 km."""
    background, *_ = _providers(case)
    model = _model(case, background, "O")
    ray, basis, _, carrier, _ = _incident(case, model, "O")
    target = ray["endpoint_ecef_km"]
    if basis[0, 0] <= 0.:
        raise ValueError("O-window normal does not point up")
    distance_km = (target[0]-(case.earth_radius_km+case.matching_up_height_km))/basis[0, 0]
    if distance_km <= 0.:
        raise ValueError("matching plane must precede the O window")
    start = target-basis[:, 0]*distance_km
    return background, model, basis, carrier, start, target, distance_km*1000.


def sample_source(case, source, model, start, basis):
    """Match nine actual tilted-plane samples and fit modal slow envelopes."""
    scale = np.asarray(case.source_fit_halfwidth_m)
    uv = np.array([(u*scale[0], v*scale[1])
                   for u in (-1., 0., 1.) for v in (-1., 0., 1.)])
    points = start + uv @ basis[:, 1:].T/1000.
    physical = evaluate_at_ecef(source, points, basis[:, 1:])
    if not np.all(physical["phase_valid"]):
        raise ValueError("source Ev phase invalid on fitted aperture")
    center = 4
    phase0 = float(physical["ev_phase_rad"][center])
    tangent = physical["phase_gradient_transverse_rad_m"][center]
    hessian = physical["phase_hessian_transverse_rad_m2"][center]
    predicted_phase = phase0 + uv @ tangent + .5*np.einsum("ni,ij,nj->n", uv, hessian, uv)
    matches = []
    for q, point, e, h in zip(uv, points, physical["electric_ecef_V_m"], physical["magnetic_ecef_A_m"]):
        snap = MediumSnapshot.from_ah_model(model, point, case.medium_time_s)
        matches.append(_snapshot_match(snap, basis, tangent+hessian @ q, e, h))
    labels = [p.label for p in matches[center]["ah"].forward]
    if labels != ["O", "X"]:
        raise ValueError("unexpected AH forward mode ordering")
    center_vectors = [field_vector(port) for port in matches[center]["ah"].forward]
    slow = np.empty((len(uv), 2), complex)
    physical_ah = np.empty((len(uv), 4), complex)
    transmitted = np.empty_like(slow)
    reflected = np.empty_like(slow)
    port_e = np.empty((len(uv), 4, 3), complex)
    port_h = np.empty((len(uv), 4, 3), complex)
    port_k = np.empty((len(uv), 4, 3))
    gauges = np.empty_like(slow)
    for j, match in enumerate(matches):
        physical_ah[j] = match["physical_ah_coefficients"]
        transmitted[j], reflected[j] = match["transmitted"], match["reflected"]
        for k, port in enumerate(match["ah"].forward + match["ah"].backward):
            port_e[j, k], port_h[j, k], port_k[j, k] = (
                port.electric_ecef, port.magnetic_ecef, port.k_ecef_rad_km/1000.)
        for k, port in enumerate(match["ah"].forward):
            gauges[j, k] = align_phase(center_vectors[k], field_vector(port))
            slow[j, k] = physical_ah[j, k]/gauges[j, k]*np.exp(-1j*predicted_phase[j])
    coefficients, fit_error = _fit(slow, uv, scale)
    return {"uv_m": uv, "position_ecef_km": points,
            "electric_ecef_V_m": physical["electric_ecef_V_m"],
            "magnetic_ecef_A_m": physical["magnetic_ecef_A_m"],
            "source_ev_V_m": physical["ev_V_m"],
            "source_reference_phase_rad": physical["reference_phase_rad"],
            "source_ev_envelope_phase_rad": physical["ev_envelope_phase_rad"],
            "initial_phase_rad": np.array(phase0), "tangent_rad_m": tangent,
            "hessian_rad_m2": hessian, "source_slow_samples": slow,
            "source_slow_fit": coefficients, "fit_scale_m": scale,
            "source_fit_relative": np.array(fit_error),
            "physical_ah_coefficients": physical_ah,
            "transmitted_coefficients": transmitted, "reflected_coefficients": reflected,
            "port_electric_ecef": port_e, "port_magnetic_ecef": port_h, "port_k_ecef_rad_m": port_k,
            "port_gauge": gauges, "port_labels": np.array(labels),
            "max_ah_four_state_residual_relative": np.array(max(x["ah_four_state_residual_relative"] for x in matches)),
            "max_ah_forward_projection_relative": np.array(max(x["ah_forward_projection_relative"] for x in matches)),
            "max_ah_backward_coefficient_ratio": np.array(np.max(
                np.linalg.norm(physical_ah[:, 2:], axis=1)/np.maximum(np.linalg.norm(physical_ah[:, :2], axis=1), 1e-30))),
            "max_forward_projection_relative": np.array(max(x["forward_projection_relative"] for x in matches)),
            "max_boundary_residual_relative": np.array(max(x["boundary_residual_relative"] for x in matches)),
            "max_boundary_condition": np.array(max(x["boundary_condition"] for x in matches)),
            "max_phase_taylor_error_rad": np.array(np.max(np.abs(np.angle(
                physical["ev_V_m"]*np.exp(-1j*predicted_phase))))),
            "max_tangent_taylor_error_rad_m": np.array(np.max(np.linalg.norm(
                physical["phase_gradient_transverse_rad_m"]-
                (tangent+uv @ hessian.T), axis=1)))}


def run_incident_bundle(case, model, start, basis, distance_m, label, initial,
                        *, neighbor_m=None, plane_samples=None, max_step_km=None):
    neighbor = case.incident_neighbor_m if neighbor_m is None else neighbor_m
    planes = case.incident_planes if plane_samples is None else plane_samples
    step = case.incident_max_step_km if max_step_km is None else max_step_km
    kwargs = {"medium_time_s": case.medium_time_s, "neighbor_m": neighbor,
              "max_step_km": step, "initial_hessian_rad_m2": initial["hessian_rad_m2"]}
    bundle = trace_bundle(model, start, basis, initial["tangent_rad_m"], label,
                          distance_m, plane_samples=planes, **kwargs)
    refinement = refine_polarization(model, start, basis, initial["tangent_rad_m"],
                                     label, bundle, **kwargs)
    bundle["incident_neighbor_m"] = np.array(neighbor)
    bundle["incident_max_step_km"] = np.array(step)
    bundle["incident_plane_samples"] = np.array(planes)
    return bundle, refinement


def reconstruct_incident(case, model, basis, target, bundle, refinement,
                         initial, label, query_uv, *, envelope=None):
    """Reconstruct a curved AH beam on the common physical window plane."""
    query = np.asarray(query_uv, dtype=float).reshape(-1, 2)
    qc = bundle["uv_m"][0, -1]
    delta = query-qc
    jacobian = bundle["jacobian"][-1]
    q0 = delta @ np.linalg.inv(jacobian).T
    kt = basis[:, 1:].T @ bundle["samples"][0, -1, 3:6]
    hessian = bundle["hessian_rad_m2"][-1]
    pol = refinement["neighbor_polarization_phase_rad"][:, -1]
    if "incident_neighbor_m" in bundle:
        neighbor = float(bundle["incident_neighbor_m"])
        offsets = np.array([neighbor, neighbor])
    else:
        # Older saved S4o bundles expose the actual launch coordinates.
        uv_start = bundle["uv_m"][:, 0]
        offsets = np.array([(uv_start[1, 0]-uv_start[2, 0])/2.,
                            (uv_start[3, 1]-uv_start[4, 1])/2.])
    if np.any(offsets <= 0.) or not np.all(np.isfinite(offsets)):
        raise ValueError("invalid incident bundle launch spacing")
    gradient = np.array([pol[1]-pol[2], pol[3]-pol[4]])/(2.*offsets)
    phase = (float(initial["initial_phase_rad"]) + bundle["samples"][0, -1, 7] +
             delta @ kt + .5*np.einsum("ni,ij,nj->n", delta, hessian, delta) +
             pol[0] + q0 @ gradient)
    if envelope is None:
        if np.any(np.abs(q0) > initial["fit_scale_m"]*1.05):
            raise ValueError("window back-projection exceeds fitted source region")
        coefficients = initial["source_slow_fit"][:, 0 if label == "O" else 1]
        amplitude = _features(q0, initial["fit_scale_m"]) @ coefficients
    else:
        amplitude = envelope(q0)
    # Fit local power-normalized eigenvectors on the target plane, retaining
    # the continuous gauge of the central ray.
    half = np.asarray(case.aperture_halfwidth_m)
    sample = np.array([(u*half[0], v*half[1]) for u in (-1., 0., 1.) for v in (-1., 0., 1.)])
    modes = np.empty((len(sample), 6), complex)
    for i, q in enumerate(sample):
        position = target + basis[:, 1:] @ (qc+q)/1000.
        snap = MediumSnapshot.from_ah_model(model, position, case.medium_time_s)
        port = select_mode(modal_ports(snap, basis, *(kt+hessian @ q)), label)
        vector = field_vector(port)
        modes[i] = vector*align_phase(bundle["fields_ecef"][0, -1], vector)
    fit, residual = _fit(modes, sample, half)
    local_mode = _features(delta, half) @ fit
    result = (np.exp(1j*phase)*amplitude/np.sqrt(bundle["determinant"][-1]))[:, None]*local_mode
    return result, {"mode_fit_relative": residual,
                    "max_source_coordinate_m": float(np.max(np.abs(q0))),
                    "target_center_uv_m": qc.tolist(),
                    "target_tangent_rad_m": kt.tolist(),
                    "determinant": float(bundle["determinant"][-1])}


def window_input(case, model, origin, basis, carrier, field_ecef):
    """Project the same physical E/H onto both O/X window power ports."""
    _, periods, n, samples, layers, _ = case.transport_level
    order = np.arange(-(n//2), n//2+1)
    indices = np.array([(i, j) for i in order for j in order])
    thickness = case.thickness_m/layers
    midpoint = origin + basis[:, 0]*thickness/2000.
    layer = MediumSnapshot.from_ah_model(model, midpoint, case.medium_time_s)
    first = prepare_windows(model, layer, origin, basis, thickness, periods, indices,
                            case.medium_time_s, carrier_kuv_rad_m=carrier, allow_ne_gradient=True)
    u, v = midpoint_grid(periods, samples)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    q = np.column_stack((uu.ravel(), vv.ravel()))
    field = np.asarray(field_ecef).reshape(len(q), 6)
    e, h = field[:, :3] @ basis, field[:, 3:] @ basis
    state = np.column_stack((e[:, 1:], ETA0_OHM*h[:, 1:]))
    spectra = np.exp(-1j*(q @ first["tangent_k_rad_m"].T)).T @ state/len(q)
    coeff = np.empty((len(indices), 4), complex)
    for i, slab in enumerate(first["slabs"]):
        coeff[i] = np.linalg.solve(_ports_matrix(slab.left_ports), spectra[i])
    area = float(np.prod(periods))
    forward = coeff[:, :2].reshape(-1)*np.sqrt(area)
    backward = coeff[:, 2:].reshape(-1)*np.sqrt(area)
    reconstructed = np.zeros_like(state)
    forward_reconstructed = np.zeros_like(state)
    for i, slab in enumerate(first["slabs"]):
        modes = _ports_matrix(slab.left_ports)
        oscillation = np.exp(1j*(q @ first["tangent_k_rad_m"][i]))[:, None]
        reconstructed += oscillation*(modes @ coeff[i])[None, :]
        forward_reconstructed += oscillation*(modes[:, :2] @ coeff[i, :2])[None, :]
    denom = max(np.linalg.norm(state), 1e-30)
    return {"source": np.r_[forward, np.zeros_like(forward)],
            "backward": backward, "forward": forward, "indices": indices,
            "coordinates_uv_m": q, "source_field_ecef": field,
            "direct_window_power_W": np.array(float(np.mean(_poynting(e, h))*area)),
            "forward_power_W": np.array(float(np.vdot(forward, forward).real)),
            "backward_power_W": np.array(float(np.vdot(backward, backward).real)),
            "full_projection_relative": np.array(np.linalg.norm(reconstructed-state)/denom),
            "forward_projection_relative": np.array(np.linalg.norm(forward_reconstructed-state)/denom)}


def recompute_blocks(source, frozen):
    """Re-evaluate physical window/extension feedback for a new incident vector."""
    size = len(source)//2
    a = source[:size]
    b = frozen["B"]
    result = {key: frozen[key] for key in ("A_bg", "A_total", "B", "port_error")}
    result["source"] = source
    for kind in ("bg", "total"):
        A = frozen[f"A_{kind}"]
        x0 = A[size:, :size] @ a
        operator = np.eye(size)-A[size:, size:] @ b[:size, :size]
        x = np.linalg.solve(operator, x0)
        result[f"x0_{kind}"] = x0
        result[f"x_{kind}"] = x
        result[f"y_{kind}"] = b[:size, :size] @ x
        result[f"rx_{kind}"] = b[size:, :size] @ x
        result[f"feedback_residual_{kind}"] = np.array(
            np.linalg.norm(operator @ x-x0)/max(np.linalg.norm(x0), 1e-30))
    return result


def _load(path):
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in saved.files}


def _worker_inbound(case, start, basis, distance_m, label, initial):
    background, *_ = _providers(case)
    model = _model(case, background, label)
    print(f"S4o {label}: tracing incident five plus four rays", flush=True)
    bundle, refinement = run_incident_bundle(case, model, start, basis, distance_m, label, initial)
    return label, bundle, refinement


def _verify_frozen_contract(case, basis, carrier):
    """Check physical/numerical compatibility, without modifying S4l/S4m."""
    old_case = ParameterizedTransportCase(**{
        name: getattr(case, name) for name in ParameterizedTransportCase.__dataclass_fields__})
    expected = json.loads(json.dumps(asdict(old_case)))
    meta = json.loads((S4M_OUT/"o_blocks.meta.json").read_text(encoding="utf-8"))
    beams = json.loads((S4M_OUT/"o_full_beams/case.json").read_text(encoding="utf-8"))
    if (meta["case"] != expected or meta["incident_branch"] != "O" or
            meta["numerics"] != numerical_settings() or beams["case"] != expected or
            beams["numerics"] != numerical_settings() or beams["incident_branch"] != "O" or
            not np.allclose(beams["basis_suv_ecef"], basis, atol=1e-12, rtol=0.)):
        raise ValueError("S4o physical case does not match frozen O-window assets")
    ref = _load(S4L_OUT / f"o_{case.transport_level[0]}.npz")
    if (not np.allclose(ref["basis_suv_ecef"], basis, atol=1e-12, rtol=0.) or
            not np.allclose(ref["carrier_kuv_rad_m"], carrier, atol=1e-12, rtol=0.)):
        raise ValueError("S4l window and S4o physical frame do not match")
    return ref


def _load_exit_bundles(indices):
    beam_dir = S4M_OUT/"o_full_beams"
    refine_dir = S4M_OUT/"o_full_beams_9r"
    result = []
    for index in range(len(indices)):
        for label in ("O", "X"):
            name = f"{index:03d}_{label}.npz"
            result.append((index, label, _load(beam_dir/name), _load(refine_dir/name)))
    return result


def _complex_value(value):
    return [float(value.real), float(value.imag)]


def run_source_incident(case=None):
    """Run the isolated S4o 1 W source through the common O-window/RX case."""
    case = SourceIncidentCase() if case is None else case
    started = time.perf_counter()
    background, model, basis, carrier, start, target, distance_m = source_geometry(case)
    models = {label: _model_for_branch(model, label) for label in ("O", "X")}
    saved_reference = _verify_frozen_contract(case, basis, carrier)
    source = VectorVacuumSource(GroundSourceCase(
        incident=case,
        source_power_W=case.source_power_W, gaussian_radius_m=case.source_radius_m,
        grid_width_m=case.source_grid_width_m, grid_size=case.source_grid_size))
    initial = sample_source(case, source, model, start, basis)
    OUT.mkdir(parents=True, exist_ok=True)
    inbound = OUT/"inbound"
    inbound.mkdir(parents=True, exist_ok=True)
    identity = json.loads(json.dumps({"case": asdict(case), "start_ecef_km": start.tolist(),
                    "target_ecef_km": target.tolist(), "basis_suv_ecef": basis.tolist(),
                    "tangent_rad_m": initial["tangent_rad_m"].tolist(),
                    "hessian_rad_m2": initial["hessian_rad_m2"].tolist(),
                    "numerics": numerical_settings(),
                    "format": "s4o_curved_inbound_v1"}))
    identity_path = inbound/"case.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text(encoding="utf-8")) != identity:
            raise ValueError("existing S4o inbound records have different physical inputs")
    elif any(inbound.glob("*.npz")):
        raise ValueError("S4o inbound cache missing physical-input identity")
    else:
        identity_path.write_text(json.dumps(identity, indent=2), encoding="utf-8")
    np.savez_compressed(OUT/"source_projection.npz", **initial)
    pending = [label for label in ("O", "X")
               if not ((inbound/f"{label}_bundle.npz").exists() and
                       (inbound/f"{label}_refined.npz").exists())]
    if pending:
        with ProcessPoolExecutor(max_workers=min(case.workers, len(pending))) as executor:
            futures = [executor.submit(_worker_inbound, case, start, basis, distance_m, label, initial)
                       for label in pending]
            for future in as_completed(futures):
                label, bundle, refinement = future.result()
                np.savez_compressed(inbound/f"{label}_bundle.npz", **bundle)
                np.savez_compressed(inbound/f"{label}_refined.npz", **refinement)
                print(f"S4o {label}: completed incident bundle", flush=True)
    u, v = midpoint_grid(case.transport_level[1], case.transport_level[3])
    uu, vv = np.meshgrid(u, v, indexing="ij")
    query = np.column_stack((uu.ravel(), vv.ravel()))
    mode_fields = {}
    inbound_diagnostics = {}
    for label in ("O", "X"):
        bundle = _load(inbound/f"{label}_bundle.npz")
        refinement = _load(inbound/f"{label}_refined.npz")
        mode_fields[label], info = reconstruct_incident(case, models[label], basis, target,
            bundle, refinement, initial, label, query)
        info.update({"max_eikonal_neighbor_error_rad": float(np.max(np.abs(bundle["eikonal_neighbor_error_rad"]))),
                     "max_mode_indicator": float(np.max(bundle["adiabatic_indicator"])),
                     "min_mode_gap_rad_m": float(np.min(bundle["mode_gap_rad_m"])),
                     "max_shell_residual": float(bundle["max_ray_shell_residual"]),
                     "nine_ray_fit_relative": float(refinement["gradient_fit_max_relative_residual"])})
        inbound_diagnostics[label] = info
    incident = window_input(case, model, target, basis, carrier, mode_fields["O"]+mode_fields["X"])
    area = float(np.prod(case.transport_level[1]))
    for label in ("O", "X"):
        e = mode_fields[label][:, :3] @ basis
        h = mode_fields[label][:, 3:] @ basis
        incident[f"incident_{label}_power_W"] = np.array(float(np.mean(_poynting(e, h))*area))
    incident["incident_cross_power_W"] = np.array(float(incident["direct_window_power_W"] -
        incident["incident_O_power_W"] - incident["incident_X_power_W"]))
    np.savez_compressed(OUT/"window_input.npz", **incident,
                        incident_O_ecef=mode_fields["O"], incident_X_ecef=mode_fields["X"],
                        basis_suv_ecef=basis, target_ecef_km=target)
    frozen = _load(S4M_OUT/"o_blocks.npz")
    blocks = recompute_blocks(incident["source"], frozen)
    np.savez_compressed(OUT/"new_feedback.npz", **{k: v for k, v in blocks.items()
                                                  if k not in ("A_bg", "A_total", "B")})
    size = len(incident["source"])//2
    feedback_error = {}
    for kind in ("bg", "total"):
        direct = saved_reference[f"S_{kind}"] @ incident["source"]
        feedback_error[kind] = float(np.linalg.norm(blocks[f"rx_{kind}"]-direct[size:]) /
                                      max(np.linalg.norm(direct[size:]), 1e-30))
    win_exit, last = _face_windows(case, model, target, basis, carrier)
    reference = {k: v for k, v in saved_reference.items() if k.startswith("template_")}
    tu, tv = reference["template_u_m"], reference["template_v_m"]
    for kind in ("bg", "total"):
        e, h = _field(last, blocks[f"rx_{kind}"], tu, tv)
        reference[f"field_{kind}"] = np.concatenate((e, h), axis=-1)
    reference["field_delta"] = reference["field_total"]-reference["field_bg"]
    exit_bundles = _load_exit_bundles(win_exit["indices"])
    print(f"S4o: reconstructing receiver from {len(exit_bundles)} frozen exit bundles", flush=True)
    fields, response, diagnostics = reconstruct_receiver_fields(
        case, model, models, target+basis[:, 0]*case.thickness_m/1000.,
        target+basis[:, 0]*(case.thickness_m+case.extension_m)/1000., basis,
        win_exit, last, blocks, reference, exit_bundles)
    baseline = {k: _project(reference[f"field_{k}"], reference) for k in ("bg", "total", "delta")}
    comparisons = {f"{name}_{kind}": _comparison(response[f"exact_{kind}"][name], baseline[kind][name], kind)
                   for name in ("central", "side") for kind in ("total", "delta")}
    np.savez_compressed(OUT/"receiver_fields.npz", **fields,
                        **{f"reference_{k}": v for k, v in reference.items()},
                        basis_suv_ecef=basis)
    summary = {"format": "s4o_source_window_receiver_v1", "case": asdict(case),
               "status": "COMPUTED_PENDING_REVIEW", "distance_m": distance_m,
               "source_surface": {"start_ecef_km": start.tolist(), "basis_suv_ecef": basis.tolist(),
                   "initial_amplitude_definition": "forward components of the complete local AH decomposition of physical source E/H; backward residual retained",
                   "phase_reference_rad": float(initial["source_reference_phase_rad"][4]),
                   "ev_envelope_phase_rad": float(initial["source_ev_envelope_phase_rad"][4]),
                   "ev_phase_mod_2pi_rad": float(initial["initial_phase_rad"]),
                   "mode_gauge": "local AH port bases are phase-aligned to each mode's center E/H before extracting the slow complex coefficient; physical O/X fields retain their relative phase",
                   "ah_four_state_residual_max": float(initial["max_ah_four_state_residual_relative"]),
                   "ah_forward_projection_max": float(initial["max_ah_forward_projection_relative"]),
                   "ah_backward_coefficient_ratio_max": float(initial["max_ah_backward_coefficient_ratio"]),
                   "forward_projection_max": float(initial["max_forward_projection_relative"]),
                   "boundary_residual_max": float(initial["max_boundary_residual_relative"]),
                   "phase_taylor_max_rad": float(initial["max_phase_taylor_error_rad"]),
                   "envelope_fit_relative": float(initial["source_fit_relative"])},
               "inbound": inbound_diagnostics,
               "window": {k: float(incident[k]) for k in ("direct_window_power_W", "forward_power_W",
                          "backward_power_W", "full_projection_relative", "forward_projection_relative",
                          "incident_O_power_W", "incident_X_power_W", "incident_cross_power_W")},
               "feedback_relative_error": feedback_error, "receiver_diagnostics": diagnostics,
               "response": {k: {n: _complex_value(v) for n, v in x.items()} for k, x in response.items()},
               "reference_response": {k: {n: _complex_value(v) for n, v in x.items()} for k, x in baseline.items()},
               "comparisons": comparisons, "elapsed_s": time.perf_counter()-started,
               "scope": "Ideal source to common-window finite template; no ground receiver antenna or complete reflected path."}
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print("S4o completed: window W", float(incident["direct_window_power_W"]),
          "receiver comparisons", all(x["pass"] for x in comparisons.values()), flush=True)
    return bool(all(x["pass"] for x in comparisons.values()))
