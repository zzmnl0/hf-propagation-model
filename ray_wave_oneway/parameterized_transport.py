"""S4m coherent window-to-receiver transport in the S4l 3-D background.

The S4l output is read-only.  This case rebuilds the window and extension
scattering blocks in its own output directory; only then are the internal
forward/backward states used to initialize AH ray bundles.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
import time
from pathlib import Path

import numpy as np

from .galerkin import solve_galerkin_slab
from .config import ONEWAY_AH_FD_SETTINGS, ONEWAY_L2_SETTINGS
from .local_wave import MediumSnapshot, modal_ports
from .nonlinear_background import _redheffer
from .parameterized_incident import _model, _model_for_branch, _port_match, _providers
from .parameterized_receiver import OUT as REFERENCE_OUT, _incident, _sample_slice
from .parameterized_transport_config import ParameterizedTransportCase
from .propagation import prepare_windows
from .ray_bundle_transport import align_phase, field_vector, select_mode, state_matrix, trace_bundle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output2/ray_wave_oneway/s4/parameterized_transport"


def numerical_settings():
    """Scientific integration settings that determine all reusable rays."""
    return json.loads(json.dumps({"AH_finite_difference": ONEWAY_AH_FD_SETTINGS,
                                  "AH_plane_integrator_L2": ONEWAY_L2_SETTINGS}))


def _parts(case, model, background, total, origin, basis, carrier):
    """Rebuild four-window A and four-extension B in common S4l ports."""
    name, periods, n, m, nw, ne = case.transport_level
    modes = np.arange(-(n//2), n//2+1)
    bins = np.array([(i, j) for i in modes for j in modes])
    matrices = {"bg": None, "total": None, "ext": None}
    previous = win_exit = last = None
    port_error = 0.
    slices = [(i*case.thickness_m/nw, case.thickness_m/nw, True) for i in range(nw)]
    slices += [(case.thickness_m+i*case.extension_m/ne, case.extension_m/ne, False)
               for i in range(ne)]
    for distance, thickness, perturbed in slices:
        start = origin + basis[:, 0]*distance/1000.
        center = start + basis[:, 0]*thickness/2000.
        layer = MediumSnapshot.from_ah_model(model, center, case.medium_time_s)
        window = prepare_windows(model, layer, start, basis, thickness, periods, bins,
                                 case.medium_time_s, carrier_kuv_rad_m=carrier,
                                 allow_ne_gradient=True)
        if previous is not None:
            port_error = max(port_error, _port_match(previous, window))
        _, bg, delta = _sample_slice(case, background, total, origin, basis, periods,
                                      m, distance+thickness/2, perturbed)
        sbg = solve_galerkin_slab(window, layer, bg)
        if perturbed:
            stotal = solve_galerkin_slab(window, layer, bg+delta)
            for key, value in (("bg", sbg), ("total", stotal)):
                matrices[key] = value if matrices[key] is None else _redheffer(matrices[key], value)
            win_exit = window
        else:
            matrices["ext"] = sbg if matrices["ext"] is None else _redheffer(matrices["ext"], sbg)
        previous = last = window
    if port_error > 1e-8:
        raise ValueError("S4m full-wave block interface mismatch")
    return matrices, win_exit, last, port_error


def _face_windows(case, model, origin, basis, carrier):
    _, periods, n, _, nw, ne = case.transport_level
    modes = np.arange(-(n//2), n//2+1)
    bins = np.array([(i, j) for i in modes for j in modes])
    def window(distance, thickness):
        start = origin + basis[:, 0]*distance/1000.
        mid = start + basis[:, 0]*thickness/2000.
        layer = MediumSnapshot.from_ah_model(model, mid, case.medium_time_s)
        return prepare_windows(model, layer, start, basis, thickness, periods, bins,
                               case.medium_time_s, carrier_kuv_rad_m=carrier,
                               allow_ne_gradient=True)
    return (window(case.thickness_m-case.thickness_m/nw, case.thickness_m/nw),
            window(case.thickness_m+case.extension_m-case.extension_m/ne,
                   case.extension_m/ne))


def _restore(case, branch, model, background, total, origin, basis, carrier):
    """Save independent A/B blocks and verify the selected full-wave reference."""
    OUT.mkdir(parents=True, exist_ok=True)
    name = case.transport_level[0]
    reference = REFERENCE_OUT/f"{branch.lower()}_{name}.npz"
    with np.load(reference) as ref:
        source = ref["source"].copy()
        reference_rx = {k: ref[f"output_{k}"].copy() for k in ("bg", "total")}
        ref_basis = ref["basis_suv_ecef"].copy()
        ref_carrier = ref["carrier_kuv_rad_m"].copy()
    if not (np.allclose(ref_basis, basis, atol=1e-12, rtol=0)
            and np.allclose(ref_carrier, carrier, atol=1e-12, rtol=0)):
        raise ValueError("full-wave reference uses a different physical frame")
    path = OUT/f"{branch.lower()}_blocks.npz"
    meta_path = OUT/f"{branch.lower()}_blocks.meta.json"
    case_text = json.dumps(asdict(case), sort_keys=True)
    identity = {"format": "S4m_fullwave_blocks_v1", "case": json.loads(case_text),
                "incident_branch": branch, "numerics": numerical_settings()}
    if path.exists():
        if not meta_path.exists() or json.loads(meta_path.read_text(encoding="utf-8")) != identity:
            raise ValueError("full-wave block cache lacks matching numerical settings")
        with np.load(path) as saved:
            if str(saved["case_json"]) != case_text:
                raise ValueError("existing S4m blocks have a different case")
            arrays = {key: saved[key].copy() for key in saved.files if key != "case_json"}
        win_exit, last = _face_windows(case, model, origin, basis, carrier)
    else:
        matrices, win_exit, last, port_error = _parts(case, model, background, total,
                                                       origin, basis, carrier)
        size = len(source)//2
        arrays = {"source": source, "A_bg": matrices["bg"], "A_total": matrices["total"],
                  "B": matrices["ext"], "port_error": np.array(port_error)}
        B = arrays["B"]
        for key in ("bg", "total"):
            A = arrays[f"A_{key}"]
            a21, a22 = A[size:, :size], A[size:, size:]
            b11, b21 = B[:size, :size], B[size:, :size]
            x0 = a21 @ source[:size]
            operator = np.eye(size)-a22 @ b11
            x = np.linalg.solve(operator, x0)
            y = b11 @ x
            arrays[f"x_{key}"], arrays[f"y_{key}"] = x, y
            arrays[f"x0_{key}"], arrays[f"rx_{key}"] = x0, b21 @ x
            arrays[f"feedback_residual_{key}"] = np.array(np.linalg.norm(operator @ x-x0)
                                                               / max(np.linalg.norm(x0), 1e-30))
        np.savez_compressed(path, case_json=np.array(case_text), **arrays)
        meta_path.write_text(json.dumps(identity, indent=2), encoding="utf-8")
    size = len(source)//2
    diagnostics = {"port_error": float(arrays["port_error"])}
    for key in ("bg", "total"):
        expected = reference_rx[key][size:]
        actual = arrays[f"rx_{key}"]
        err = np.linalg.norm(actual-expected)/max(np.linalg.norm(expected), 1e-30)
        diagnostics[key] = {"feedback_residual": float(arrays[f"feedback_residual_{key}"]),
                            "reference_rx_relative_error": float(err),
                            "backward_norm": float(np.linalg.norm(arrays[f"y_{key}"])),
                            "feedback_x_relative": float(np.linalg.norm(arrays[f"x_{key}"]-arrays[f"x0_{key}"])
                                                          /max(np.linalg.norm(arrays[f"x_{key}"]), 1e-30))}
        if err > 1e-8 or diagnostics[key]["feedback_residual"] > 1e-10:
            raise ValueError(f"{branch} {key} feedback does not reproduce the full-wave reference")
    return arrays, win_exit, last, diagnostics


def _features(q, scale):
    x, y = np.asarray(q)[..., 0]/scale[0], np.asarray(q)[..., 1]/scale[1]
    return np.stack((np.ones_like(x), x, y, x*x, x*y, y*y), axis=-1)


def _fit(values, q, scale):
    matrix = _features(q, scale)
    coefficients = np.linalg.lstsq(matrix, values, rcond=None)[0]
    residual = np.linalg.norm(matrix @ coefficients-values)/max(np.linalg.norm(values), 1e-30)
    return coefficients, float(residual)


def _match_samples(case, model, start, target, basis, reference_in, reference_out,
                   tangent, label, bundle, blocks, index):
    """Nine-point physical-face 4-state E/H matching for one angular mode."""
    au, av = case.aperture_halfwidth_m
    scale = np.array([au, av])
    points = np.array([(u*au, v*av) for u in (-1., 0., 1.) for v in (-1., 0., 1.)])
    labels = [p.label for p in reference_in.forward]
    selected = labels.index(label)
    mi = np.column_stack((state_matrix(reference_in, "forward"),
                          state_matrix(reference_in, "backward")))
    fin, bin_ = mi[:, :2], mi[:, 2:]
    initial = np.empty((9, 6), complex)
    exit_matched = np.empty((9, 6), complex)
    exit_local = np.empty((9, 6), complex)
    match_error = 0.
    incoming_backward = 0.
    exit_reflection = 0.
    qc = bundle["uv_m"][0, -1]
    hessian = bundle["hessian_rad_m2"][-1]
    kt_end = basis[:, 1:].T @ bundle["samples"][0, -1, 3:6]
    for j, q in enumerate(points):
        position = start + basis[:, 1:] @ q/1000.
        medium = MediumSnapshot.from_ah_model(model, position, case.medium_time_s)
        local = modal_ports(medium, basis, *tangent)
        li = np.column_stack((state_matrix(local, "forward"), state_matrix(local, "backward")))
        mode = select_mode(local, label)
        gauge = align_phase(bundle["fields_ecef"][0, 0], field_vector(mode))
        for k, kind in enumerate(("bg", "total")):
            x = blocks[f"x_{kind}"][2*index:2*index+2]
            y = blocks[f"y_{kind}"][2*index:2*index+2]
            x0 = blocks[f"x0_{kind}"][2*index:2*index+2]
            target_state = mi @ np.r_[x, y]
            full = np.linalg.solve(li, target_state)
            match_error = max(match_error, np.linalg.norm(li @ full-target_state)
                              /max(np.linalg.norm(target_state), 1e-30))
            incoming_backward = max(incoming_backward, float(np.linalg.norm(full[2:])))
            operator = np.column_stack((li[:, :2], -bin_))
            auto = np.linalg.solve(operator, fin @ x0)
            match_error = max(match_error, np.linalg.norm(operator @ auto-fin @ x0)
                              /max(np.linalg.norm(fin @ x0), 1e-30))
            initial[j, k] = full[selected]/gauge
            initial[j, 2+k] = auto[selected]/gauge
            initial[j, 4+k] = x[selected]/gauge

        # q is measured relative to the center ray at the receiver face.
        qend = qc + q
        position = target + basis[:, 1:] @ qend/1000.
        kt = kt_end + hessian @ q
        medium = MediumSnapshot.from_ah_model(model, position, case.medium_time_s)
        local = modal_ports(medium, basis, *kt)
        ref = modal_ports(reference_out, basis, *kt)
        local_mode = select_mode(local, label)
        gauge = align_phase(bundle["fields_ecef"][0, -1], field_vector(local_mode))
        lf, lb = state_matrix(local, "forward"), state_matrix(local, "backward")
        rf = state_matrix(ref, "forward")
        idx = [p.label for p in local.forward].index(label)
        rhs = lf[:, idx]*gauge
        operator = np.column_stack((rf, -lb))
        solved = np.linalg.solve(operator, rhs)
        match_error = max(match_error, np.linalg.norm(operator @ solved-rhs)
                          /max(np.linalg.norm(rhs), 1e-30))
        exit_reflection = max(exit_reflection, float(np.linalg.norm(solved[2:])))
        exit_matched[j] = sum(solved[i]*field_vector(port) for i, port in enumerate(ref.forward))
        exit_local[j] = field_vector(local_mode)*gauge
    inc, e0 = _fit(initial, points, scale)
    out, e1 = _fit(exit_matched, points, scale)
    raw, e2 = _fit(exit_local, points, scale)
    return inc, out, raw, {"match_residual": float(match_error),
                           "fit_residual": float(max(e0, e1, e2)),
                           "incoming_backward_max": incoming_backward,
                           "exit_reflection_max": exit_reflection}


_WORKER_MODELS = None
_WORKER_START = None
_WORKER_BASIS = None
_WORKER_CASE = None


def _worker_init(case, start, basis):
    global _WORKER_MODELS, _WORKER_START, _WORKER_BASIS, _WORKER_CASE
    background, _, *_ = _providers(case)
    _WORKER_MODELS = {label: _model(case, background, label) for label in ("O", "X")}
    _WORKER_START, _WORKER_BASIS, _WORKER_CASE = start, basis, case


def _worker_bundle(item):
    index, tangent, label = item
    case = _WORKER_CASE
    bundle = trace_bundle(_WORKER_MODELS[label], _WORKER_START, _WORKER_BASIS,
                          tangent, label, case.extension_m, medium_time_s=case.medium_time_s,
                          neighbor_m=case.neighbor_m, plane_samples=case.plane_samples,
                          max_step_km=case.bundle_max_step_km)
    return index, label, bundle


def _worker_refinement(item):
    from .ray_bundle_refine import refine_polarization
    index, tangent, label, path = item
    with np.load(path) as saved:
        bundle = {key: saved[key].copy() for key in saved.files}
    case = _WORKER_CASE
    refined = refine_polarization(_WORKER_MODELS[label], _WORKER_START, _WORKER_BASIS,
                                  tangent, label, bundle, medium_time_s=case.medium_time_s,
                                  neighbor_m=case.neighbor_m, max_step_km=case.bundle_max_step_km)
    return index, label, refined


def run_transport_refinement(case=None, *, branches=("O", "X")):
    """Add four genuine corner rays to every completed full-case bundle."""
    case = ParameterizedTransportCase() if case is None else case
    for branch in branches:
        background, _, *_ = _providers(case)
        model = _model(case, background, branch)
        ray, basis, _, carrier, _ = _incident(case, model, branch)
        start = ray["endpoint_ecef_km"]+basis[:, 0]*case.thickness_m/1000.
        source = OUT/f"{branch.lower()}_full_beams"
        destination = OUT/f"{branch.lower()}_full_beams_9r"
        destination.mkdir(parents=True, exist_ok=True)
        metadata_path = source/"case.json"
        if not metadata_path.exists():
            raise ValueError("five-ray source has no physical-input metadata")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (metadata["case"] != json.loads(json.dumps(asdict(case)))
                or metadata["incident_branch"] != branch or metadata.get("numerics") != numerical_settings()):
            raise ValueError("refinement inputs differ from cached five-ray case")
        if (not np.allclose(metadata["start_ecef_km"], start, rtol=0, atol=1e-10)
                or not np.allclose(metadata["basis_suv_ecef"], basis, rtol=0, atol=1e-12)):
            raise ValueError("refinement frame differs from cached five-ray case")
        n = case.transport_level[2]
        modes = np.arange(-(n//2), n//2+1)
        expected_bins = np.array([(u, v) for u in modes for v in modes])
        expected_tangent = carrier+2*np.pi*expected_bins/np.asarray(case.transport_level[1])
        if (metadata.get("format") != "S4m_bundle_inputs_v1"
                or metadata["selected_indices"] != list(range(n*n))
                or not np.array_equal(metadata["indices"], expected_bins)
                or not np.allclose(metadata["tangent_k_rad_m"], expected_tangent, rtol=0, atol=1e-12)):
            raise ValueError("refinement angular spectrum differs from cached five-ray case")
        dest_metadata = destination/"case.json"
        if dest_metadata.exists():
            if json.loads(dest_metadata.read_text(encoding="utf-8")) != metadata:
                raise ValueError("nine-ray cache has different physical inputs")
        else:
            if any(destination.glob("*.npz")):
                raise ValueError("nine-ray cache lacks physical-input metadata")
            dest_metadata.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        tangents = np.asarray(metadata["tangent_k_rad_m"])
        items = [(i, tangents[i], label, str(source/f"{i:03d}_{label}.npz"))
                 for i in metadata["selected_indices"] for label in ("O", "X")]
        if not all(Path(item[3]).exists() for item in items):
            raise ValueError("complete five-ray angular spectrum is required first")
        pending = [item for item in items if not (destination/f"{item[0]:03d}_{item[2]}.npz").exists()]
        print(f"S4m {branch} nine-ray: {len(items)} bundles, {len(pending)} to refine", flush=True)
        with ProcessPoolExecutor(max_workers=case.workers, initializer=_worker_init,
                                 initargs=(case, start, basis)) as executor:
            futures = [executor.submit(_worker_refinement, item) for item in pending]
            for count, future in enumerate(as_completed(futures), 1):
                i, label, result = future.result()
                np.savez_compressed(destination/f"{i:03d}_{label}.npz", **result)
                if count % 10 == 0 or count == len(pending):
                    print(f"S4m {branch} nine-ray: refined {count}/{len(pending)}", flush=True)
    return True


def _project(fields, reference):
    u, v = reference["template_u_m"], reference["template_v_m"]
    wu, wv = np.ones(len(u)), np.ones(len(v))
    wu[[0, -1]] = .5
    wv[[0, -1]] = .5
    weights = wu[:, None]*wv[None, :]*(u[1]-u[0])*(v[1]-v[0])
    result = {}
    for name in ("central", "side"):
        et, ht = reference[f"template_{name}_E"], reference[f"template_{name}_H"]
        electric, magnetic = fields[..., :3], fields[..., 3:]
        density = (np.cross(np.conj(et), magnetic)+np.cross(electric, np.conj(ht)))[..., 0]/4.
        result[name] = complex(np.sum(weights*density))
    return result


def _comparison(actual, reference, key):
    absolute = abs(actual-reference)
    relative = absolute/max(abs(reference), 1e-30)
    low = key == "delta" and abs(reference)**2 < 1e-8
    return {"absolute": float(absolute), "relative": float(relative),
            "reference_power_W": float(abs(reference)**2),
            "criterion": "absolute_5e-6" if low else "relative_5_percent",
            "pass": bool(absolute <= 5e-6 if low else relative <= .05)}


def _complex_json(value):
    return [float(value.real), float(value.imag)]


def _verify_nine_ray(refined, bundle, model, start, basis, tangent, case):
    """Check each saved refinement against the actual face and AH medium."""
    ns = case.plane_samples
    corners = refined["corner_samples"]
    fields = refined["corner_fields_ecef"]
    trajectory = refined["corner_trajectory"]
    lengths = refined["corner_trajectory_lengths"]
    phases = refined["neighbor_polarization_phase_rad"]
    if (corners.shape != (4, ns, 8) or fields.shape != (4, ns, 6)
            or trajectory.ndim != 3 or trajectory.shape[0] != 4 or trajectory.shape[2] != 9
            or lengths.shape != (4,) or phases.shape != (5, ns)
            or not np.all(np.isfinite(corners)) or not np.all(np.isfinite(fields))
            or not np.all(np.isfinite(phases))
            or not np.allclose(refined["old_neighbor_phase_rad"],
                               bundle["neighbor_polarization_phase_rad"], rtol=0, atol=1e-14)):
        raise ValueError("invalid or mismatched nine-ray refinement")
    offsets = case.neighbor_m*np.array([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])
    expected = start+(offsets @ basis[:, 1:].T)/1000.
    launch = float(1000*np.max(np.linalg.norm(corners[:, 0, :3]-expected, axis=1)))
    tangent_error = float(np.max(abs(corners[:, 0, 3:6] @ basis[:, 1:]-tangent)))
    plane_s = 1000.*np.einsum("rpd,d->rp", corners[:, :, :3]-start, basis[:, 0])
    plane_error = float(np.max(abs(plane_s-bundle["planes_m"][None, :])))
    shell = 0.
    for r in range(4):
        count = int(lengths[r])
        if count < 2 or count > trajectory.shape[1] or not np.all(np.isfinite(trajectory[r, :count])):
            raise ValueError("nine-ray adaptive trajectory is incomplete")
        if np.linalg.norm(trajectory[r, count-1, :3]-corners[r, -1, :3]) > 1e-8:
            raise ValueError("corner trajectory and receiver sample disagree")
        for p in (0, ns//2, ns-1):
            pos = corners[r, p, :3]
            k = corners[r, p, 3:6]*1000.
            shell = max(shell, float(abs(np.dot(k, k)/model.k0**2
                                         -model.n2_raw(pos, k, t=case.medium_time_s))))
    fit_residual = float(refined["gradient_fit_max_relative_residual"])
    fit_condition = float(refined["gradient_fit_max_condition"])
    if (launch > 1e-5 or tangent_error > 1e-9 or plane_error > 1e-4 or shell > 1e-8
            or not np.isfinite(fit_residual) or not np.isfinite(fit_condition) or fit_condition > 1e8):
        raise ValueError("nine-ray geometry, shell, or quadratic fit failed validation")
    return {"launch_m": launch, "tangent_rad_m": tangent_error, "plane_m": plane_error,
            "shell": shell, "fit_residual": fit_residual, "fit_condition": fit_condition}


def reconstruct_receiver_fields(case, model, models, start, target, basis,
                                win_exit, last, blocks, reference, bundles):
    """Reconstruct RX E/H and diagnostics from already loaded ray bundles.

    ``bundles`` contains (index, label, five_ray_dict, nine_ray_dict_or_None).
    The computation reads inputs only and does not load or write caches.
    """
    tangent = win_exit["tangent_k_rad_m"]
    u, v = reference["template_u_m"], reference["template_v_m"]
    uu, vv = np.meshgrid(u, v, indexing="ij")
    q = np.column_stack((uu.ravel(), vv.ravel()))
    scale = np.asarray(case.aperture_halfwidth_m)
    names = ("exact", "auto", "five", "noexit", "nomatch", "linear")
    fields = {f"{name}_{key}": np.zeros((len(q), 6), complex)
              for name in names for key in ("bg", "total")}
    diagnostics = {"max_match_residual": 0., "max_fit_residual": 0.,
                   "max_incoming_backward": 0., "max_exit_reflection": 0.,
                   "min_jacobian": 1e100, "min_mode_gap_rad_m": 1e100,
                   "max_adiabatic_indicator": 0., "max_shell_residual": 0.,
                   "max_hessian_antisymmetry": 0., "max_neighbor_eikonal_error_rad": 0.,
                   "nine_ray_count": 0, "max_nine_ray_fit_residual": 0.,
                   "max_nine_ray_fit_condition": 0., "max_phase_gradient_change_rad_m": 0.,
                   "max_nine_ray_launch_m": 0., "max_nine_ray_tangent_rad_m": 0.,
                   "max_nine_ray_plane_m": 0., "max_nine_ray_shell": 0.}
    area = float(np.prod(win_exit["periods_m"]))
    for index, label, bundle, refined in bundles:
        in_ports = win_exit["slabs"][index].right_ports
        inc, matched, local, match = _match_samples(case, model, start, target, basis,
                                                     in_ports, last["right_medium"], tangent[index],
                                                     label, bundle, blocks, index)
        for src, dest in (("match_residual", "max_match_residual"),
                          ("fit_residual", "max_fit_residual"),
                          ("incoming_backward_max", "max_incoming_backward"),
                          ("exit_reflection_max", "max_exit_reflection")):
            diagnostics[dest] = max(diagnostics[dest], match[src])
        diagnostics["min_jacobian"] = min(diagnostics["min_jacobian"], float(np.min(bundle["determinant"])))
        diagnostics["min_mode_gap_rad_m"] = min(diagnostics["min_mode_gap_rad_m"], float(np.min(bundle["mode_gap_rad_m"])))
        diagnostics["max_adiabatic_indicator"] = max(diagnostics["max_adiabatic_indicator"], float(np.max(bundle["adiabatic_indicator"])))
        diagnostics["max_shell_residual"] = max(diagnostics["max_shell_residual"], float(bundle["max_ray_shell_residual"]))
        diagnostics["max_hessian_antisymmetry"] = max(diagnostics["max_hessian_antisymmetry"], float(np.max(bundle["hessian_antisymmetry"])))
        diagnostics["max_neighbor_eikonal_error_rad"] = max(diagnostics["max_neighbor_eikonal_error_rad"], float(np.max(abs(bundle["eikonal_neighbor_error_rad"]))))
        qc = bundle["uv_m"][0, -1]
        delta = q-qc
        jac = bundle["jacobian"][-1]
        q0 = delta @ np.linalg.inv(jac).T
        kt = basis[:, 1:].T @ bundle["samples"][0, -1, 3:6]
        hessian = bundle["hessian_rad_m2"][-1]
        pol5 = bundle["neighbor_polarization_phase_rad"][:, -1]
        pol = pol5
        if refined is not None:
            checked = _verify_nine_ray(refined, bundle, models[label], start, basis, tangent[index], case)
            pol = refined["neighbor_polarization_phase_rad"][:, -1].copy()
            diagnostics["max_nine_ray_fit_residual"] = max(
                diagnostics["max_nine_ray_fit_residual"], float(refined["gradient_fit_max_relative_residual"]))
            diagnostics["max_nine_ray_fit_condition"] = max(
                diagnostics["max_nine_ray_fit_condition"], float(refined["gradient_fit_max_condition"]))
            for key, field in (("launch_m", "max_nine_ray_launch_m"),
                               ("tangent_rad_m", "max_nine_ray_tangent_rad_m"),
                               ("plane_m", "max_nine_ray_plane_m"),
                               ("shell", "max_nine_ray_shell")):
                diagnostics[field] = max(diagnostics[field], checked[key])
            diagnostics["nine_ray_count"] += 1
            delta_gradient = np.array([(pol[1]-pol[2])-(pol5[1]-pol5[2]),
                                       (pol[3]-pol[4])-(pol5[3]-pol5[4])])/(2.*case.neighbor_m)
            diagnostics["max_phase_gradient_change_rad_m"] = max(
                diagnostics["max_phase_gradient_change_rad_m"], float(np.linalg.norm(delta_gradient)))
        pol_gradient = np.array([pol[1]-pol[2], pol[3]-pol[4]])/(2.*case.neighbor_m)
        geometric = (bundle["samples"][0, -1, 7] + delta @ kt
                     + .5*np.einsum("ni,ij,nj->n", delta, hessian, delta))
        phase = geometric + pol[0] + q0 @ pol_gradient
        wave = np.exp(1j*phase)/np.sqrt(area*bundle["determinant"][-1])
        pol5_gradient = np.array([pol5[1]-pol5[2], pol5[3]-pol5[4]])/(2.*case.neighbor_m)
        wave5 = np.exp(1j*(geometric+pol5[0]+q0 @ pol5_gradient))/np.sqrt(area*bundle["determinant"][-1])
        fi, fo = _features(q0, scale), _features(delta, scale)
        coeff, end, raw = fi @ inc, fo @ matched, fo @ local
        coeff_linear, end_linear = fi[:, :3] @ inc[:3], fo[:, :3] @ matched[:3]
        for k, key in enumerate(("bg", "total")):
            for name, a, b, factor in (("exact", coeff[:, k], end, wave),
                                       ("auto", coeff[:, 2+k], end, wave),
                                       ("five", coeff[:, k], end, wave5),
                                       ("noexit", coeff[:, k], raw, wave),
                                       ("nomatch", coeff[:, 4+k], raw, wave),
                                       ("linear", coeff_linear[:, k], end_linear, wave)):
                contribution = factor[:, None]*a[:, None]*b
                fields[f"{name}_{key}"] += np.column_stack((contribution[:, :3] @ basis,
                                                              contribution[:, 3:] @ basis))
    shape = (len(u), len(v), 6)
    fields = {k: value.reshape(shape) for k, value in fields.items()}
    for name in names:
        fields[f"{name}_delta"] = fields[f"{name}_total"]-fields[f"{name}_bg"]
    response = {key: _project(value, reference) for key, value in fields.items()}
    return fields, response, diagnostics


def _run_branch(case, branch, *, probe=False):
    started = time.perf_counter()
    background, total, *_ = _providers(case)
    model = _model(case, background, branch)
    models = {label: _model_for_branch(model, label) for label in ("O", "X")}
    ray, basis, _, carrier, _ = _incident(case, model, branch)
    origin = ray["endpoint_ecef_km"]
    blocks, win_exit, last, feedback = _restore(case, branch, model, background,
                                                total, origin, basis, carrier)
    start = origin+basis[:, 0]*case.thickness_m/1000.
    target = start+basis[:, 0]*case.extension_m/1000.
    tangent = win_exit["tangent_k_rad_m"]
    indices = win_exit["indices"]
    selected = [len(indices)//2] if probe else list(range(len(indices)))
    work = [(i, tangent[i], label) for i in selected for label in ("O", "X")]
    tag = "probe" if probe else "full"
    beam_dir = OUT/f"{branch.lower()}_{tag}_beams"
    beam_dir.mkdir(parents=True, exist_ok=True)
    cache_metadata = {"format": "S4m_bundle_inputs_v1", "case": asdict(case),
                      "numerics": numerical_settings(),
                      "incident_branch": branch, "start_ecef_km": start.tolist(),
                      "basis_suv_ecef": basis.tolist(), "tangent_k_rad_m": tangent.tolist(),
                      "indices": indices.tolist(), "selected_indices": selected}
    metadata_path = beam_dir/"case.json"
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
        if previous != json.loads(json.dumps(cache_metadata)):
            raise ValueError("cached bundles have different case or physical port inputs")
    else:
        if any(beam_dir.glob("*.npz")):
            raise ValueError("cached bundles lack physical-input metadata")
        metadata_path.write_text(json.dumps(cache_metadata, indent=2), encoding="utf-8")
    refined_dir = beam_dir.parent/f"{beam_dir.name}_9r"
    if not probe and refined_dir.exists():
        refined_metadata = refined_dir/"case.json"
        if any(refined_dir.glob("*.npz")) and not refined_metadata.exists():
            raise ValueError("nine-ray bundles lack physical-input metadata")
        if refined_metadata.exists() and json.loads(refined_metadata.read_text(encoding="utf-8")) != json.loads(json.dumps(cache_metadata)):
            raise ValueError("nine-ray bundles have different physical inputs")
    pending = []
    for i, kt, label in work:
        path = beam_dir/f"{i:03d}_{label}.npz"
        if not path.exists():
            pending.append((i, kt, label))
    print(f"S4m {branch} {tag}: {len(work)} bundles, {len(pending)} to trace", flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=case.workers, initializer=_worker_init,
                                 initargs=(case, start, basis)) as executor:
            futures = {executor.submit(_worker_bundle, task): task for task in pending}
            for done, future in enumerate(as_completed(futures), 1):
                i, label, bundle = future.result()
                np.savez_compressed(beam_dir/f"{i:03d}_{label}.npz", **bundle)
                if done % 10 == 0 or done == len(pending):
                    print(f"S4m {branch} {tag}: traced {done}/{len(pending)}", flush=True)
    with np.load(REFERENCE_OUT/f"{branch.lower()}_{case.transport_level[0]}.npz") as saved:
        reference = {k: saved[k].copy() for k in saved.files if k.startswith("template_")}
        for k in ("bg", "total", "delta"):
            reference[f"field_{k}"] = np.concatenate((saved[f"receiver_E_{k}"],
                                                       saved[f"receiver_H_{k}"]), axis=-1)
    bundles = []
    for index, _, label in work:
        with np.load(beam_dir/f"{index:03d}_{label}.npz") as saved:
            bundle = {key: saved[key].copy() for key in saved.files}
        refined_path = beam_dir.parent/f"{beam_dir.name}_9r"/f"{index:03d}_{label}.npz"
        refined = None
        if refined_path.exists():
            with np.load(refined_path) as saved:
                refined = {key: saved[key].copy() for key in saved.files}
        bundles.append((index, label, bundle, refined))
    print(f"S4m {branch} {tag}: projecting {len(bundles)} cached bundles", flush=True)
    fields, response, diagnostics = reconstruct_receiver_fields(
        case, model, models, start, target, basis, win_exit, last, blocks,
        reference, bundles)
    names = ("exact", "auto", "five", "noexit", "nomatch", "linear")
    baseline = {key: _project(reference[f"field_{key}"], reference) for key in ("bg", "total", "delta")}
    comparisons = {name: {f"{template}_{key}": _comparison(response[f"{name}_{key}"][template],
                            baseline[key][template], key)
                            for template in ("central", "side") for key in ("total", "delta")}
                   for name in names}
    np.savez_compressed(OUT/f"{branch.lower()}_{tag}_fields.npz", **fields,
                        **{f"reference_{k}": v for k, v in reference.items()},
                        basis_suv_ecef=basis, indices=indices, selected_indices=np.array(selected))
    return {"branch": branch, "scope": tag, "selected_bins": len(selected),
            "feedback": feedback, "transport_diagnostics": diagnostics,
            "H": {name: {key: _complex_json(val) for key, val in values.items()}
                  for name, values in response.items()},
            "H_reference": {name: {key: _complex_json(val) for key, val in values.items()}
                            for name, values in baseline.items()},
            "comparisons": comparisons, "elapsed_s": time.perf_counter()-started}


def run_parameterized_transport(case=None, *, branches=("O", "X"), probe=False,
                                expected_branches=("O", "X"), entry_case="parameterized-transport"):
    case = ParameterizedTransportCase() if case is None else case
    branches = tuple(branches)
    expected_branches = tuple(expected_branches)
    if not branches or len(set(branches)) != len(branches) or any(b not in ("O", "X") for b in branches):
        raise ValueError("invalid selected transport branches")
    full_scope = set(branches) == set(expected_branches)
    suffix = "" if full_scope else "_"+"_".join(b.lower() for b in branches)
    summary_name = ("probe"+suffix+"_summary.json") if probe else ("summary"+suffix+".json")
    manifest_name = "manifest"+suffix+".json"
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"format": "S4m_ray_bundle_transport_v1", "case": asdict(case),
               "numerics": numerical_settings(), "selected_branches": list(branches),
               "expected_branches": list(expected_branches),
               "status": "PROBE_ONLY" if probe else "COMPUTED_PENDING_REVIEW",
               "field_convention": "exp(+i*k.r-i*omega*t)",
               "exact_scope": "exact internal full-wave forward/backward field; local exit transport",
               "auto_scope": "window A21 without background feedback, local no-right-incidence match",
               "branches": {}}
    for branch in branches:
        summary["branches"][branch] = _run_branch(case, branch, probe=probe)
        if not probe:
            complete = all(data["transport_diagnostics"]["nine_ray_count"] == 2*data["selected_bins"]
                           for data in summary["branches"].values())
            passed = all(item["pass"] for data in summary["branches"].values()
                         for item in data["comparisons"]["exact"].values())
            numerical_status = ("NINE_RAY_INCOMPLETE" if not complete else
                                "COMPUTED_PENDING_REVIEW" if passed else "RECEIVER_CRITERION_NOT_MET")
            summary["numerical_status"] = numerical_status
            summary["status"] = ("RUNNING" if len(summary["branches"]) < len(branches) else
                                 numerical_status if full_scope else "PARTIAL_SELECTED_BRANCHES")
        (OUT/summary_name).write_text(
            json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        if not probe:
            manifest = {"format": summary["format"], "case": summary["case"],
                        "status": summary["status"], "numerical_status": summary["numerical_status"],
                        "numerics": summary["numerics"], "selected_branches": list(branches),
                        "expected_branches": list(expected_branches),
                        "commands": [f"python -m ray_wave_oneway --case {entry_case}",
                                     f"python -m ray_wave_oneway --case {entry_case}-refine",
                                     f"python -m ray_wave_oneway --case {entry_case}"],
                        "reference": str(REFERENCE_OUT), "branches": {}}
            for name, data in summary["branches"].items():
                geometry = OUT/f"{name.lower()}_full_beams"
                nine = OUT/f"{name.lower()}_full_beams_9r"
                five_files = sorted(p.relative_to(OUT).as_posix() for p in geometry.glob("*.npz"))
                nine_files = sorted(p.relative_to(OUT).as_posix() for p in nine.glob("*.npz")) if nine.exists() else []
                manifest["branches"][name] = {"blocks": f"{name.lower()}_blocks.npz",
                    "fields": f"{name.lower()}_full_fields.npz", "five_ray_files": five_files,
                    "nine_ray_files": nine_files,
                    "nine_ray_records_verified": data["transport_diagnostics"]["nine_ray_count"],
                    "expected_modes": 2*data["selected_bins"]}
            (OUT/manifest_name).write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    if probe:
        return True
    return all(data["transport_diagnostics"]["nine_ray_count"] == 2*data["selected_bins"]
               and all(item["pass"] for item in data["comparisons"]["exact"].values())
               for data in summary["branches"].values())
