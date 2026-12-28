"""Parameterized 3-D AH incidence and finite local receiver reference.

The 60 m perturbed window and 300 m background extension are composed as
complete two-sided Maxwell scattering matrices.  AH rays are independent
geometric references on the same receiver plane; they do not supply the
complex amplitude of the Maxwell receiver field.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
from scipy.constants import c, mu_0
from models.ray_tracer_ah_3d_ecef import group_velocity_ah3d_ecef
from utils import enu_basis
from .ah_adapter import trace_to_plane
from .galerkin import midpoint_grid, solve_galerkin_slab
from .local_wave import MediumSnapshot
from .nonlinear_background import _redheffer
from .parameterized_incident import (_frame, _model, _model_for_branch, _port_checks,
                                     _port_match, _providers)
from .parameterized_receiver_config import ParameterizedReceiverCase
from .propagation import _power_inner, prepare_windows


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output2/ray_wave_oneway/s4/parameterized_receiver"
INPUT = ROOT / "output2/ray_wave_oneway/s4/parameterized_incident/observables.npz"


def _bump(x, halfwidth):
    q = np.asarray(x) / halfwidth
    result = np.zeros_like(q, dtype=float)
    inside = np.abs(q) < 1
    result[inside] = np.exp(1. - 1. / (1. - q[inside]**2))
    return result


def _incident(case, model, branch):
    """Reuse S4k trajectory only after checking its state against the provider."""
    manifest = json.loads((INPUT.parent/"manifest.json").read_text(encoding="utf-8"))
    incident_fields = ("earth_radius_km", "frequency_mhz", "fof2_mhz", "hmf2_km", "ymf2_km",
                       "tx_lat_deg", "tx_lon_deg", "elevation_deg", "bearing_deg",
                       "plane_x_height_km", "magnetic_field_t", "dip_deg", "medium_time_s", "seed")
    mismatch = [name for name in incident_fields if manifest["case"].get(name) != getattr(case, name)]
    _, _, _, _, smooth, spread = _providers(case)
    if (mismatch or manifest.get("smooth_background") != smooth
            or manifest.get("spread_f") != spread
            or manifest.get("coordinate_model") != "geocentric_spherical_ecef"):
        raise ValueError(f"S4k cached incident case does not match current physical parameters: {mismatch}")
    prefix = branch.lower()
    with np.load(INPUT) as data:
        trajectory = data[f"{prefix}_ray_trajectory_ecef_km"].copy()
        wavevectors = data[f"{prefix}_ray_wavevector_ecef_rad_km"].copy()
        times = data[f"{prefix}_ray_group_time_s"].copy()
        ray = {"endpoint_ecef_km": trajectory[-1], "endpoint_k_ecef_rad_km": wavevectors[-1],
               "group_time_s": times}
        snapshot = MediumSnapshot.from_ah_model(model, trajectory[-1], case.medium_time_s)
        ne_error = abs(snapshot.Ne_m3-float(data[f"{prefix}_port_ne_m3"])) / snapshot.Ne_m3
        b_error = np.linalg.norm(snapshot.B_ecef_T-data[f"{prefix}_port_B_ecef_T"]) / np.linalg.norm(snapshot.B_ecef_T)
    n2 = model.n2_raw(trajectory[-1], wavevectors[-1], t=case.medium_time_s)
    shell = abs(np.dot(wavevectors[-1], wavevectors[-1])/model.k0**2-n2)
    if max(ne_error, b_error, shell) > 1e-8:
        raise ValueError("S4k entrance is inconsistent with the active AH medium")
    basis, velocity, carrier = _frame(model, ray, case.medium_time_s)
    return ray, basis, velocity, carrier, {"ne_relative": float(ne_error),
                                           "B_relative": float(b_error), "shell": float(shell)}


def _sample_slice(case, background, total, origin, basis, periods, m, distance, perturbed):
    u, v = midpoint_grid(periods, m)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    positions = (origin[None, None, :] + (distance*basis[:, 0]
                 + uu[..., None]*basis[:, 1] + vv[..., None]*basis[:, 2])/1000.)
    bg = np.empty((m, m))
    delta = np.zeros((m, m))
    envelope = (_bump(uu, case.perturbation_halfwidth_m[0])
                * _bump(vv, case.perturbation_halfwidth_m[1]))
    # C-infinity bump with support at both normal faces; equals 1 at midpoint.
    normal = float(_bump(np.array([distance-case.thickness_m/2]), case.thickness_m/2)[0]) if perturbed else 0.
    for i, j in np.ndindex(bg.shape):
        point = positions[i, j]
        bg[i, j] = background.get_Ne_ecef(point, case.earth_radius_km, t=case.medium_time_s)
        if normal and envelope[i, j]:
            delta[i, j] = (total.get_Ne_ecef(point, case.earth_radius_km, t=case.medium_time_s)-bg[i, j]) * envelope[i, j]*normal
    if np.any(bg + delta < 0):
        raise ValueError("localized perturbation produced negative density")
    return positions, bg, delta


def _templates(case, window, branch):
    """Fixed continuous aperture and power-normalized E/H test templates."""
    a, b = case.aperture_halfwidth_m
    u, v = np.linspace(-a, a, case.template_samples), np.linspace(-b, b, case.template_samples)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    weights_u, weights_v = np.ones(len(u)), np.ones(len(v))
    weights_u[[0, -1]] = .5
    weights_v[[0, -1]] = .5
    weights = (weights_u[:, None]*weights_v[None, :])*(u[1]-u[0])*(v[1]-v[0])
    envelope = _bump(uu, a)*_bump(vv, b)
    norm2 = float(np.sum(weights*envelope**2))
    kappa = 2*np.pi / 500.0
    ph = np.exp(1j*kappa*uu)
    alpha = np.sum(weights*envelope**2*ph)/norm2
    center = envelope/np.sqrt(norm2)
    side = envelope*(ph-alpha)/np.sqrt(norm2*(1-abs(alpha)**2))
    count = len(window["slabs"])
    central_ports = window["slabs"][count//2].right_ports.forward
    fixed = next(port for port in central_ports if port.label == branch)
    all_ports = [slab.right_ports.forward for slab in window["slabs"]]
    tangent = window["tangent_k_rad_m"]
    carrier = window["carrier_kuv_rad_m"]
    area = float(np.prod(window["periods_m"]))
    vectors, coverage = {}, {}
    for name, env in (("central", center), ("side", side)):
        q = np.zeros(2*count, complex)
        for i, pair in enumerate(all_ports):
            G = tangent[i]-carrier
            integral = np.sum(weights*np.conj(env)*np.exp(1j*(G[0]*uu+G[1]*vv)))/np.sqrt(area)
            for j, port in enumerate(pair):
                q[2*i+j] = _power_inner(fixed.electric_suv, fixed.magnetic_suv,
                                        port.electric_suv, port.magnetic_suv)*integral
        # q @ amplitudes is <template, field>; no truncation renormalization.
        vectors[name] = q
        coverage[name] = float(np.sum(abs(q)**2))
    phase = np.exp(1j*(carrier[0]*uu+carrier[1]*vv))
    fields = {"u_m": u, "v_m": v, "central_E": center[..., None]*phase[..., None]*fixed.electric_suv,
              "central_H": center[..., None]*phase[..., None]*fixed.magnetic_suv,
              "side_E": side[..., None]*phase[..., None]*fixed.electric_suv,
              "side_H": side[..., None]*phase[..., None]*fixed.magnetic_suv}
    return vectors, coverage, fields, {"normalization_integral_m2": norm2,
                                       "orthogonalization_real": float(alpha.real),
                                       "orthogonalization_imag": float(alpha.imag),
                                       "side_carrier_offset_rad_m": kappa}


def _field(window, amplitudes, u, v):
    uu, vv = np.meshgrid(u, v, indexing="ij")
    k = window["tangent_k_rad_m"]
    phase = np.exp(1j*(k[:, 0, None, None]*uu+k[:, 1, None, None]*vv))
    ports = [slab.right_ports.forward for slab in window["slabs"]]
    electric = np.array([sum(amplitudes[2*i+j]*p.electric_suv for j, p in enumerate(pair))
                         for i, pair in enumerate(ports)])
    magnetic = np.array([sum(amplitudes[2*i+j]*p.magnetic_suv for j, p in enumerate(pair))
                         for i, pair in enumerate(ports)])
    fac = np.sqrt(np.prod(window["periods_m"]))
    return (np.einsum("nuv,nd->uvd", phase, electric)/fac,
            np.einsum("nuv,nd->uvd", phase, magnetic)/fac)


def _ray_events(case, model, window, origin, basis):
    start = origin + basis[:, 0]*case.thickness_m/1000.
    target = start + basis[:, 0]*case.extension_m/1000.
    bins = window["indices"]
    selected = [np.flatnonzero(np.all(bins == pair, axis=1))[0]
                for pair in ((0, 0), (1, 0), (-1, 0))]
    events, arrays = [], {}
    for i in selected:
        for port in window["slabs"][i].right_ports.forward:
            mode_model = _model_for_branch(model, port.label)
            omega = 2*np.pi*window["right_medium"].frequency_hz
            k0 = omega/c
            k_local = port.k_ecef_rad_km/1000.
            epsilon = window["right_medium"].epsilon()
            maxwell = np.outer(k_local, k_local)-np.dot(k_local, k_local)*np.eye(3)+k0*k0*epsilon
            eigen_residual = float(np.linalg.norm(maxwell @ port.electric_ecef)
                                   /(k0*k0*np.linalg.norm(port.electric_ecef)))
            expected_h = np.cross(k_local, port.electric_ecef)/(omega*mu_0)
            magnetic_residual = float(np.linalg.norm(expected_h-port.magnetic_ecef)
                                      /np.linalg.norm(port.magnetic_ecef))
            port_power = float(.5*np.real(np.cross(port.electric_suv,
                                                   np.conj(port.magnetic_suv))[0]))
            n2 = mode_model.n2_raw(start, port.k_ecef_rad_km, t=case.medium_time_s)
            exit_dispersion = float(abs(np.dot(port.k_ecef_rad_km, port.k_ecef_rad_km)
                                        /mode_model.k0**2-n2))
            velocity = group_velocity_ah3d_ecef(np.r_[start, port.k_ecef_rad_km, 0.], mode_model, t=case.medium_time_s)
            cosine = float(np.dot(velocity, basis[:, 0])/np.linalg.norm(velocity))
            if cosine <= 0:
                raise ValueError("selected AH exit port does not carry outward power")
            ray = trace_to_plane(mode_model, start, port.k_ecef_rad_km, target, basis[:, 0],
                                 max_path_km=max(.7, .5/cosine), direction=1,
                                 medium_time_s=case.medium_time_s, max_step_km=.03)
            if ray["termination_status"] != "receiver_plane_crossed":
                raise ValueError("selected AH ray failed to reach receiver plane")
            endpoint = ray["endpoint_ecef_km"]
            uv = 1000*basis[:, 1:].T @ (endpoint-target)
            excess = np.maximum(np.abs(uv)-np.asarray(case.aperture_halfwidth_m), 0.)
            endpoint_k = ray["endpoint_k_ecef_rad_km"]
            endpoint_velocity = group_velocity_ah3d_ecef(
                np.r_[endpoint, endpoint_k, ray["group_time_s"][-1]], mode_model, t=case.medium_time_s)
            lat, lon, _ = mode_model.coordinates_from_ecef(endpoint)
            enu = enu_basis(lat, lon, case.earth_radius_km)
            def direction_angles(vector):
                east, north, up = enu.T @ vector
                return {"azimuth_deg_clockwise_from_north": float(np.degrees(np.arctan2(east, north)) % 360),
                        "elevation_deg_above_horizon": float(np.degrees(np.arctan2(up, np.hypot(east, north))))}
            key = f"bin{bins[i,0]}_{bins[i,1]}_{port.label}"
            arrays[f"ah_{key}_exit_electric_ecef"] = port.electric_ecef
            arrays[f"ah_{key}_exit_magnetic_ecef"] = port.magnetic_ecef
            arrays[f"ah_{key}_exit_wavevector_ecef_rad_km"] = port.k_ecef_rad_km
            for field in ("trajectory_ecef_km", "wavevector_ecef_rad_km", "group_time_s", "action_rad", "path_km"):
                arrays[f"ah_{key}_{field}"] = ray[field]
            events.append({"key": key, "branch": port.label, "bin": bins[i].tolist(),
                           "normal_group_direction_cosine": cosine,
                           "plane_error_m": float(1000*np.dot(endpoint-target, basis[:, 0])),
                           "uv_m": uv.tolist(), "within_rectangular_aperture": bool(np.all(excess == 0)),
                           "aperture_excess_m": float(np.linalg.norm(excess)),
                           "action_rad": float(ray["action_rad"][-1]),
                           "group_delay_s": float(ray["group_time_s"][-1]),
                           "delay_and_action_scope": "AH exit plane to local receiver plane only",
                           "frequency_hz": float(model.freq_MHz * 1e6),
                           "exit_dispersion_residual": exit_dispersion,
                           "exit_eigenstate_residual": eigen_residual,
                           "exit_magnetic_residual": magnetic_residual,
                           "exit_normal_port_power_W": port_power,
                           "direction_convention": "propagation direction, not reverse line of sight",
                           "k_direction_enu": direction_angles(endpoint_k),
                           "group_direction_enu": direction_angles(endpoint_velocity),
                           "endpoint_group_velocity_ecef": endpoint_velocity.tolist(),
                           "max_dispersion_residual": float(ray["max_normalized_dispersion_residual"]),
                           "endpoint_ecef_km": endpoint.tolist(),
                           "endpoint_k_ecef_rad_km": endpoint_k.tolist()})
    return events, arrays


def _run_level(case, model, background, total, branch, ray, basis, carrier, level):
    name, periods, n, m, win_layers, ext_layers = level
    origin = ray["endpoint_ecef_km"]
    modes = np.arange(-(n//2), n//2+1)
    bins = np.array([(i, j) for i in modes for j in modes])
    matrices = {"bg": None, "total": None}
    all_points, all_bg, all_delta = [], [], []
    prev, win_exit, first, last = None, None, None, None
    port_error = 0.
    slices = [(i*case.thickness_m/win_layers, case.thickness_m/win_layers, True)
              for i in range(win_layers)] + [
              (case.thickness_m+i*case.extension_m/ext_layers, case.extension_m/ext_layers, False)
              for i in range(ext_layers)]
    for distance, thickness, perturbed in slices:
        start = origin + basis[:, 0]*distance/1000.
        center = start + basis[:, 0]*thickness/2000.
        layer = MediumSnapshot.from_ah_model(model, center, case.medium_time_s)
        window = prepare_windows(model, layer, start, basis, thickness, periods, bins,
                                 case.medium_time_s, carrier_kuv_rad_m=carrier, allow_ne_gradient=True)
        if first is None:
            first = window
        if prev is not None:
            port_error = max(port_error, _port_match(prev, window))
            if port_error > 1e-8:
                raise ValueError("adjacent full-wave slices have incompatible ports")
        points, bg, delta = _sample_slice(case, background, total, origin, basis, periods, m,
                                           distance+thickness/2, perturbed)
        s_bg = solve_galerkin_slab(window, layer, bg)
        s_total = solve_galerkin_slab(window, layer, bg+delta) if perturbed else s_bg
        for key, value in (("bg", s_bg), ("total", s_total)):
            matrices[key] = value if matrices[key] is None else _redheffer(matrices[key], value)
        all_points.append(points)
        all_bg.append(bg)
        all_delta.append(delta)
        if perturbed:
            win_exit = window
        prev = last = window
    count = n*n
    source = np.zeros(4*count, complex)
    input_port = first["slabs"][count//2].left_ports.forward
    pol = next(j for j, port in enumerate(input_port) if port.label == branch)
    source[2*(count//2)+pol] = np.sqrt(np.prod(periods)/case.reference_area_m2)
    vectors, coverage, templates, template_info = _templates(case, last, branch)
    output = {key: s @ source for key, s in matrices.items()}
    output["delta"] = output["total"]-output["bg"]
    amplitudes = {key: value[2*count:] for key, value in output.items()}
    H = {key: {which: complex(vector @ amplitudes[key]) for which, vector in vectors.items()}
         for key in amplitudes}
    rx_power = {}
    for which in vectors:
        hb, ht, hd = (H[key][which] for key in ("bg", "total", "delta"))
        rx_power[which] = {"bg": abs(hb)**2, "total": abs(ht)**2, "delta": abs(hd)**2,
                           "cross": float(2*np.real(np.conj(hb)*hd)),
                           "identity_residual": float(abs(abs(ht)**2-abs(hb)**2-abs(hd)**2-2*np.real(np.conj(hb)*hd)))}
    total_power = float(np.vdot(output["total"], output["total"]).real)
    input_power = float(np.vdot(source, source).real)
    _, checks = _port_checks(model, ray, basis, first)
    arrays = {"positions_ecef_km": np.array(all_points), "ne_bg_m3": np.array(all_bg),
              "ne_delta_m3": np.array(all_delta), "indices": bins, "source": source,
              "S_bg": matrices["bg"], "S_total": matrices["total"],
              "output_bg": output["bg"], "output_total": output["total"],
              "output_delta": output["delta"], "basis_suv_ecef": basis,
              "carrier_kuv_rad_m": carrier, **{f"template_{k}": v for k, v in templates.items()},
              **{f"template_coeff_{k}": v for k, v in vectors.items()}}
    for key in amplitudes:
        arrays[f"receiver_E_{key}"], arrays[f"receiver_H_{key}"] = _field(
            last, amplitudes[key], templates["u_m"], templates["v_m"])
    return {"name": name, "periods_m": periods, "N": n, "M": m,
            "material_step_m": [periods[0]/m, periods[1]/m],
            "window_slices": win_layers, "extension_slices": ext_layers,
            "input_power_W": input_power, "input_power_density_W_m2": input_power/np.prod(periods),
            "outgoing_power_W": total_power, "power_closure_relative": abs(total_power-input_power)/input_power,
            "port_match_error": port_error, "port_checks": checks, "coverage": coverage,
            "template": template_info, "H": {k: {a: [v.real, v.imag] for a, v in q.items()} for k, q in H.items()},
            "receiver_power_W": rx_power}, arrays, win_exit


def _comparison(a, b):
    result = {}
    for template in ("central", "side"):
        for label in ("total", "delta"):
            av = complex(*a["H"][label][template]); bv = complex(*b["H"][label][template])
            absolute = abs(av-bv)
            relative = absolute / max(abs(bv), 1e-30)
            low = label == "delta" and abs(bv)**2 < 1e-8
            passed = absolute <= 5e-6 if low else relative <= .05
            result[f"{template}_{label}"] = {"absolute": float(absolute), "relative": float(relative),
                    "reference_power_W": float(abs(bv)**2), "criterion": "absolute_5e-6" if low else "relative_5_percent",
                    "pass": bool(passed)}
    return result


COMPARISON_PAIRS = {
    "small_N": ("small_n9_m25_w4_e4", "small_n11_m25_w4_e4"),
    "small_M": ("small_n9_m21_w4_e4", "small_n9_m25_w4_e4"),
    "small_window_layers": ("small_n9_m21_w4_e4", "small_n9_m21_w8_e4"),
    "small_extension_layers": ("small_n9_m21_w4_e2", "small_n9_m21_w4_e4"),
    "large_N_13_15": ("large_n13_m35_w4_e4", "large_n15_m35_w4_e4"),
    "large_N_15_17": ("large_n15_m35_w4_e4", "large_n17_m35_w4_e4"),
    "large_M_13": ("large_n13_m27_w4_e4", "large_n13_m35_w4_e4"),
    "large_M_17": ("large_n17_m35_w4_e4", "large_n17_m43_w4_e4"),
    "large_window_layers": ("large_n13_m35_w4_e4", "large_n13_m35_w8_e4"),
    "large_extension_layers": ("large_n13_m35_w4_e2", "large_n13_m35_w4_e4"),
    "cell_matched_cutoff": ("small_n9_m21_w4_e4", "large_n17_m35_w4_e4"),
}


def _all_comparisons(records):
    return {key: _comparison(records[left], records[right])
            for key, (left, right) in COMPARISON_PAIRS.items()}


def _controls(records, events):
    return {
        "power_closure": all(r["power_closure_relative"] < 1e-8 for r in records.values()),
        "adjacent_ports": all(r["port_match_error"] < 1e-8 for r in records.values()),
        "receiver_power_identity": all(p["identity_residual"] < 1e-10
            for r in records.values() for p in r["receiver_power_W"].values()),
        "plane_geometry": all(abs(e["plane_error_m"]) < 1e-3 and e["normal_group_direction_cosine"] > 0
                              and e["max_dispersion_residual"] < 1e-8 for e in events),
        "exit_eigenstates": all(e["exit_dispersion_residual"] < 1e-8
                                and e["exit_eigenstate_residual"] < 1e-8
                                and e["exit_magnetic_residual"] < 1e-8
                                and abs(e["exit_normal_port_power_W"]-1.) < 1e-8 for e in events),
        "port_dispersion": all(p["dispersion"] < 1e-8 and p["incoming_k_error"] < 1e-8
                               for r in records.values() for p in r["port_checks"]),
    }


def _write_manifest(summary):
    manifest = {
        "format": summary["format"], "case": summary["case"],
        "background_tid": summary["background_tid"], "spread_f": summary["spread_f"],
        "incident_reference": "../parameterized_incident/observables.npz with scientific case checked against its manifest",
        "sampling": "centered physical midpoint grids; full Bloch carrier retained once",
        "source": summary["reference"], "template_projection": summary["template_projection_weight_definition"],
        "scattering": "Maxwell transverse Galerkin; complete two-sided per-layer S matrices composed with Redheffer product",
        "field_coordinates": summary["receiver_field_coordinates"],
        "field_convention": summary["field_convention"],
        "AH_scope": summary["AH_scope"],
        "stored_level_arrays": ["positions_ecef_km", "ne_bg_m3", "ne_delta_m3", "indices", "source",
                                "S_bg", "S_total", "output_bg", "output_total", "output_delta",
                                "basis_suv_ecef", "carrier_kuv_rad_m", "template_*", "receiver_E_*", "receiver_H_*"],
        "level_files": {b: [f"{b.lower()}_{name}.npz" for name in values["levels"]]
                        for b, values in summary["branches"].items()},
        "geometry_files": ["o_ah_geometry.npz", "x_ah_geometry.npz"],
        "summary_file": "summary.json",
    }
    (OUT/"manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")


def run_parameterized_receiver(case=None):
    case = ParameterizedReceiverCase() if case is None else case
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    background, total, _, _, tid, spread = _providers(case)
    records, checks = {}, {}
    for branch in ("O", "X"):
        model = _model(case, background, branch)
        ray, basis, velocity, carrier, incident_check = _incident(case, model, branch)
        branch_records = {}
        for level in case.levels:
            print(f"{branch} {level[0]} starting", flush=True)
            result, arrays, win_exit = _run_level(case, model, background, total, branch, ray, basis, carrier, level)
            np.savez_compressed(OUT/f"{branch.lower()}_{level[0]}.npz", **arrays)
            branch_records[level[0]] = result
            if level[0] == "small_n9_m21_w4_e4":
                events, ray_arrays = _ray_events(case, model, win_exit, ray["endpoint_ecef_km"], basis)
                np.savez_compressed(OUT/f"{branch.lower()}_ah_geometry.npz", **ray_arrays)
            print(f"{branch} {level[0]} complete: power error {result['power_closure_relative']:.3g}", flush=True)
        comparisons = _all_comparisons(branch_records)
        controls = _controls(branch_records, events)
        records[branch] = {"incident_check": incident_check, "ray_basis_suv_ecef": basis.tolist(),
                           "incident_group_velocity_ecef": velocity.tolist(), "levels": branch_records,
                           "comparisons": comparisons, "controls": controls, "ah_exit_events": events}
        checks[branch] = (all(x["pass"] for comp in comparisons.values() for x in comp.values())
                          and all(controls.values()))
    summary = {"format": "s4l_parameterized_receiver_v1", "case": asdict(case),
               "background_tid": tid, "spread_f": spread,
               "normal_envelope": "C-infinity bump, center=30 m, halfwidth=30 m",
               "transverse_envelope": "product of C-infinity bumps, physical halfwidths in case",
               "field_convention": "exp(+i*k.r-i*omega*t)",
               "receiver_field_coordinates": "electric and magnetic arrays use the saved right-handed s/u/v basis in ECEF",
               "reference": "1 W on 300000 m2; large cell receives 4 W at the same power density",
               "H_definition": "complex finite-aperture power overlap for the fixed reference illumination",
               "template_projection_weight_definition": "coverage=sum(abs(q)**2) on retained forward power-normalized ports; the aperture test template is not necessarily a complete one-way Maxwell field, so this is not a general energy-coverage fraction",
               "AH_scope": "independent actual Ne geometry and action only; full-wave supplies complex receiver fields",
               "branches": records, "comparison_pass": checks, "elapsed_s": time.perf_counter()-started}
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_manifest(summary)
    print("comparison pass:", checks, flush=True)
    return all(checks.values())


def append_matched_cutoff_reference():
    """Complete an existing 4-layer run without repeating its finished solves.

    Reference checkpoints contain physical case metadata and are usable only
    when the case and level match.  Geometry is recalculated from the actual
    physical exit plane with the current E/H diagnostics.
    """
    started = time.perf_counter()
    case = ParameterizedReceiverCase()
    summary = json.loads((OUT/"summary.json").read_text(encoding="utf-8"))
    current_case = json.loads(json.dumps(asdict(case)))
    previous_case = summary["case"]
    if any(previous_case.get(k) != v for k, v in current_case.items() if k != "levels"):
        raise ValueError("existing receiver result does not match physical case")
    background, total, *_ = _providers(case)
    checks = {}
    for branch in ("O", "X"):
        model = _model(case, background, branch)
        ray, basis, _, carrier, _ = _incident(case, model, branch)
        result_group = summary["branches"][branch]
        records = result_group["levels"]
        for level in case.levels[-2:]:
            name = level[0]
            checkpoint = OUT/f"{branch.lower()}_{name}.json"
            data_path = OUT/f"{branch.lower()}_{name}.npz"
            result = None
            if checkpoint.exists() and data_path.exists():
                cache = json.loads(checkpoint.read_text(encoding="utf-8"))
                if (cache.get("format") == "s4l_matched_reference_v1"
                        and cache.get("case") == current_case and cache.get("branch") == branch
                        and cache.get("level") == json.loads(json.dumps(level))):
                    with np.load(data_path) as data:
                        if all(key in data for key in ("S_bg", "S_total", "source", "ne_bg_m3", "receiver_E_delta")):
                            result = cache["result"]
            if result is None:
                print(f"{branch} {name} starting", flush=True)
                result, arrays, _ = _run_level(case, model, background, total, branch,
                                                ray, basis, carrier, level)
                np.savez_compressed(data_path, **arrays)
                checkpoint.write_text(json.dumps({"format": "s4l_matched_reference_v1",
                    "case": current_case, "branch": branch, "level": level, "result": result},
                    indent=2), encoding="utf-8")
                print(f"{branch} {name} complete: power error {result['power_closure_relative']:.3g}", flush=True)
            else:
                print(f"{branch} {name} reused completed physical reference", flush=True)
            records[name] = result
        # A 1 m last sublayer gives exactly the same physical exit port; no
        # previous full-wave matrices or receiver amplitudes are recomputed.
        origin = ray["endpoint_ecef_km"]
        start = origin+basis[:, 0]*(case.thickness_m-1.)/1000.
        layer = MediumSnapshot.from_ah_model(model, start+basis[:, 0]*.0005, case.medium_time_s)
        ids = np.array([(i, j) for i in range(-1, 2) for j in range(-1, 2)])
        exit_window = prepare_windows(model, layer, start, basis, 1., case.periods_m, ids,
                                      case.medium_time_s, carrier_kuv_rad_m=carrier, allow_ne_gradient=True)
        events, ray_arrays = _ray_events(case, model, exit_window, origin, basis)
        np.savez_compressed(OUT/f"{branch.lower()}_ah_geometry.npz", **ray_arrays)
        result_group["ah_exit_events"] = events
        result_group["comparisons"] = _all_comparisons(records)
        result_group["controls"] = _controls(records, events)
        checks[branch] = (all(x["pass"] for comp in result_group["comparisons"].values() for x in comp.values())
                          and all(result_group["controls"].values()))
    summary["case"] = current_case
    summary["comparison_pass"] = checks
    summary["receiver_field_coordinates"] = "electric and magnetic arrays use the saved right-handed s/u/v basis in ECEF"
    summary["template_projection_weight_definition"] = (
        "coverage=sum(abs(q)**2) on retained forward power-normalized ports; "
        "the aperture test template is not necessarily a complete one-way Maxwell field, "
        "so this is not a general energy-coverage fraction")
    summary["matched_reference_append_s"] = time.perf_counter()-started
    summary["reference_append"] = "N=17 M=35/43 added without repeating original solved levels; AH exit E/H diagnostics refreshed"
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    _write_manifest(summary)
    print("comparison pass:", checks, flush=True)
    return all(checks.values())
