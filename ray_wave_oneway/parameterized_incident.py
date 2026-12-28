"""AH incidence and local vector scattering in a parameterized 3-D medium.

The result is normalized to incident local port power.  This module does not
reconnect the scattered field to a ground receiver or calculate a P-D product.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
from scipy.constants import c, mu_0

from models.geomagnetic_field_3d import ConstantGeomagneticField3D
from models.ne_provider_geocentric import (ChapmanGeocentricNeProvider3D,
    GeocentricNeProvider3D, GeocentricParameterizedIonosphere3DProvider)
from models.ray_tracer_ah_3d_ecef import (RefractiveIndexAH3DECEF,
    group_velocity_ah3d_ecef, launch_state_ah3d_ecef)
from .ah_adapter import trace_to_plane
from .config import ONEWAY_AH_FD_SETTINGS
from .local_wave import MediumSnapshot
from .nonlinear_background import _redheffer
from .parameterized_incident_config import ParameterizedIncidentCase
from .periodic import solve_periodic_slab
from .propagation import prepare_windows

OUT = Path(__file__).resolve().parents[1] / "output2" / "ray_wave_oneway" / "s4" / "parameterized_incident"
FORMAT = "s4k_parameterized_ah_incident_v1"


class _ReferenceColumn(GeocentricNeProvider3D):
    """Control with the same vertical profile, but no horizontal variation."""
    def __init__(self, source, lat, lon, radius):
        self.source, self.lat, self.lon, self.earth_radius_km = source, lat, lon, radius

    def get_Ne_geocentric(self, lat_deg, lon_deg, height_km, t=0.0):
        return self.source.get_Ne_geocentric(self.lat, self.lon, height_km, t=t)

    def get_metadata(self):
        return {**super().get_metadata(), "earth_radius_km": self.earth_radius_km,
                "control": "same_vertical_profile_at_tx_column"}


def _providers(case):
    base = ChapmanGeocentricNeProvider3D(case.earth_radius_km, foF2_MHz=case.fof2_mhz,
                                        hmF2_km=case.hmf2_km, ymF2_km=case.ymf2_km)
    smooth = {"enable": True, "n_components": 1, "amplitude_list": [.20],
              "az_deg_list": [45.0], "period_s_list": [2400.0],
              "lambda_h_km_list": [180.0], "phase_rad_list": [1.0],
              "z0_km": 230.0, "sigma_z_km": 80.0, "link_bearing_deg": 0.0}
    spread = {"enable": True, "n_modes": 12, "L0_km": 3.0, "l0_m": 600.0,
              "anisotropy_ratio": 5.0, "delta_Ne_rel_rms": .05,
              "h_screen_km": 230.0, "sigma_z_km": 20.0, "drift_x_kms": .1}
    common = dict(tx_lat_deg=case.tx_lat_deg, tx_lon_deg=case.tx_lon_deg,
                  link_bearing_deg=case.bearing_deg, earth_radius_km=case.earth_radius_km,
                  tid_params=smooth, geomag={"dip_deg": case.dip_deg, "decl_deg": 0.0,
                                            "link_bearing_deg": case.bearing_deg}, seed=case.seed)
    background = GeocentricParameterizedIonosphere3DProvider(base, **common)
    total = GeocentricParameterizedIonosphere3DProvider(base, spreadf_params=spread, **common)
    zero = GeocentricParameterizedIonosphere3DProvider(base, **common)
    return background, total, zero, _ReferenceColumn(background, case.tx_lat_deg,
                                                     case.tx_lon_deg, case.earth_radius_km), smooth, spread


def _model(case, provider, branch):
    # This frozen example is at (lat, lon) = (0, 0), bearing north.
    dip = np.radians(case.dip_deg)
    field = case.magnetic_field_t * np.array([-np.sin(dip), 0., np.cos(dip)])
    return RefractiveIndexAH3DECEF(provider, earth_radius_km=case.earth_radius_km,
        freq_MHz=case.frequency_mhz, wave_mode=branch,
        geomagnetic_provider=ConstantGeomagneticField3D(field), integration_profile="L2",
        **ONEWAY_AH_FD_SETTINGS)


def _trace(case, model):
    state = launch_state_ah3d_ecef(model, tx_lat_deg=case.tx_lat_deg,
        tx_lon_deg=case.tx_lon_deg, tx_height_km=0., elevation_deg=case.elevation_deg,
        bearing_deg=case.bearing_deg, medium_time_s=case.medium_time_s)
    # The plane is an explicit ECEF plane, not an isosurface of height.
    plane = np.array([case.earth_radius_km + case.plane_x_height_km, 0., 0.])
    ray = trace_to_plane(model, state[:3], state[3:6], plane, [1., 0., 0.],
        max_path_km=case.max_path_km, direction=1, medium_time_s=case.medium_time_s,
        max_step_km=case.max_step_km)
    if ray["termination_status"] != "receiver_plane_crossed":
        raise RuntimeError("AH ray did not reach the prescribed interaction plane")
    return ray


def _frame(model, ray, t):
    position, k = ray["endpoint_ecef_km"], ray["endpoint_k_ecef_rad_km"]
    velocity = group_velocity_ah3d_ecef(np.r_[position, k, ray["group_time_s"][-1]], model, t=t)
    s = velocity / np.linalg.norm(velocity)
    field = model.geomagnetic_provider.get_B_ecef_T(position, t=t)
    v = field - np.dot(field, s) * s
    if np.linalg.norm(v) < 1e-12 * max(np.linalg.norm(field), 1e-30):
        axis = np.eye(3)[np.argmin(np.abs(s))]
        v = axis - np.dot(axis, s) * s
    v = v / np.linalg.norm(v)
    u = np.cross(v, s)
    basis = np.column_stack((s, u, v))
    return basis, velocity, basis[:, 1:].T @ k / 1000.0


def _grid(case, position, basis, size):
    periods = np.asarray(case.periods_m)
    return np.array([[position + (i * periods[0] * basis[:, 1] +
                                 j * periods[1] * basis[:, 2]) / (1000. * size)
                      for j in range(size)] for i in range(size)])


def _sample(provider, points, case):
    return np.array([[provider.get_Ne_ecef(p, case.earth_radius_km, t=case.medium_time_s)
                      for p in row] for row in points])


def _port_match(previous, current):
    errors = []
    for left, right in zip(previous["slabs"], current["slabs"]):
        for a, b in zip(left.right_ports.forward + left.right_ports.backward,
                        right.left_ports.forward + right.left_ports.backward):
            errors.append(np.linalg.norm(a.state-b.state) / max(np.linalg.norm(a.state), 1e-30))
            errors.append(np.linalg.norm(a.k_ecef_rad_km-b.k_ecef_rad_km) /
                          max(np.linalg.norm(a.k_ecef_rad_km), 1e-30))
    return max(errors, default=0.)


def _window_solve(case, model, background, total, position, basis, carrier, size, slices):
    periods = np.asarray(case.periods_m)
    half = size // 2
    indices = np.array([(i, j) for i in range(-half, half+1) for j in range(-half, half+1)])
    matrices = {"bg": None, "total": None}
    windows, points_all, bg_all, total_all = [], [], [], []
    internal_port_error = 0.
    for part in range(slices):
        thickness = case.thickness_m / slices
        start = position + basis[:, 0] * (part * thickness / 1000.)
        center = start + basis[:, 0] * (thickness / 2000.)
        layer = MediumSnapshot.from_ah_model(model, center, case.medium_time_s)
        window = prepare_windows(model, layer, start, basis, thickness, periods, indices,
            case.medium_time_s, carrier_kuv_rad_m=carrier, allow_ne_gradient=True)
        if windows:
            internal_port_error = max(internal_port_error, _port_match(windows[-1], window))
            if internal_port_error > 1e-8:
                raise ValueError("adjacent layers do not share the same physical ports")
        points = _grid(case, center, basis, size)
        densities = {"bg": _sample(background, points, case), "total": _sample(total, points, case)}
        for name in matrices:
            current = solve_periodic_slab(window, layer, densities[name], background_ne_m3=layer.Ne_m3).S
            matrices[name] = current if matrices[name] is None else _redheffer(matrices[name], current)
        windows.append(window)
        points_all.append(points)
        bg_all.append(densities["bg"])
        total_all.append(densities["total"])
    matrices["delta"] = matrices["total"] - matrices["bg"]
    return matrices, windows, np.array(points_all), np.array(bg_all), np.array(total_all), internal_port_error


def _indices(size, shared_size):
    h = size // 2
    pairs = [(i, j) for i in range(-h, h+1) for j in range(-h, h+1)]
    common = [(i, j) for i in range(-(shared_size//2), shared_size//2+1)
              for j in range(-(shared_size//2), shared_size//2+1)]
    return np.array([2*size*size*side + 2*pairs.index(pair) + pol
                     for side in range(2) for pair in common for pol in range(2)])


def _source_column(size, branch):
    return 2 * (size*size//2) + (0 if branch == "O" else 1)


def _relative(a, b):
    return float(np.linalg.norm(a-b) / max(np.linalg.norm(b), 1e-30))


def _comparison(coarse, fine, coarse_size, fine_size, branch):
    shared = min(coarse_size, fine_size)
    a = coarse[_indices(coarse_size, shared), _source_column(coarse_size, branch)]
    b = fine[_indices(fine_size, shared), _source_column(fine_size, branch)]
    pa, pb = float(np.vdot(a, a).real), float(np.vdot(b, b).real)
    mask = np.ones(len(a), dtype=bool)
    center = shared*shared//2
    for side in range(2):
        start = 2*shared*shared*side + 2*center
        mask[start:start+2] = False
    side_a, side_b = a[mask], b[mask]
    side_pa, side_pb = float(np.vdot(side_a, side_a).real), float(np.vdot(side_b, side_b).real)
    full_powers = []
    for matrix, size in ((coarse, coarse_size), (fine, fine_size)):
        value = matrix[:, _source_column(size, branch)]
        full_mask = np.ones(len(value), dtype=bool)
        for side in range(2):
            start = 2*size*size*side + 2*(size*size//2)
            full_mask[start:start+2] = False
        full_powers.append(float(np.vdot(value[full_mask], value[full_mask]).real))
    fine_full = fine[:, _source_column(fine_size, branch)]
    embedded = np.zeros_like(fine_full)
    embedded[_indices(fine_size, shared)] = coarse[_indices(coarse_size, shared), _source_column(coarse_size, branch)]
    tail_mask = np.ones(len(fine_full), dtype=bool)
    tail_mask[_indices(fine_size, shared)] = False
    tail_power = float(np.vdot(fine_full[tail_mask], fine_full[tail_mask]).real)
    return {"complex_relative": _relative(a, b),
            "delta_power_relative": abs(pa-pb)/max(pb, 1e-30),
            "coarse_delta_power": pa, "fine_delta_power": pb,
            "sideband_complex_relative": _relative(side_a, side_b),
            "sideband_power_relative": abs(side_pa-side_pb)/max(side_pb, 1e-30),
            "coarse_sideband_power": side_pa, "fine_sideband_power": side_pb,
            "coarse_full_sideband_power": full_powers[0],
            "fine_full_sideband_power": full_powers[1],
            "full_sideband_power_relative": abs(full_powers[0]-full_powers[1])/max(full_powers[1], 1e-30),
            "full_zero_embedded_complex_relative": _relative(embedded, fine_full),
            "fine_tail_power": tail_power,
            "fine_tail_fraction_of_sideband_power": tail_power/max(full_powers[1], 1e-30)}


def _port_checks(model, ray, basis, window):
    ports = window["slabs"][len(window["slabs"])//2].left_ports.forward
    medium = window["left_medium"]
    epsilon = medium.epsilon()
    k0 = 2*np.pi*medium.frequency_hz/c
    records, checks = [], []
    for port in ports:
        k = port.k_ecef_rad_km / 1000.
        electric, magnetic = port.electric_ecef, port.magnetic_ecef
        operator = np.outer(k, k) - np.dot(k, k)*np.eye(3) + k0*k0*epsilon
        _, _, vh = np.linalg.svd(operator)
        eig = vh[-1].conj()
        overlap = abs(np.vdot(eig, electric)) / (np.linalg.norm(eig)*np.linalg.norm(electric))
        h_error = _relative(magnetic, np.cross(k, electric)/(2*np.pi*medium.frequency_hz*mu_0))
        branch_model = _model_for_branch(model, port.label)
        n2 = branch_model.n2_raw(ray["endpoint_ecef_km"], port.k_ecef_rad_km, t=medium.time_s)
        dispersion = abs(np.dot(port.k_ecef_rad_km, port.k_ecef_rad_km)/branch_model.k0**2 - n2)
        incoming_error = (_relative(port.k_ecef_rad_km, ray["endpoint_k_ecef_rad_km"])
                          if port.label == model.wave_mode else 0.)
        records.append((port.label, port.electric_ecef, port.magnetic_ecef,
                        port.k_ecef_rad_km, port.power_W))
        checks.append({"branch": port.label, "dispersion": float(dispersion),
                       "polarization_error": float(max(0., 1.-overlap)),
                       "magnetic_error": h_error, "power_W": float(port.power_W),
                       "incoming_k_error": incoming_error})
    return records, checks


def _model_for_branch(model, branch):
    return RefractiveIndexAH3DECEF(model.provider, earth_radius_km=model.earth_radius_km,
        freq_MHz=model.freq_MHz, wave_mode=branch, geomagnetic_provider=model.geomagnetic_provider,
        coordinate_model=model.coordinate_model, collision_s=model.collision_s,
        plasma_coefficient=model.plasma_coefficient, integration_profile="L2", **ONEWAY_AH_FD_SETTINGS)


def _face_diagnostics(case, provider, position, basis, size=5, total_provider=None):
    center = float(provider.get_Ne_ecef(position, case.earth_radius_km, t=case.medium_time_s))
    values = _sample(provider, _grid(case, position, basis, size), case)
    u, v = basis[:, 1], basis[:, 2]
    lu, lv = case.periods_m
    seam, perturbation_seam = [], []
    for axis in (0, 1):
        differences, perturbation_differences = [], []
        for q in np.linspace(0., 1., size):
            offset = q * (lv*v if axis == 0 else lu*u)
            delta = lu*u if axis == 0 else lv*v
            point_a, point_b = position + (offset+delta)/1000., position + offset/1000.
            a = provider.get_Ne_ecef(point_a, case.earth_radius_km, t=case.medium_time_s)
            b = provider.get_Ne_ecef(point_b, case.earth_radius_km, t=case.medium_time_s)
            differences.append(abs(a-b)/max(abs(center), 1e-30))
            if total_provider is not None:
                ta = total_provider.get_Ne_ecef(point_a, case.earth_radius_km, t=case.medium_time_s)
                tb = total_provider.get_Ne_ecef(point_b, case.earth_radius_km, t=case.medium_time_s)
                perturbation_differences.append(abs((ta-a)-(tb-b))/max(abs(center), 1e-30))
        seam.append(max(differences))
        if perturbation_differences:
            perturbation_seam.append(max(perturbation_differences))
    result = {"relative_max_from_origin": float(np.max(abs(values-center))/max(abs(center), 1e-30)),
              "relative_opposite_edge_jump_u": float(seam[0]),
              "relative_opposite_edge_jump_v": float(seam[1])}
    if perturbation_seam:
        result.update({"perturbation_edge_jump_u_per_origin_background": float(perturbation_seam[0]),
                       "perturbation_edge_jump_v_per_origin_background": float(perturbation_seam[1])})
    return result


def _metric(value, limit):
    value = float(value)
    return {"value": value, "limit": limit, "pass": bool(np.isfinite(value) and value <= limit)}


def _minimum(value, limit):
    value = float(value)
    return {"value": value, "minimum": limit, "pass": bool(np.isfinite(value) and value >= limit)}


def run_parameterized_incident(case=None):
    case = ParameterizedIncidentCase() if case is None else case
    # The field construction and plane below use this exact spherical geometry.
    if (case.tx_lat_deg, case.tx_lon_deg, case.bearing_deg) != (0., 0., 0.):
        raise ValueError("this frozen S4k example requires equatorial TX and north bearing")
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    bg, total, zero, column, smooth, spread = _providers(case)
    arrays, branches, metrics = {}, {}, {}
    reference_ray = _trace(case, _model(case, column, "O"))
    for branch in ("O", "X"):
        model = _model(case, bg, branch)
        ray = _trace(case, model)
        basis, velocity, carrier = _frame(model, ray, case.medium_time_s)
        position = ray["endpoint_ecef_km"]
        prefix = branch.lower()
        for name in ("path_km", "trajectory_ecef_km", "wavevector_ecef_rad_km", "group_time_s", "action_rad"):
            arrays[f"{prefix}_ray_{name}"] = ray[name]
        arrays[f"{prefix}_basis_suv_ecef"] = basis
        arrays[f"{prefix}_carrier_kuv_rad_m"] = carrier
        arrays[f"{prefix}_group_velocity_ecef"] = velocity
        matrices, windows_by_level, densities_by_level = {}, {}, {}
        port_error = 0.
        for size, layers in ((3, 1), (3, 2), (3, 4), (5, 4), (7, 4)):
            key = f"grid{size}_layers{layers}"
            result, windows, points, ne_bg, ne_total, error = _window_solve(
                case, model, bg, total, position, basis, carrier, size, layers)
            matrices[key], windows_by_level[key] = result, windows
            densities_by_level[key] = (points, ne_bg, ne_total)
            port_error = max(port_error, error)
            for name in ("bg", "total", "delta"):
                arrays[f"{prefix}_{key}_S_{name}"] = result[name]
            arrays[f"{prefix}_{key}_positions_ecef_km"] = points
            arrays[f"{prefix}_{key}_ne_bg_m3"] = ne_bg
            arrays[f"{prefix}_{key}_ne_total_m3"] = ne_total
        first = windows_by_level["grid3_layers1"][0]
        records, checks = _port_checks(model, ray, basis, first)
        arrays[f"{prefix}_port_E_ecef"] = np.array([r[1] for r in records])
        arrays[f"{prefix}_port_H_ecef"] = np.array([r[2] for r in records])
        area = float(np.prod(case.periods_m))
        arrays[f"{prefix}_port_physical_E_ecef"] = arrays[f"{prefix}_port_E_ecef"] / np.sqrt(area)
        arrays[f"{prefix}_port_physical_H_ecef"] = arrays[f"{prefix}_port_H_ecef"] / np.sqrt(area)
        arrays[f"{prefix}_port_k_ecef_rad_km"] = np.array([r[3] for r in records])
        arrays[f"{prefix}_port_power_W"] = np.array([r[4] for r in records])
        arrays[f"{prefix}_port_labels"] = np.array([r[0] for r in records])
        arrays[f"{prefix}_port_ne_m3"] = np.array(first["left_medium"].Ne_m3)
        arrays[f"{prefix}_port_B_ecef_T"] = first["left_medium"].B_ecef_T
        for size in (3, 5, 7):
            excitation = np.zeros(4*size*size, dtype=complex)
            excitation[_source_column(size, branch)] = 1.
            arrays[f"{prefix}_grid{size}_incident"] = excitation
        for name in ("bg", "total", "delta"):
            arrays[f"{prefix}_grid7_layers4_out_{name}"] = (
                matrices["grid7_layers4"][name] @ arrays[f"{prefix}_grid7_incident"])
        points, ne_bg, _ = densities_by_level["grid3_layers1"]
        center = position + basis[:, 0] * case.thickness_m / 2000.
        layer = MediumSnapshot.from_ah_model(model, center, case.medium_time_s)
        ne_zero = _sample(zero, points[0], case)
        zero_s = solve_periodic_slab(first, layer, ne_zero, background_ne_m3=layer.Ne_m3).S
        arrays[f"{prefix}_zero_ne_m3"] = ne_zero
        arrays[f"{prefix}_zero_S"] = zero_s
        zero_error = _relative(zero_s, matrices["grid3_layers1"]["bg"])
        coarse_grid = _comparison(matrices["grid3_layers4"]["delta"], matrices["grid5_layers4"]["delta"], 3, 5, branch)
        grid = _comparison(matrices["grid5_layers4"]["delta"], matrices["grid7_layers4"]["delta"], 5, 7, branch)
        layer12 = _comparison(matrices["grid3_layers1"]["delta"], matrices["grid3_layers2"]["delta"], 3, 3, branch)
        layer24 = _comparison(matrices["grid3_layers2"]["delta"], matrices["grid3_layers4"]["delta"], 3, 3, branch)
        unitarity = max(float(np.linalg.norm(a.conj().T @ a - np.eye(len(a)), 2))
                        for value in matrices.values() for a in (value["bg"], value["total"]))
        metrics[prefix+"_frame"] = _metric(max(np.linalg.norm(basis.T@basis-np.eye(3)), abs(np.linalg.det(basis)-1)), 1e-10)
        metrics[prefix+"_incident_and_port_dispersion"] = _metric(max([ray["max_normalized_dispersion_residual"]] + [x["dispersion"] for x in checks]), 1e-8)
        metrics[prefix+"_incident_port_k"] = _metric(max(x["incoming_k_error"] for x in checks), 1e-8)
        metrics[prefix+"_port_polarization"] = _metric(max(max(x["polarization_error"], x["magnetic_error"]) for x in checks), 1e-8)
        metrics[prefix+"_port_power"] = _metric(max(abs(x["power_W"]-1.) for x in checks), 1e-8)
        metrics[prefix+"_internal_port_match"] = _metric(port_error, 1e-8)
        metrics[prefix+"_power_closure"] = _metric(unitarity, 1e-8)
        metrics[prefix+"_zero_perturbation"] = _metric(zero_error, 1e-12)
        metrics[prefix+"_grid_complex"] = _metric(grid["complex_relative"], .05)
        metrics[prefix+"_grid_delta_power"] = _metric(grid["delta_power_relative"], .05)
        metrics[prefix+"_grid_sideband_power"] = _metric(grid["sideband_power_relative"], .05)
        metrics[prefix+"_layers_complex"] = _metric(max(layer12["complex_relative"], layer24["complex_relative"]), .05)
        metrics[prefix+"_layers_delta_power"] = _metric(max(layer12["delta_power_relative"], layer24["delta_power_relative"]), .05)
        delta_output = arrays[f"{prefix}_grid7_layers4_out_delta"]
        bg_output = arrays[f"{prefix}_grid7_layers4_out_bg"]
        total_output = arrays[f"{prefix}_grid7_layers4_out_total"]
        bg_power = float(np.vdot(bg_output, bg_output).real)
        total_power = float(np.vdot(total_output, total_output).real)
        delta_power = float(np.vdot(delta_output, delta_output).real)
        interference = float(2*np.real(np.vdot(bg_output, delta_output)))
        identity_error = abs(total_power-bg_power-delta_power-interference)
        metrics[prefix+"_coherent_power_identity"] = _metric(identity_error, 1e-10)
        noncentral = np.ones(len(delta_output), dtype=bool)
        for side in range(2):
            start = 2*49*side + 2*24
            noncentral[start:start+2] = False
        side_power = float(np.vdot(delta_output[noncentral], delta_output[noncentral]).real)
        branches[branch] = {"port_checks": checks, "window_height_km": float(np.linalg.norm(position)-case.earth_radius_km),
            "path_km": float(ray["path_km"][-1]), "group_time_s": float(ray["group_time_s"][-1]),
            "action_rad": float(ray["action_rad"][-1]), "carrier_kuv_rad_m": carrier.tolist(),
            "face_background": _face_diagnostics(case, bg, position, basis, total_provider=total),
            "grid_3_to_5_diagnostic": coarse_grid, "grid_5_to_7": grid,
            "layers_1_to_2": layer12, "layers_2_to_4": layer24,
            "background_reflection_height_status": "NOT_COMPUTED",
            "traced_segment_max_height_km": float(np.max(np.linalg.norm(ray["trajectory_ecef_km"], axis=1)-case.earth_radius_km)),
            "noncentral_delta_power_per_incident_W": side_power,
            "total_delta_power_per_incident_W": delta_power,
            "coherent_power_balance": {"background_power": bg_power, "total_power": total_power,
                "delta_field_power": delta_power, "interference_power": interference,
                "identity_absolute_error": identity_error},
            "S_delta_fro": float(np.linalg.norm(matrices["grid7_layers4"]["delta"]))}
        if branch == "O":
            column_ne = _sample(column, points[0], case)
            column_s = solve_periodic_slab(first, layer, column_ne, background_ne_m3=layer.Ne_m3).S
            arrays["o_column_ne_m3"] = column_ne
            arrays["o_column_S"] = column_s
            arrays["o_reference_column_ray_trajectory_ecef_km"] = reference_ray["trajectory_ecef_km"]
            arrays["o_reference_column_ray_k_ecef_rad_km"] = reference_ray["wavevector_ecef_rad_km"]
            displacement = float(np.linalg.norm(position-reference_ray["endpoint_ecef_km"]))
            response = float(np.linalg.norm(matrices["grid3_layers1"]["bg"]-column_s))
            metrics["background_horizontal_gradient_trajectory_km"] = _minimum(displacement, 1e-8)
            metrics["background_vs_tx_column_response"] = _minimum(response, 1e-8)
            lat = float(np.degrees(np.arctan2(position[2], np.hypot(position[0], position[1]))))
            lon = float(np.degrees(np.arctan2(position[1], position[0])))
            local_column = _ReferenceColumn(bg, lat, lon, case.earth_radius_km)
            local_ne = _sample(local_column, points[0], case)
            local_s = solve_periodic_slab(first, layer, local_ne, background_ne_m3=layer.Ne_m3).S
            local_response = float(np.linalg.norm(matrices["grid3_layers1"]["bg"]-local_s))
            arrays["o_local_column_ne_m3"] = local_ne
            arrays["o_local_column_S"] = local_s
            arrays["o_local_column_lat_lon_deg"] = np.array([lat, lon])
            metrics["local_horizontal_gradient_response"] = _minimum(local_response, 1e-8)
            branches[branch]["gradient_control"] = {
                "trajectory_control": "TID background versus vertical profile at TX column",
                "endpoint_displacement_km": displacement,
                "tx_column_same_port_S_difference_fro": response,
                "tx_column_relative_mean_density_difference": float(abs(np.mean(ne_bg[0])-np.mean(column_ne))/max(abs(np.mean(ne_bg[0])), 1e-30)),
                "local_control": "vertical profile at actual interaction latitude and longitude",
                "local_column_same_port_S_difference_fro": local_response,
                "local_column_relative_mean_density_difference": float(abs(np.mean(ne_bg[0])-np.mean(local_ne))/max(abs(np.mean(ne_bg[0])), 1e-30)),
            }
        print(f"S4k {branch}: h={branches[branch]['window_height_km']:.6f} km, grid error={grid['complex_relative']:.6g}", flush=True)
    sideband_diagnostics = {}
    for branch in ("O", "X"):
        sideband_diagnostics[branch.lower()+"_5_to_7_sideband_complex"] = _metric(
            branches[branch]["grid_5_to_7"]["sideband_complex_relative"], .05)
        sideband_diagnostics[branch.lower()+"_3_to_5_complex"] = _metric(
            branches[branch]["grid_3_to_5_diagnostic"]["complex_relative"], .05)
        sideband_diagnostics[branch.lower()+"_5_to_7_full_sideband_power"] = _metric(
            branches[branch]["grid_5_to_7"]["full_sideband_power_relative"], .05)
        sideband_diagnostics[branch.lower()+"_5_to_7_full_complex"] = _metric(
            branches[branch]["grid_5_to_7"]["full_zero_embedded_complex_relative"], .05)
    validation = {"status": "PASS" if all(x["pass"] for x in metrics.values()) else "FAIL",
                  "metrics": metrics, "diagnostics": sideband_diagnostics}
    summary = {"status": validation["status"], "branches": branches}
    np.savez_compressed(OUT / "observables.npz", **arrays)
    manifest = {"format": FORMAT, "case": asdict(case), "smooth_background": smooth, "spread_f": spread,
        "coordinate_model": "geocentric_spherical_ecef", "source_normalization": "1 W at local incident port",
        "periodic_cell_area_m2": float(np.prod(case.periods_m)),
        "field_normalization": "physical E/H harmonics use port amplitudes divided by sqrt(cell area)",
        "cell_origin": "AH incidence point is the u=v=0 corner and transverse phase origin; sampled cell is [0,Lu) x [0,Lv)",
        "scope": "local thin finite-periodic cell; no ground receiver or P-D result",
        "plane_semantics": "ECEF x = earth radius + plane_x_height_km; actual spherical heights are in summary",
        "elevation_choice": "85 degrees reduces across-face background variation versus the initial 60-degree probe",
        "spectrum_selection": "L0=3 km, l0=600 m; the 1 km/100 m attempt was unresolved and is preserved in diagnostics",
        "angular_scope": "5-to-7 response and delta power on common bins; full-grid sideband power and sideband phase are separate diagnostics",
        "background_reflection_height_status": "NOT_COMPUTED",
        "port_labels_order": ["O", "X"], "arrays": list(arrays), "elapsed_s": time.perf_counter()-started}
    for name, value in (("manifest.json", manifest), ("summary.json", summary), ("validation.json", validation)):
        (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    print(f"S4k {validation['status']}: {sum(x['pass'] for x in metrics.values())}/{len(metrics)} checks", flush=True)
    for name, value in metrics.items():
        if not value["pass"]:
            print(f"FAIL {name}: {value['value']:.8g}", flush=True)
    return validation["status"] == "PASS"
