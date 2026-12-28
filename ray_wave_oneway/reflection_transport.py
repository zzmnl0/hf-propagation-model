"""AH ray and power-normalized polarization transport to a planar match face."""

from dataclasses import replace

import numpy as np

from .ah_adapter import trace_to_plane
from .local_wave import MediumSnapshot, modal_ports
from .propagation import _power_inner
from .reflection import _model, _port


def _ordered(group):
    return [_port(group, label)[1] for label in ("O", "X")]


def _unitary_overlap(new, old, direction):
    overlap = np.array([[direction * _power_inner(a.electric_suv, a.magnetic_suv,
                                                   b.electric_suv, b.magnetic_suv)
                         for b in old] for a in new])
    if not np.all(np.isfinite(overlap)):
        raise ValueError("non-finite polarized port overlap")
    left, singular, right = np.linalg.svd(overlap)
    if singular[-1] < 1e-8:
        raise ValueError("polarized port overlap is singular")
    return left @ right, float(np.max(np.abs(singular - 1)))


def _plane_phase_at_heights(ray, origin, kt_ecef_rad_km, heights_km):
    position = ray["trajectory_ecef_km"]
    z = position[:, 0] - origin[0]
    phase = ray["action_rad"] - (position - origin) @ kt_ecef_rad_km
    if z[-1] < z[0]:
        z, phase = z[::-1], phase[::-1]
    if np.any(np.diff(z) < -1e-8):
        raise ValueError("AH exterior path is not monotone in height")
    z, keep = np.unique(z, return_index=True)
    phase = phase[keep]
    if heights_km.min() < z[0] - 1e-6 or heights_km.max() > z[-1] + 1e-6:
        raise ValueError("AH exterior path did not span the match face")
    return np.interp(heights_km, z, phase)


def transport_to_match(case, frequency_hz, ku_rad_m, kv_rad_m, match_height_km,
                       start_ports, match_ports, *, overlap_samples=101, max_step_km=0.25,
                       models=None, start_ecef_km=None):
    """Transport both modes between the window and one pre-turning match plane.

    Matrices map power-normalized upgoing amplitudes from the window to the
    match plane and downgoing amplitudes back, respectively.  AH actions are
    integrated on each actual branch ray.  At each common plane the polar
    unitary part of the 2x2 Poynting overlap transports polarization; AH
    dynamic phases are split symmetrically around that overlap.
    """
    height = float(match_height_km)
    if not np.isfinite(height) or height <= 0.0 or overlap_samples < 3:
        raise ValueError("a positive pre-turning height and >=3 overlap samples are required")
    origin = case.upper_origin if start_ecef_km is None else np.asarray(start_ecef_km, dtype=float)
    if origin.shape != (3,) or not np.all(np.isfinite(origin)):
        raise ValueError("transport origin must be a finite ECEF position")
    match = origin + np.array([height, 0.0, 0.0])
    normal = np.array([1.0, 0.0, 0.0])
    kt = np.array([0.0, 1000 * ku_rad_m, 1000 * kv_rad_m])
    if models is None:
        models = {branch: _model(replace(case, branch=branch),
                                 frequency_hz, case.upper_n2_slope_per_km) for branch in ("O", "X")}
    elif (set(models) != {"O", "X"}
          or any(not np.isclose(models[branch].freq_MHz*1e6, frequency_hz, rtol=1e-13, atol=1e-6)
                 for branch in ("O", "X"))):
        raise ValueError("transport models must provide both O/X at the requested frequency")
    initial_f = _ordered(start_ports.forward)
    initial_b = _ordered(start_ports.backward)
    final_f = _ordered(match_ports.forward)
    final_b = _ordered(match_ports.backward)
    upward, downward = [], []
    max_path = max(50.0, 12*height + 10.0)
    endpoint_error = []
    for i, branch in enumerate(("O", "X")):
        up = trace_to_plane(models[branch], origin, initial_f[i].k_ecef_rad_km, match, normal,
                            max_path_km=max_path, direction=1, medium_time_s=case.medium_time_s,
                            max_step_km=max_step_km)
        down = trace_to_plane(models[branch], match, final_b[i].k_ecef_rad_km, origin, normal,
                              max_path_km=max_path, direction=-1, medium_time_s=case.medium_time_s,
                              max_step_km=max_step_km)
        if up["termination_status"] != "receiver_plane_crossed" or down["termination_status"] != "receiver_plane_crossed":
            raise ValueError(f"AH {branch} ray did not cross its exterior match plane")
        upward.append(up)
        downward.append(down)
        for ray, port in ((up, final_f[i]), (down, initial_b[i])):
            endpoint_error.append(float(np.linalg.norm(ray["endpoint_k_ecef_rad_km"] - port.k_ecef_rad_km)
                                        / np.linalg.norm(port.k_ecef_rad_km)))
    z = np.linspace(0, height, overlap_samples)
    ports = [start_ports]
    for level in z[1:-1]:
        point = origin + np.array([level, 0.0, 0.0])
        snapshot = MediumSnapshot.from_ah_model(models["O"], point, case.medium_time_s)
        ports.append(modal_ports(snapshot, np.eye(3), ku_rad_m, kv_rad_m))
    ports.append(match_ports)

    def assemble(direction, rays):
        heights = z if direction == 1 else z[::-1]
        sequence = ports if direction == 1 else ports[::-1]
        phases = np.array([_plane_phase_at_heights(ray, origin, kt, heights) for ray in rays])
        total = np.eye(2, dtype=complex)
        max_polar_change = 0.0
        max_offdiagonal = 0.0
        for j in range(1, overlap_samples):
            new = _ordered(sequence[j].forward if direction == 1 else sequence[j].backward)
            old = _ordered(sequence[j-1].forward if direction == 1 else sequence[j-1].backward)
            P, polar_change = _unitary_overlap(new, old, direction)
            delta = phases[:, j] - phases[:, j-1]
            half = np.diag(np.exp(0.5j * delta))
            total = half @ P @ half @ total
            max_polar_change = max(max_polar_change, polar_change)
            max_offdiagonal = max(max_offdiagonal, float(abs(P[0, 1])), float(abs(P[1, 0])))
        return total, phases, max_polar_change, max_offdiagonal

    up_matrix, up_phases, up_polar, up_mix = assemble(1, upward)
    down_matrix, down_phases, down_polar, down_mix = assemble(-1, downward)
    return {"T_up": up_matrix, "T_down": down_matrix, "upward_rays": upward, "downward_rays": downward,
            "upward_action_samples_rad": up_phases, "downward_action_samples_rad": down_phases,
            "sample_heights_km": z, "max_endpoint_k_relative_error": max(endpoint_error),
            "max_overlap_polar_deviation": max(up_polar, down_polar),
            "max_step_overlap_offdiagonal": max(up_mix, down_mix),
            "max_dispersion_residual": max(ray["max_normalized_dispersion_residual"]
                                           for ray in upward + downward)}
