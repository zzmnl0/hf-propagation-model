"""Controlled one-way AH reflection and Maxwell scattering with feedback.

This is a flat, unmagnetized TE reference case.  Its source is an imposed
upgoing field at the upper face of the window; it is not a ground antenna.
"""

from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

import numpy as np
from scipy.constants import c
from scipy.integrate import quad

from models.geomagnetic_field_3d import ConstantGeomagneticField3D
from models.ne_provider_geocentric import GeocentricNeProvider3D
from models.ray_tracer_ah_3d_ecef import RefractiveIndexAH3DECEF
from .ah_adapter import trace_to_plane
from .config import ONEWAY_AH_FD_SETTINGS, ONEWAY_L2_SETTINGS
from .local_wave import MediumSnapshot, modal_ports
from .observables import phase_delay_s, power_delay
from .periodic import solve_periodic_slab
from .propagation import _power_inner, prepare_windows


@dataclass(frozen=True)
class ReflectionCase:
    frequency_hz: float = 10.0e6
    earth_radius_km: float = 6371.0
    plasma_coefficient: float = 80.61638587963631
    medium_time_s: float = 37.0
    window_bottom_height_km: float = 250.0
    initial_n2: float = 0.8
    upper_n2_slope_per_km: float = 0.02
    period_u_m: float = 500.0
    period_v_m: float = 600.0
    irregularity_fraction: float = 0.05
    lower_distance_km: float = 0.1
    magnetic_field_v_T: float = 0.0
    branch: str = "O"
    carrier_sign: float = 1.0

    def __post_init__(self):
        if self.branch not in ("O", "X") or not np.isfinite(self.magnetic_field_v_T):
            raise ValueError("reflection case requires branch O/X and finite B_v")
        if self.magnetic_field_v_T == 0 and self.branch == "X":
            raise ValueError("B=0 X is not supported by the TE reference case")
        if self.carrier_sign not in (-1.0, 1.0):
            raise ValueError("carrier_sign must be +1 or -1")

    @property
    def thickness_m(self):
        return 2 * c / self.frequency_hz

    @property
    def carrier(self):
        return np.array([self.carrier_sign * 2 * np.pi * self.frequency_hz / c * np.sqrt(0.4), 0.0])

    @property
    def entrance(self):
        return np.array([self.earth_radius_km + self.window_bottom_height_km, 0.0, 0.0])

    @property
    def upper_origin(self):
        return self.entrance + np.array([self.thickness_m / 1000, 0.0, 0.0])

    @property
    def receiver_origin(self):
        return self.entrance - np.array([self.lower_distance_km, 0.0, 0.0])

    @property
    def background_Ne_m3(self):
        return (1 - self.initial_n2) * self.frequency_hz**2 / self.plasma_coefficient

    @property
    def output_dir(self):
        root = Path(__file__).resolve().parents[1] / "output2" / "ray_wave_oneway" / "s4"
        return root / "reflection" if self.magnetic_field_v_T == 0 else root / "magnetized_reflection" / self.branch


class _FlatLayerProvider(GeocentricNeProvider3D):
    """Electron density linear in physical ECEF x, frozen across frequency."""

    def __init__(self, case, slope):
        self.case = case
        self.earth_radius_km = case.earth_radius_km
        self.slope = slope

    def get_Ne_ecef(self, position, earth_radius_km, t=0.0):
        del earth_radius_km, t
        dz_km = float(np.asarray(position)[0] - self.case.upper_origin[0])
        return ((1 - self.case.initial_n2) + self.slope * dz_km) * (
            self.case.frequency_hz**2 / self.case.plasma_coefficient)

    def get_Ne_geocentric(self, lat_deg, lon_deg, height_km, t=0.0):
        del lat_deg, lon_deg, height_km, t
        raise NotImplementedError("this controlled provider is defined in ECEF")

    def get_metadata(self):
        return {**super().get_metadata(), "earth_radius_km": self.earth_radius_km,
                "n2_reference": self.case.initial_n2, "slope_at_center_per_km": self.slope}


def _model(case, frequency_hz, slope):
    return RefractiveIndexAH3DECEF(
        _FlatLayerProvider(case, slope), earth_radius_km=case.earth_radius_km,
        freq_MHz=frequency_hz / 1e6, wave_mode=case.branch,
        geomagnetic_provider=ConstantGeomagneticField3D(np.array([0.0, 0.0, case.magnetic_field_v_T])),
        plasma_coefficient=case.plasma_coefficient, integration_profile="L2",
        **ONEWAY_AH_FD_SETTINGS,
    )


def _context(case, size, frequency_hz):
    lower = _model(case, frequency_hz, 0.0)
    upper = _model(case, frequency_hz, case.upper_n2_slope_per_km)
    medium = MediumSnapshot.from_ah_model(lower, case.entrance, case.medium_time_s)
    modes = np.arange(-(size // 2), size // 2 + 1)
    indices = np.array([(u, v) for u in modes for v in modes])
    window = prepare_windows(lower, medium, case.entrance, np.eye(3), case.thickness_m,
                             [case.period_u_m, case.period_v_m], indices,
                             case.medium_time_s, carrier_kuv_rad_m=case.carrier)
    u = np.arange(size) * case.period_u_m / size
    density = medium.Ne_m3 * (1 + case.irregularity_fraction * np.cos(2 * np.pi * u / case.period_u_m))
    density = np.broadcast_to(density[:, None], (size, size)).copy()
    periodic = solve_periodic_slab(window, medium, density)
    return lower, upper, window, periodic, density


def _port(group, label):
    index = next(i for i, port in enumerate(group) if port.label == label)
    return index, group[index]


def _templates(window, label="TE"):
    """Fix the same physical E/H spectra for source and downward RX."""
    support = [i for i, (u, v) in enumerate(window["indices"]) if v == 0 and abs(u) <= 1]
    weight = np.array([np.exp(-0.5 * window["indices"][i, 0]**2) for i in support])
    weight /= np.linalg.norm(weight)
    result = {}
    for name, side in (("source", "source"), ("receiver", "receiver")):
        electric = np.zeros((len(window["indices"]), 3), dtype=complex)
        magnetic = np.zeros_like(electric)
        for i, amplitude in zip(support, weight):
            slab = window["slabs"][i]
            group = slab.right_ports.forward if side == "source" else slab.left_ports.backward
            _, port = _port(group, label)
            electric[i] = amplitude * port.electric_suv
            magnetic[i] = amplitude * port.magnetic_suv
        result[name] = {"indices": window["indices"].copy(), "electric": electric, "magnetic": magnetic,
                        "periods": window["periods_m"].copy(),
                        "carrier": window["carrier_kuv_rad_m"].copy(), "basis": window["basis"].copy()}
    return result


def _project(window, template, side):
    if (not np.array_equal(window["periods_m"], template["periods"])
            or not np.array_equal(window["carrier_kuv_rad_m"], template["carrier"])
            or not np.allclose(window["basis"], template["basis"], rtol=0, atol=1e-12)):
        raise ValueError("physical template and window have different transverse bases")
    lookup = {tuple(pair): i for i, pair in enumerate(template["indices"])}
    coefficients = np.zeros(2 * len(window["indices"]), dtype=complex)
    sign = 1.0 if side == "source" else -1.0
    for i, pair in enumerate(window["indices"]):
        j = lookup.get(tuple(pair))
        if j is None:
            continue
        slab = window["slabs"][i]
        group = slab.right_ports.forward if side == "source" else slab.left_ports.backward
        for k, port in enumerate(group):
            coefficients[2 * i + k] = sign * _power_inner(
                port.electric_suv, port.magnetic_suv, template["electric"][j], template["magnetic"][j])
    return coefficients


def _x_phase_correction(case, frequency_hz, ku_rad_m):
    """First-order X phase in the physical linear background, in SI units."""
    k0 = 2 * np.pi * frequency_hz / c
    y = 27_992_489_872.333 * case.magnetic_field_v_T / frequency_hz
    denominator = 1 - y * y
    x0 = case.plasma_coefficient * case.background_Ne_m3 / frequency_hz**2
    gradient_ne = case.upper_n2_slope_per_km * case.frequency_hz**2 / case.plasma_coefficient
    dx_ds = case.plasma_coefficient * gradient_ne / frequency_hz**2 / 1000.0
    q = (ku_rad_m / k0)**2
    discriminant = q*q + 4*y*y*(1-q)
    if denominator <= 0 or discriminant < 0 or dx_ds <= 0:
        raise ValueError("X phase correction outside the supported turning-point regime")
    x_turn = 0.5 * (2 - q - np.sqrt(discriminant))
    z_turn_m = (x_turn - x0) / dx_ds
    if z_turn_m <= 0:
        raise ValueError("X turning point is not above the window")

    def local(z_m):
        x = x0 + dx_ds * z_m
        S = 1 - x / denominator
        D = -x * y / denominator
        dS = -dx_ds / denominator
        dD = -dx_ds * y / denominator
        if S <= 0:
            raise ValueError("X correction approached the upper-hybrid resonance")
        F = S - D*D/S
        dF = dS - 2*D*dD/S + D*D*dS/(S*S)
        g = ku_rad_m * D/S
        dg = ku_rad_m * (dD*S - D*dS)/(S*S)
        C = -dg + (dF/F)*g
        return F, dF, C

    _, turn_dF, turn_C = local(z_turn_m)
    endpoint = 2 * turn_C / np.sqrt(-k0*k0 * turn_dF)

    def integrand(t):
        if t*t < 1e-7:
            return endpoint
        F, _, C = local(z_turn_m - t*t)
        k_squared = k0*k0*F - ku_rad_m*ku_rad_m
        if k_squared <= 0:
            return endpoint
        return 2*t*C/np.sqrt(k_squared)

    correction, error = quad(integrand, 0.0, np.sqrt(z_turn_m), epsabs=1e-10, epsrel=1e-10, limit=200)
    if not np.isfinite(correction) or not np.isfinite(error):
        raise ValueError("non-finite X phase correction")
    return float(correction), float(z_turn_m / 1000), float(error)


def _trace_upper(case, model, forward, backward):

    ray = trace_to_plane(model, case.upper_origin, forward.k_ecef_rad_km,
                         case.upper_origin, np.array([1.0, 0.0, 0.0]),
                         max_path_km=400.0, direction=-1,
                         medium_time_s=case.medium_time_s, max_step_km=2.0)
    if ray["termination_status"] != "receiver_plane_crossed":
        raise ValueError("upper AH ray did not return to the window")
    k_t = forward.k_ecef_rad_km.copy()
    k_t[0] = 0.0
    phase = float(ray["action_rad"][-1] - np.dot(k_t, ray["endpoint_ecef_km"] - case.upper_origin))
    frequency_hz = model.freq_MHz * 1e6
    correction = 0.0
    if case.magnetic_field_v_T != 0 and case.branch == "X":
        correction, correction_turn, quadrature_error = _x_phase_correction(
            case, frequency_hz, float(forward.k_suv_rad_m[1]))
    else:
        correction_turn, quadrature_error = 0.0, 0.0
    is_x = case.magnetic_field_v_T != 0 and case.branch == "X"
    canonical_forward = forward.magnetic_suv[2] if is_x else forward.electric_suv[2]
    canonical_backward = backward.magnetic_suv[2] if is_x else backward.electric_suv[2]
    gauge = canonical_forward / canonical_backward
    uncorrected = -1j * np.exp(1j * phase)
    corrected = uncorrected * np.exp(1j * correction)
    if case.magnetic_field_v_T == 0:
        from .airy_reference import airy_reflection_coefficient
        ratio = (case.frequency_hz / frequency_hz)**2
        ref = {"r_canonical": airy_reflection_coefficient(
            model.k0, 1 - (1 - case.initial_n2) * ratio,
            case.upper_n2_slope_per_km * ratio, float(np.linalg.norm(k_t))),
            "turn_height_km": (1 - (1 - case.initial_n2)*ratio
                               - (np.linalg.norm(k_t)/model.k0)**2)
                              / (case.upper_n2_slope_per_km * ratio),
            "normal_k_rad_m": abs(float(forward.k_suv_rad_m[0])),
            "reference_method": "independent_Airy_TE", "evanescent_buffer_km": 0.0}
    else:
        from .magnetic_reference import layered_reflection_reference
        ne_gradient = case.upper_n2_slope_per_km * case.frequency_hz**2 / case.plasma_coefficient
        ref = layered_reflection_reference(frequency_hz, float(forward.k_suv_rad_m[1]),
                                           case.background_Ne_m3, ne_gradient,
                                           case.magnetic_field_v_T, case.plasma_coefficient,
                                           branch=case.branch, evanescent_buffer_km=0.5)
    return {"ray": ray, "phase": phase, "coefficient": corrected * gauge,
            "uncorrected": uncorrected * gauge, "canonical": corrected,
            "canonical_uncorrected": uncorrected, "reference": ref["r_canonical"] * gauge,
            "reference_canonical": ref["r_canonical"], "phase_correction": correction,
            "correction_turn_km": correction_turn, "correction_quadrature_error": quadrature_error,
            "reference_info": ref, "forward_canonical": canonical_forward,
            "backward_canonical": canonical_backward}


def _trace_lower(case, model, backward):
    ray = trace_to_plane(model, case.entrance, backward.k_ecef_rad_km,
                         case.receiver_origin, np.array([1.0, 0.0, 0.0]),
                         max_path_km=5.0, direction=-1, medium_time_s=case.medium_time_s)
    if ray["termination_status"] != "receiver_plane_crossed":
        raise ValueError("lower AH ray did not cross the fixed RX plane")
    k_t = backward.k_ecef_rad_km.copy()
    k_t[0] = 0.0
    phase = float(ray["action_rad"][-1] - np.dot(k_t, ray["endpoint_ecef_km"] - case.receiver_origin))
    return ray, phase


def _feedback(matrix, diagonal, drive, count, forward_ids, backward_ids):
    s_rr = matrix[np.ix_(2 * count + forward_ids, 2 * count + backward_ids)]
    s_lr = matrix[np.ix_(np.arange(2 * count), 2 * count + backward_ids)]
    operator = np.eye(len(diagonal), dtype=complex) - diagonal[:, None] * s_rr
    incident = np.linalg.solve(operator, diagonal * drive)
    upward = s_rr @ incident
    outgoing = s_lr @ incident
    residual = np.linalg.norm(operator @ incident - diagonal * drive) / max(np.linalg.norm(diagonal * drive), 1e-30)
    return incident, upward, outgoing, float(residual)


def _sample(case, context, templates):
    lower, upper, window, periodic, density = context
    indices = window["indices"]
    count = len(indices)
    active = np.flatnonzero(indices[:, 1] == 0)
    forward_ids, backward_ids, left_ids = [], [], []
    upper_rays, lower_rays, upper_phase, lower_phase, reflect, reflect_airy = [], [], [], [], [], []
    forward_e_v, backward_e_v, forward_h_v, backward_h_v, upper_info = [], [], [], [], []
    label = "TE" if case.magnetic_field_v_T == 0 else case.branch
    for i in active:
        slab = window["slabs"][i]
        f, fport = _port(slab.right_ports.forward, label)
        b, bport = _port(slab.right_ports.backward, label)
        left, left_port = _port(slab.left_ports.backward, label)
        forward_ids.append(2 * i + f)
        backward_ids.append(2 * i + b)
        left_ids.append(2 * i + left)
        info = _trace_upper(case, upper, fport, bport)
        down, down_phase = _trace_lower(case, lower, left_port)
        upper_rays.append(info["ray"])
        lower_rays.append(down)
        upper_phase.append(info["phase"])
        lower_phase.append(down_phase)
        reflect.append(info["coefficient"])
        reflect_airy.append(info["reference"])
        upper_info.append(info)
        forward_e_v.append(fport.electric_suv[2])
        backward_e_v.append(bport.electric_suv[2])
        forward_h_v.append(fport.magnetic_suv[2])
        backward_h_v.append(bport.magnetic_suv[2])
    forward_ids = np.asarray(forward_ids)
    backward_ids = np.asarray(backward_ids)
    left_ids = np.asarray(left_ids)
    reflect = np.asarray(reflect)
    reflect_airy = np.asarray(reflect_airy)
    drive_full = _project(window, templates["source"], "source")
    rx_full = _project(window, templates["receiver"], "receiver")
    drive = drive_full[forward_ids]
    rx = rx_full[left_ids]
    lower_phase = np.asarray(lower_phase)

    def output(matrix, reflection):
        a, b, left, residual = _feedback(matrix, reflection, drive, count, forward_ids, backward_ids)
        H = np.vdot(rx, left[left_ids] * np.exp(1j * lower_phase))
        source_power = float(np.vdot(drive, drive).real + 2 * np.vdot(drive, b).real)
        return {"a": a, "b": b, "left": left, "residual": residual,
                "H": H, "source_power": source_power,
                "transmitted_power": float(np.vdot(left, left).real)}

    actual = output(periodic.S, reflect)
    background = output(periodic.S0, reflect)
    airy = output(periodic.S, reflect_airy)
    uncorrected = output(periodic.S, np.asarray([v["uncorrected"] for v in upper_info]))
    no_feedback = periodic.S[np.ix_(np.arange(2 * count), 2 * count + backward_ids)] @ (reflect * drive)
    no_feedback_H = np.vdot(rx, no_feedback[left_ids] * np.exp(1j * lower_phase))
    outside = np.ones(4 * count, dtype=bool)
    outside[left_ids] = False
    outside[2 * count + forward_ids] = False
    leakage = np.linalg.norm(periodic.S[np.ix_(outside, 2 * count + backward_ids)], ord=2)**2
    center = int(np.flatnonzero(indices[active, 0] == 0)[0])
    reference_delay = float(upper_rays[center]["group_time_s"][-1] + lower_rays[center]["group_time_s"][-1])
    return {"frequency_hz": upper.freq_MHz * 1e6, "window": window, "density": density,
            "S": periodic.S, "S0": periodic.S0, "indices": indices, "active": active,
            "forward_ids": forward_ids, "backward_ids": backward_ids, "left_ids": left_ids,
            "source_full": drive_full, "rx_full": rx_full, "drive": drive, "rx": rx,
            "R": reflect, "R_airy": reflect_airy, "upper_phase": np.asarray(upper_phase),
            "upper_forward_e_v": np.asarray(forward_e_v), "upper_backward_e_v": np.asarray(backward_e_v),
            "upper_forward_h_v": np.asarray(forward_h_v), "upper_backward_h_v": np.asarray(backward_h_v),
            "R_uncorrected": np.asarray([v["uncorrected"] for v in upper_info]),
            "R_canonical": np.asarray([v["canonical"] for v in upper_info]),
            "R_canonical_uncorrected": np.asarray([v["canonical_uncorrected"] for v in upper_info]),
            "R_reference_canonical": np.asarray([v["reference_canonical"] for v in upper_info]),
            "phase_correction_rad": np.asarray([v["phase_correction"] for v in upper_info]),
            "phase_correction_quadrature_error": np.asarray([v["correction_quadrature_error"] for v in upper_info]),
            "correction_turn_height_km": np.asarray([v["correction_turn_km"] for v in upper_info]),
            "reference_turn_height_km": np.asarray([v["reference_info"]["turn_height_km"] for v in upper_info]),
            "reference_normal_k_rad_m": np.asarray([v["reference_info"]["normal_k_rad_m"] for v in upper_info]),
            "reference_method": np.asarray([v["reference_info"]["reference_method"] for v in upper_info]),
            "reference_evanescent_buffer_km": np.asarray([v["reference_info"]["evanescent_buffer_km"] for v in upper_info]),
            "upper_dispersion_residual": np.asarray([v["ray"]["max_normalized_dispersion_residual"] for v in upper_info]),
            "lower_dispersion_residual": np.asarray([v["max_normalized_dispersion_residual"] for v in lower_rays]),
            "lower_phase": lower_phase, "upper_rays": upper_rays, "lower_rays": lower_rays,
            "actual": actual, "background": background, "airy": airy,
            "uncorrected": uncorrected, "single_H": no_feedback_H,
            "te_leakage_power": float(leakage), "reference_delay_s": reference_delay}


def _pack_rays(samples, field):
    """Pad actual AH paths without object arrays, with an explicit valid length."""
    groups = [sample[field] for sample in samples]
    width = max(len(ray["path_km"]) for group in groups for ray in group)
    shape = (len(groups), len(groups[0]), width)
    packed = {"length": np.zeros(shape[:2], dtype=int)}
    for name in ("path_km", "group_time_s", "action_rad"):
        packed[name] = np.full(shape, np.nan)
    for name in ("trajectory_ecef_km", "wavevector_ecef_rad_km"):
        packed[name] = np.full(shape + (3,), np.nan)
    for i, group in enumerate(groups):
        for j, ray in enumerate(group):
            length = len(ray["path_km"])
            packed["length"][i, j] = length
            for name in ("path_km", "group_time_s", "action_rad", "trajectory_ecef_km",
                         "wavevector_ecef_rad_km"):
                packed[name][i, j, :length] = ray[name]
    return packed


def _magnetic_symmetry_control(case, center):
    """Check the canonical center mode under the plan's field reversal."""
    sign = -case.carrier_sign if case.branch == "X" else case.carrier_sign
    mirror = replace(case, magnetic_field_v_T=-case.magnetic_field_v_T, carrier_sign=sign)
    lower = _model(mirror, mirror.frequency_hz, 0.0)
    upper = _model(mirror, mirror.frequency_hz, mirror.upper_n2_slope_per_km)
    medium = MediumSnapshot.from_ah_model(lower, mirror.upper_origin, mirror.medium_time_s)
    ports = modal_ports(medium, np.eye(3), mirror.carrier[0], 0.0)
    _, forward = _port(ports.forward, mirror.branch)
    _, backward = _port(ports.backward, mirror.branch)
    mirrored = _trace_upper(mirror, upper, forward, backward)
    i = int(np.flatnonzero(center["indices"][center["active"], 0] == 0)[0])
    return {"canonical": mirrored["canonical"], "reference": mirrored["reference_canonical"],
            "difference": float(abs(mirrored["canonical"] - center["R_canonical"][i])),
            "reference_difference": float(abs(mirrored["reference_canonical"]
                                              - center["R_reference_canonical"][i]))}


def run_reflection_case(case=None):
    case = ReflectionCase() if case is None else case
    magnetic = case.magnetic_field_v_T != 0
    label = case.branch if magnetic else "TE"
    print(f"reflection {label}: constructing fixed 5x5 source and RX templates", flush=True)
    center_context = _context(case, 5, case.frequency_hz)
    templates = _templates(center_context[2], label)
    frequencies = case.frequency_hz + np.array([-10.0, -5.0, 0.0, 5.0, 10.0])
    samples = []
    for frequency in frequencies:
        print(f"reflection: 5x5 AH and Maxwell at {frequency:.3f} Hz", flush=True)
        context = center_context if frequency == case.frequency_hz else _context(case, 5, frequency)
        samples.append(_sample(case, context, templates))
    print("reflection: 7x7 center-frequency grid control", flush=True)
    grid7 = _sample(case, _context(case, 7, case.frequency_hz), templates)
    center = samples[2]
    reference_delay = center["reference_delay_s"]
    H = np.array([s["actual"]["H"] for s in samples])
    H0 = np.array([s["background"]["H"] for s in samples])
    H_airy = np.array([s["airy"]["H"] for s in samples])
    H_uncorrected = np.array([s["uncorrected"]["H"] for s in samples])
    source_power = np.array([s["actual"]["source_power"] for s in samples])
    if np.any(source_power <= 0):
        raise ValueError("actual fixed-drive source power is not positive")
    delay10 = phase_delay_s(H[-1], H[0], 10.0, reference_delay_s=reference_delay)
    delay5 = phase_delay_s(H[3], H[1], 5.0, reference_delay_s=reference_delay)
    delay_axis, delay_power = power_delay(frequencies, H, reference_delay_s=reference_delay)

    def collect(name):
        return np.asarray([s[name] for s in samples])

    data = {"frequencies_hz": frequencies, "frequency_H_fixed_drive": H,
            "frequency_H_background_fixed_drive": H0,
            "frequency_H_per_sqrt_source_power": H / np.sqrt(source_power),
            "frequency_actual_source_power": source_power,
            "frequency_received_power": np.abs(H)**2,
            "frequency_received_per_source_power": np.abs(H)**2 / source_power,
            "frequency_delay_axis_s": delay_axis, "frequency_delay_power_fixed_drive": delay_power,
            "reference_delay_s": np.array(reference_delay), "group_delay_10hz_s": np.array(delay10),
            "group_delay_5hz_s": np.array(delay5),
            "physical_source_indices": templates["source"]["indices"],
            "physical_source_electric": templates["source"]["electric"],
            "physical_source_magnetic": templates["source"]["magnetic"],
            "physical_rx_electric": templates["receiver"]["electric"],
            "physical_rx_magnetic": templates["receiver"]["magnetic"],
            "carrier_kuv_rad_m": case.carrier, "periods_m": np.array([case.period_u_m, case.period_v_m]),
            "upper_reference_ecef_km": case.upper_origin, "receiver_reference_ecef_km": case.receiver_origin,
            "lower_window_ecef_km": case.entrance, "background_Ne_m3": np.array(case.background_Ne_m3)}
    data["frequency_H_reference_fixed_drive" if magnetic else "frequency_H_airy_fixed_drive"] = H_airy
    if magnetic:
        data["frequency_H_uncorrected_fixed_drive"] = H_uncorrected
        for hname, values in (("reference", H_airy), ("uncorrected", H_uncorrected)):
            for step, hi, lo in ((10, 4, 0), (5, 3, 1)):
                data[f"{hname}_group_delay_{step}hz_s"] = np.array(
                    phase_delay_s(values[hi], values[lo], step, reference_delay_s=reference_delay))
    names = ("S", "S0", "indices", "active", "forward_ids", "backward_ids", "left_ids",
             "source_full", "rx_full", "drive", "rx", "R", "R_airy", "upper_phase",
             "lower_phase", "upper_forward_e_v", "upper_backward_e_v", "density", "single_H")
    if magnetic:
        names += ("upper_forward_h_v", "upper_backward_h_v", "R_uncorrected", "R_canonical",
                  "R_canonical_uncorrected", "R_reference_canonical", "phase_correction_rad",
                  "phase_correction_quadrature_error", "correction_turn_height_km", "reference_turn_height_km",
                  "reference_normal_k_rad_m", "reference_method", "reference_evanescent_buffer_km",
                  "upper_dispersion_residual", "lower_dispersion_residual")
    for name in names:
        output_name = "R_reference" if magnetic and name == "R_airy" else name
        data["frequency_" + output_name] = collect(name)
    categories = ("actual", "background", "airy", "uncorrected") if magnetic else ("actual", "background", "airy")
    for which in categories:
        output_name = "reference" if magnetic and which == "airy" else which
        for name in ("a", "b", "left", "residual", "H", "source_power", "transmitted_power"):
            data[f"frequency_{output_name}_{name}"] = np.asarray([s[which][name] for s in samples])
    for field in ("upper_rays", "lower_rays"):
        for name, value in _pack_rays(samples, field).items():
            data[f"frequency_{field}_{name}"] = value
    for name in names:
        output_name = "R_reference" if magnetic and name == "R_airy" else name
        data["grid7_" + output_name] = grid7[name]
    for which in categories:
        output_name = "reference" if magnetic and which == "airy" else which
        for name in ("a", "b", "left", "residual", "H", "source_power", "transmitted_power"):
            data[f"grid7_{output_name}_{name}"] = grid7[which][name]
    for field in ("upper_rays", "lower_rays"):
        for name, value in _pack_rays([grid7], field).items():
            data[f"grid7_{field}_{name}"] = value[0]

    turning_heights = np.array([[np.max(ray["trajectory_ecef_km"][:, 0]) - case.earth_radius_km
                                 for ray in s["upper_rays"]] for s in samples])
    data["frequency_reflection_x_minus_radius_km"] = turning_heights
    all_cases = samples + [grid7]
    leakage = max(s["te_leakage_power"] for s in all_cases)
    unitary = max(float(np.max(np.abs(np.abs(s["R"])**2 - 1))) for s in all_cases)
    feedback = max(s[key]["residual"] for s in all_cases for key in ("actual", "background", "airy"))
    power_error = max(abs(s[key]["source_power"] - s[key]["transmitted_power"])
                      / max(abs(s[key]["source_power"]), 1e-30)
                      for s in all_cases for key in ("actual", "background", "airy"))
    airy_error = max(abs(s["actual"]["H"] - s["airy"]["H"]) / np.linalg.norm(s["drive"])
                     for s in all_cases)
    grid_abs = float(abs(center["actual"]["H"] - grid7["actual"]["H"]))
    grid_error = grid_abs / (abs(center["actual"]["H"]) if abs(center["actual"]["H"]) > 1e-8
                             else np.linalg.norm(center["drive"]))
    metric_values = {"te_leakage_power": (leakage, 1e-10), "reflection_unitary_residual": (unitary, 1e-10),
                     "feedback_relative_residual": (feedback, 1e-10), "source_power_budget_relative": (power_error, 1e-8),
                     "airy_fixed_rx_error_per_source_amplitude": (airy_error, 2e-3),
                     "grid_5_to_7_error": (grid_error, 1e-3), "group_delay_step_difference_s": (abs(delay10-delay5), 1e-7)}
    if magnetic:
        from .magnetic_reference import layered_reflection_reference
        print(f"reflection {label}: magnetic sign and reference-buffer controls", flush=True)
        symmetry = _magnetic_symmetry_control(case, center)
        data["symmetry_canonical"] = np.array(symmetry["canonical"])
        data["symmetry_reference_canonical"] = np.array(symmetry["reference"])
        ne_gradient = case.upper_n2_slope_per_km * case.frequency_hz**2 / case.plasma_coefficient
        center_i = int(np.flatnonzero(center["indices"][center["active"], 0] == 0)[0])
        buffer_delta = 0.0
        if case.branch == "X":
            deeper = layered_reflection_reference(case.frequency_hz, float(case.carrier[0]),
                                                 case.background_Ne_m3, ne_gradient, case.magnetic_field_v_T,
                                                 case.plasma_coefficient, branch="X", evanescent_buffer_km=0.75)
            data["reference_buffer_075_canonical"] = np.array(deeper["r_canonical"])
            buffer_delta = float(abs(deeper["r_canonical"] - center["R_reference_canonical"][center_i]))
        R_error = max(float(np.max(np.abs(s["R_canonical"] - s["R_reference_canonical"]))) for s in all_cases)
        R_uncorrected_error = max(float(np.max(np.abs(s["R_canonical_uncorrected"]
                                                       - s["R_reference_canonical"]))) for s in all_cases)
        dispersion = max(float(max(np.max(s["upper_dispersion_residual"]),
                                   np.max(s["lower_dispersion_residual"]))) for s in all_cases)
        reference_unitary = max(float(np.max(np.abs(np.abs(s["R_reference_canonical"]) - 1))) for s in all_cases)
        epsilon = center_context[2]["left_medium"].epsilon()
        S_actual = float(epsilon[0, 0].real)
        D_actual = float((1j * epsilon[0, 1]).real)
        F_actual = (S_actual*S_actual - D_actual*D_actual) / S_actual
        x0 = case.plasma_coefficient * case.background_Ne_m3 / case.frequency_hz**2
        y = 27_992_489_872.333 * case.magnetic_field_v_T / case.frequency_hz
        S_expected = 1 - x0/(1-y*y)
        D_expected = -x0*y/(1-y*y)
        tensor_error = max(abs(S_actual-S_expected), abs(D_actual-D_expected))
        metric_values["polarization_leakage_power"] = metric_values.pop("te_leakage_power")
        metric_values["reference_fixed_rx_error_per_source_amplitude"] = metric_values.pop("airy_fixed_rx_error_per_source_amplitude")
        metric_values.update({"corrected_canonical_reflection_max_error": (R_error, 2e-3),
                              "AH_dispersion_residual": (dispersion, 1e-8),
                              "reference_unitarity_residual": (reference_unitary, 1e-8),
                              "reference_buffer_refinement_error": (buffer_delta, 1e-6),
                              "magnetic_sign_control_error": (symmetry["difference"], 1e-6),
                              "magnetic_reference_sign_control_error": (symmetry["reference_difference"], 1e-6),
                              "dielectric_tensor_error": (tensor_error, 1e-8)})
        data["dielectric_tensor_center"] = epsilon
        data["reference_buffer_refinement_error"] = np.array(buffer_delta)
        data["uncorrected_canonical_reflection_max_error"] = np.array(R_uncorrected_error)
        data["corrected_canonical_reflection_max_error"] = np.array(R_error)
    metrics = {name: {"value": float(value), "limit": limit, "pass": bool(np.isfinite(value) and value <= limit)}
               for name, (value, limit) in metric_values.items()}
    status = "PASS" if all(item["pass"] for item in metrics.values()) else "FAIL"
    summary = {
        "status": status, "scope": (f"controlled planar magnetic {label}; source on upper window face and fixed RX below window"
                                    if magnetic else "controlled planar B=0 TE; source on upper window face and fixed RX below window"),
        "field_convention": "exp(+i*k.r-i*omega*t)", "physical_Ne_fixed_across_frequency": True,
        "center_frequency_hz": case.frequency_hz, "frequency_offsets_hz": [-10, -5, 0, 5, 10],
        "reference_AH_group_delay_s": reference_delay, "group_delay_10hz_s": delay10,
        "group_delay_5hz_s": delay5, "phase_delay_residual_unambiguous_s": 1 / 40,
        "delay_fft_bin_s": 1 / 25, "delay_aperture_resolution_s": 1 / 20,
        "delay_result_status": "UNRESOLVED_AT_20_HZ_SPAN",
        "slow_time_or_doppler_computed": False, "source_power_definition": "||u||^2+2 Re(u^H b_R)",
        "center_source_power": center["actual"]["source_power"],
        "center_received_power_per_source_power": float(abs(H[2])**2 / source_power[2]),
        "center_H_fixed_drive_real_imag": [float(H[2].real), float(H[2].imag)],
        "center_H_background_fixed_drive_real_imag": [float(H0[2].real), float(H0[2].imag)],
        "grid_5_to_7_abs_difference": grid_abs,
        "reflection_height_definition": "maximum ECEF x minus Earth radius in the flat-layer geometry",
        "center_reflection_x_minus_radius_km": turning_heights[2].tolist(),
    }
    if magnetic:
        summary.update({"branch": case.branch, "magnetic_field_v_T": case.magnetic_field_v_T,
                        "canonical_field": "H_v" if case.branch == "X" else "E_v",
                        "reference_method": str(center["reference_method"][center_i]),
                        "center_S": S_actual, "center_D": D_actual, "center_F": F_actual,
                        "center_phase_correction_rad": float(center["phase_correction_rad"][center_i]),
                        "max_uncorrected_canonical_reflection_error": R_uncorrected_error,
                        "max_corrected_canonical_reflection_error": R_error,
                        "reference_group_delay_10hz_s": float(data["reference_group_delay_10hz_s"]),
                        "reference_group_delay_5hz_s": float(data["reference_group_delay_5hz_s"]),
                        "uncorrected_group_delay_10hz_s": float(data["uncorrected_group_delay_10hz_s"]),
                        "uncorrected_group_delay_5hz_s": float(data["uncorrected_group_delay_5hz_s"])})
    manifest = {"command": ("python -B -m ray_wave_oneway --case magnetic-reflection" if magnetic
                            else "python -B -m ray_wave_oneway --case reflection"), "parameters": asdict(case),
                "oneway_numerics": {"integration_L2": ONEWAY_L2_SETTINGS,
                                     "ah_spatial_derivative": ONEWAY_AH_FD_SETTINGS},
                "ray_convention": ("actual AH action minus k_t dot endpoint offset, plus -pi/2 Maslov phase"
                                   + (" and independent X C/K phase correction" if magnetic and case.branch == "X" else "")),
                "S_convention": "inputs [left forward,right backward], outputs [left backward,right forward]",
                "arrays": sorted(data)}
    output = case.output_dir
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "observables.npz", **data)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    (output / "validation.json").write_text(json.dumps({"status": status, "metrics": metrics}, indent=2, allow_nan=False),
                                            encoding="utf-8")
    print(f"reflection: {status}; results {output}", flush=True)
    return status == "PASS"
