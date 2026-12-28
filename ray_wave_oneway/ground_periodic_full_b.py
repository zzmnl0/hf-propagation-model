"""Controlled full-B periodic scattering channel to a finite ground template.

This is a plane-stratified, one-way laboratory case: a vacuum column, a
uniform plasma layer, a periodic irregularity and a rising Ne reflector.
The source and receiver are finite Gaussian-like templates per periodic cell.
Their cell normalization must not be identified with an isolated antenna.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import numpy as np
from scipy.constants import c

from models.geomagnetic_field_3d import ConstantGeomagneticField3D
from models.ray_tracer_ah_3d_ecef import COORDINATE_MODEL, RefractiveIndexAH3DECEF
from models.vector_pe_3d import ETA0_OHM
from .cases import _UniformProvider
from .config import ONEWAY_AH_FD_SETTINGS
from .full_field_reference import ode_reflection_reference
from .galerkin import midpoint_grid, solve_galerkin_slab
from .layered_reflection import layered_reflection_operator
from .local_wave import MediumSnapshot, modal_ports
from .nonlinear_background import _redheffer
from .propagation import prepare_windows


OUT = Path(__file__).resolve().parents[1] / "output2/ray_wave_oneway/s4/s4p_ground_periodic"

# The 8 MHz exploratory O-ray window was at [6601, 0.00240266, 20.147655] km.
# This fixed rotation maps the controlled vertical/east/north Cartesian frame
# into ECEF at that point. The planar case uses this orientation but is not the
# spherical 85-degree trajectory.
REFERENCE_BASIS_SUV_ECEF = np.array([
    [0.9999953420317562, -3.639843900239863e-7, -0.0030521983320659436],
    [3.639826945962804e-7, 0.9999999999999338, -1.1109525481293244e-9],
    [0.0030521983320661457, 0., 0.9999953420318225],
])


@dataclass(frozen=True)
class GroundPeriodicCase:
    frequency_hz: float = 8.e6
    plasma_coefficient: float = 80.61638587963631
    field_suv_T: tuple = (-3.172253658153685e-5, 1.1581912369439812e-11,
                          3.1916777293970675e-5)
    x_at_window: float = .2
    x_slope_per_km: float = .02
    period_u_m: float = 500.
    period_v_m: float = 600.
    carrier_u_over_k0: float = .4
    carrier_v_over_k0: float = .03
    vacuum_height_km: float = 200.
    uniform_plasma_km: float = 30.
    irregularity_thickness_m: float = 120.
    irregularity_fraction: float = .05
    source_radius_m: float = 260.
    receiver_radius_m: float = 260.
    source_power_per_cell_W: float = 1.
    reflector_buffer_km: float = .8
    reflector_step_m: float = 20.
    earth_radius_km: float = 6371.


def _state_matrix(group):
    scale = np.array([1., 1., ETA0_OHM, ETA0_OHM])
    return scale[:, None] * np.column_stack([p.state for p in group])


def _interface(vacuum, plasma):
    vf, vb = _state_matrix(vacuum.forward), _state_matrix(vacuum.backward)
    pf, pb = _state_matrix(plasma.forward), _state_matrix(plasma.backward)
    return np.linalg.solve(np.column_stack((vb, -pf)), np.column_stack((-vf, pb)))


def _insert_block(matrix, block, index, m):
    where = np.r_[np.arange(2*index, 2*index+2), m + np.arange(2*index, 2*index+2)]
    matrix[np.ix_(where, where)] = block


def _transmission(ports, distance_m):
    forward = np.diag([np.exp(1j * p.k_suv_rad_m[0] * distance_m)
                       for p in ports.forward])
    backward = np.diag([np.exp(-1j * p.k_suv_rad_m[0] * distance_m)
                        for p in ports.backward])
    z = np.zeros((2, 2), complex)
    return np.block([[z, backward], [forward, z]])


def _reflection_in_window_gauge(result, actual_ports):
    reference = result["ports"]
    ref = np.column_stack((_state_matrix(reference.forward), _state_matrix(reference.backward)))
    actual = np.column_stack((_state_matrix(actual_ports.forward), _state_matrix(actual_ports.backward)))
    conversion = np.linalg.solve(ref, actual)
    leakage = max(np.linalg.norm(conversion[:2, 2:]), np.linalg.norm(conversion[2:, :2]))
    if leakage > 1.e-9:
        raise ValueError("reflector and window ports are not the same physical medium")
    return np.linalg.solve(conversion[2:, 2:], result["R"] @ conversion[:2, :2])


def _close(S, R, incoming):
    m = len(incoming)
    rhs = R @ (S[m:, :m] @ incoming)
    operator = np.eye(m) - R @ S[m:, m:]
    upper_in = np.linalg.solve(operator, rhs)
    output = S[:m, :m] @ incoming + S[:m, m:] @ upper_in
    residual = np.linalg.norm(operator @ upper_in - rhs) / max(np.linalg.norm(rhs), 1.e-30)
    return output, float(residual)


def _template(indices, periods, radius, carrier, offset, power=1.):
    q = 2 * np.pi * indices / np.asarray(periods)
    weight = np.exp(-.25 * radius**2 * np.sum(q*q, axis=1))
    weight = weight * np.exp(-1j * ((q + carrier) @ offset))
    result = np.zeros((len(indices), 2), complex)
    result[:, 0] = weight  # TE in the vacuum ground plane
    result = result.ravel()
    return result * np.sqrt(power / np.vdot(result, result).real)


def _field(coefficients, ports, tangent_k, periods, *, direction, size=48):
    u, v = midpoint_grid(periods, size)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    coordinates = np.column_stack((uu.ravel(), vv.ravel()))
    electric = np.zeros((len(coordinates), 3), complex)
    magnetic = np.zeros_like(electric)
    amplitudes = coefficients.reshape(-1, 2) / np.sqrt(np.prod(periods))
    for i, group in enumerate(ports):
        phase = np.exp(1j * (coordinates @ tangent_k[i]))[:, None]
        modes = getattr(group, direction)
        electric += phase * sum(amplitudes[i, j] * p.electric_suv for j, p in enumerate(modes))
        magnetic += phase * sum(amplitudes[i, j] * p.magnetic_suv for j, p in enumerate(modes))
    return u, v, electric.reshape(size, size, 3), magnetic.reshape(size, size, 3)


def _build(case, n, cache):
    f, coefficient = case.frequency_hz, case.plasma_coefficient
    k0 = 2*np.pi*f/c
    field = np.asarray(case.field_suv_T, float)
    ne0 = case.x_at_window * f*f/coefficient
    gradient = case.x_slope_per_km * f*f/coefficient
    periods = np.array([case.period_u_m, case.period_v_m])
    carrier = k0*np.array([case.carrier_u_over_k0, case.carrier_v_over_k0])
    modes = np.arange(-(n//2), n//2+1)
    indices = np.array([(i, j) for i in modes for j in modes])
    provider = _UniformProvider(case.earth_radius_km, ne0)
    model = RefractiveIndexAH3DECEF(
        provider, earth_radius_km=case.earth_radius_km, freq_MHz=f/1.e6,
        wave_mode="O", geomagnetic_provider=ConstantGeomagneticField3D(field),
        plasma_coefficient=coefficient, integration_profile="L2", **ONEWAY_AH_FD_SETTINGS)
    z_win = case.vacuum_height_km + case.uniform_plasma_km
    entrance = np.array([case.earth_radius_km + z_win, 0., 0.])
    medium = MediumSnapshot.from_ah_model(model, entrance, 0.)
    window = prepare_windows(model, medium, entrance, np.eye(3),
                             case.irregularity_thickness_m, periods, indices, 0.,
                             carrier_kuv_rad_m=carrier)
    sample_size = 2*n + 1
    uu, vv = midpoint_grid(periods, sample_size)
    density = ne0 * (1. + case.irregularity_fraction * (
        np.cos(2*np.pi*uu[:, None]/periods[0])
        + .6*np.cos(2*np.pi*vv[None, :]/periods[1])))
    background = solve_galerkin_slab(window, medium, np.full_like(density, ne0))
    disturbed = solve_galerkin_slab(window, medium, density)
    zero_disturbance = solve_galerkin_slab(
        window, medium, ne0 * (1. + 0. * (density / ne0 - 1.)))
    m = 2*len(indices)
    S_interface = np.zeros((2*m, 2*m), complex)
    S_uniform = np.zeros_like(S_interface)
    R = np.zeros((m, m), complex)
    vac_phase_up = np.empty(m, complex)
    vac_phase_down = np.empty(m, complex)
    vac_ports = []
    turns = []
    vacuum = MediumSnapshot(f, 0., np.array([case.earth_radius_km, 0., 0.]), 0., field,
                            0., coefficient, case.earth_radius_km, COORDINATE_MODEL, .02)
    for i, (pair, kt, slab) in enumerate(zip(indices, window["tangent_k_rad_m"], window["slabs"])):
        vacuum_port = modal_ports(vacuum, np.eye(3), *kt)
        vac_ports.append(vacuum_port)
        _insert_block(S_interface, _interface(vacuum_port, slab.left_ports), i, m)
        _insert_block(S_uniform, _transmission(slab.left_ports, case.uniform_plasma_km*1000.), i, m)
        sl = slice(2*i, 2*i+2)
        vac_phase_up[sl] = np.exp(1j*np.array([p.k_suv_rad_m[0] for p in vacuum_port.forward])
                                  * case.vacuum_height_km*1000.)
        vac_phase_down[sl] = np.exp(-1j*np.array([p.k_suv_rad_m[0] for p in vacuum_port.backward])
                                    * case.vacuum_height_km*1000.)
        key = tuple(pair)
        if key not in cache:
            args = (f, *kt, ne0, gradient, field[2], coefficient)
            result = layered_reflection_operator(
                *args, B_suv_T=field, start_height_km=0.,
                evanescent_buffer_km=case.reflector_buffer_km, step_m=case.reflector_step_m)
            cache[key] = result
            print(f"reflector bin {key}: {len(cache)}", flush=True)
        result = cache[key]
        R[sl, sl] = _reflection_in_window_gauge(result, slab.right_ports)
        turns.append(result["turn_heights_km"])
    prefix = _redheffer(S_interface, S_uniform)
    return {"indices": indices, "periods": periods, "carrier": carrier, "window": window,
            "vac_ports": vac_ports, "vacuum_up": vac_phase_up, "vacuum_down": vac_phase_down,
            "S_bg": _redheffer(prefix, background), "S_total": _redheffer(prefix, disturbed),
            "S_zero": _redheffer(prefix, zero_disturbance),
            "R": R, "ne0": ne0, "gradient": gradient, "density": density,
            "turn_heights_km": np.asarray(turns), "interface": S_interface}


def _responses(case, data, rx_offset):
    source = _template(data["indices"], data["periods"], case.source_radius_m,
                       data["carrier"], np.zeros(2), case.source_power_per_cell_W)
    receiver = _template(data["indices"], data["periods"], case.receiver_radius_m,
                         data["carrier"], rx_offset)
    incident = data["vacuum_up"] * source
    bg, bg_residual = _close(data["S_bg"], data["R"], incident)
    total, total_residual = _close(data["S_total"], data["R"], incident)
    bg, total = data["vacuum_down"] * bg, data["vacuum_down"] * total
    return {"source": source, "receiver": receiver, "background": bg, "total": total,
            "H_bg": np.vdot(receiver, bg), "H_total": np.vdot(receiver, total),
            "H_delta": np.vdot(receiver, total-bg),
            "feedback_residual": max(bg_residual, total_residual)}


def _pick_receiver(case, data):
    zero = _responses(case, data, np.zeros(2))
    offsets_u = np.linspace(-data["periods"][0]/2, data["periods"][0]/2, 48, endpoint=False)
    offsets_v = np.linspace(-data["periods"][1]/2, data["periods"][1]/2, 48, endpoint=False)
    best, location = -1., None
    for u in offsets_u:
        for v in offsets_v:
            receiver = _template(data["indices"], data["periods"], case.receiver_radius_m,
                                 data["carrier"], np.array([u, v]))
            value = abs(np.vdot(receiver, zero["background"]))
            if value > best:
                best, location = value, np.array([u, v])
    return location


def run_ground_periodic(case=None):
    case = GroundPeriodicCase() if case is None else case
    start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    cache = {}
    coarse = _build(case, 3, cache)
    rx_offset = _pick_receiver(case, coarse)
    coarse_response = _responses(case, coarse, rx_offset)
    fine = _build(case, 5, cache)
    response = _responses(case, fine, rx_offset)
    fields = {}
    for name, coeff, direction in (("source", response["source"], "forward"),
                                    ("receiver", response["receiver"], "backward"),
                                    ("background", response["background"], "backward"),
                                    ("total", response["total"], "backward")):
        u, v, electric, magnetic = _field(coeff, fine["vac_ports"],
                                         fine["window"]["tangent_k_rad_m"],
                                         fine["periods"], direction=direction)
        fields[name+"_electric_V_m"] = electric
        fields[name+"_magnetic_A_m"] = magnetic
    area = float(np.prod(fine["periods"]))
    def signed_flux(e, h):
        return .5*np.real(np.cross(e, np.conj(h))[..., 0])
    def overlap(ea, ha, eb, hb):
        return -.25*area*np.mean((np.cross(np.conj(ea), hb)
                                  + np.cross(eb, np.conj(ha)))[..., 0])
    physical_H = overlap(fields["receiver_electric_V_m"], fields["receiver_magnetic_A_m"],
                         fields["background_electric_V_m"], fields["background_magnetic_A_m"])
    source_phase = np.exp(1j*.73)
    upper = fine["vacuum_up"] * response["source"]
    zero_out, _ = _close(fine["S_zero"], fine["R"], upper)
    zero_H = np.vdot(response["receiver"], fine["vacuum_down"] * zero_out)
    phase_out, _ = _close(fine["S_total"], fine["R"], source_phase*upper)
    scaled_out, _ = _close(fine["S_total"], fine["R"], np.sqrt(1000.)*upper)
    phase_H = np.vdot(response["receiver"], fine["vacuum_down"]*phase_out)
    scaled_H = np.vdot(response["receiver"], fine["vacuum_down"]*scaled_out)
    def relative(a, b):
        return float(abs(a-b)/max(abs(b), 1.e-30))
    metrics = {
        "source_power_W": area*float(np.mean(signed_flux(fields["source_electric_V_m"],
                                                          fields["source_magnetic_A_m"]))),
        "receiver_template_inward_power_W": -area*float(np.mean(signed_flux(
            fields["receiver_electric_V_m"], fields["receiver_magnetic_A_m"]))),
        "max_feedback_residual": response["feedback_residual"],
        "energy_residual_W": abs(np.vdot(response["total"], response["total"]).real
                                 - case.source_power_per_cell_W),
        "field_overlap_relative": relative(physical_H, response["H_bg"]),
        "source_phase_relative": relative(phase_H, source_phase*response["H_total"]),
        "source_power_1000_relative": relative(abs(scaled_H)**2, 1000.*abs(response["H_total"])**2),
        "zero_perturbation_delta": abs(zero_H - response["H_bg"]),
        "delta_identity_absolute": abs(response["H_delta"] -
                                       (response["H_total"] - response["H_bg"])),
        "grid_3_to_5_background_relative": relative(coarse_response["H_bg"], response["H_bg"]),
        "grid_3_to_5_delta_relative": relative(coarse_response["H_delta"], response["H_delta"]),
    }
    np.savez_compressed(OUT/"ground_periodic_fields.npz", **fields, u_m=u, v_m=v,
                        basis_suv_ecef=REFERENCE_BASIS_SUV_ECEF,
                        plane_normal_ecef=REFERENCE_BASIS_SUV_ECEF[:, 0],
                        ground_origin_ecef_km=case.earth_radius_km*REFERENCE_BASIS_SUV_ECEF[:, 0],
                        window_origin_ecef_km=(case.earth_radius_km + case.vacuum_height_km
                                               + case.uniform_plasma_km)*REFERENCE_BASIS_SUV_ECEF[:, 0],
                        area_m2=area, receiver_offset_uv_m=rx_offset,
                        indices=fine["indices"], tangent_k_rad_m=fine["window"]["tangent_k_rad_m"],
                        source_coefficients=response["source"], receiver_coefficients=response["receiver"],
                        background_coefficients=response["background"], total_coefficients=response["total"],
                        H_bg=response["H_bg"], H_total=response["H_total"], H_delta=response["H_delta"],
                        reflection_blocks=fine["R"], turn_heights_km=fine["turn_heights_km"])
    def complex_json(value):
        return {"real": float(value.real), "imag": float(value.imag), "abs": float(abs(value))}
    summary = {"scope": "controlled planar 1 W per periodic cell; not an isolated antenna or 85-degree spherical case",
               "case": asdict(case), "receiver_offset_uv_m": rx_offset.tolist(),
               "H_bg": complex_json(response["H_bg"]), "H_total": complex_json(response["H_total"]),
               "H_delta": complex_json(response["H_delta"]),
               "P_rx_background_W": float(abs(response["H_bg"])**2),
               "P_rx_total_W": float(abs(response["H_total"])**2),
               "P_rx_increment_coherent_W": float(abs(response["H_total"])**2-abs(response["H_bg"])**2),
               "metrics": metrics, "runtime_s": time.perf_counter()-start}
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    run_ground_periodic()
