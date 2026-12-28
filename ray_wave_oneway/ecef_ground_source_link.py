"""Ground-source to AH natural-section matching for the S4r Chapman case.

The lower Chapman atmosphere is replaced by vacuum only after a numerical
bound on its phase delay is evaluated. This module produces the common source
and nine O-branch ray histories; it does not calculate a scattered response.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.constants import c

from models.dispersion_ah import appleton_hartree_roots
from models.ne_provider_geocentric import ChapmanGeocentricNeProvider3D
from models.ray_tracer_ah_3d_ecef import group_velocity_ah3d_ecef, trace_ray_ah3d_ecef
from models.vector_pe_3d import ETA0_OHM
from .ecef_natural_gaussian import trace_natural_rays
from .ecef_selected_mode import selected_forward_mode
from .ground_source import VectorVacuumSource
from .ground_source_config import GroundSourceCase
from .ground_source_oblique import evaluate_at_ecef
from .local_wave import MediumSnapshot, modal_ports
from .parameterized_incident import _model
from .parameterized_incident_config import ParameterizedIncidentCase


OUT = Path(__file__).resolve().parents[1]/"output2/ray_wave_oneway/s4/s4r_ground_link"
MATCH_HEIGHT_KM = 190.
SOURCE_RADIUS_M = 5000.


def controlled_model(frequency_mhz=8., provider=None):
    case = replace(ParameterizedIncidentCase(), frequency_mhz=float(frequency_mhz), elevation_deg=70.)
    if provider is None:
        provider = ChapmanGeocentricNeProvider3D(
            case.earth_radius_km, foF2_MHz=case.fof2_mhz,
            hmF2_km=case.hmf2_km, ymF2_km=case.ymf2_km)
    return case, _model(case, provider, "O")


def _basis(normal):
    normal = np.asarray(normal, float)/np.linalg.norm(normal)
    u = np.array([0., 1., 0.])-normal*normal[1]
    u /= np.linalg.norm(u)
    return np.column_stack((normal, u, np.cross(normal, u)))


def _normal(model, position, wavevector, time_s):
    velocity = group_velocity_ah3d_ecef(np.r_[position, wavevector, 0.], model, t=time_s)
    return velocity/np.linalg.norm(velocity)


def _state(field, basis):
    e, h = basis.T@field[:3], basis.T@field[3:]
    return np.r_[e[1:], ETA0_OHM*h[1:]]


def _low_layer_bound(model, point, direction, tx_plane_point, tx_plane_normal,
                     axes, radius_m, time_s):
    """Numerical straight-ray phase bound at center and four aperture offsets.

    This is a finite-aperture diagnostic for this smooth control, not a global
    bound on arbitrary Ne backgrounds or on arbitrary off-axis spectra.
    """
    k0 = 2.*np.pi*model.freq_MHz*1.e6/c
    field = model.geomagnetic_provider.get_B_ecef_T(point, t=time_s)
    bh = field/np.linalg.norm(field)
    gyro = 27_992_489_872.333*np.linalg.norm(field)/1.e6
    phase = []
    for uv in ((0., 0.), (2., 0.), (-2., 0.), (0., 2.), (0., -2.)):
        end = point + axes@np.asarray(uv)*radius_m/1000.
        distance = np.dot(end-tx_plane_point, tx_plane_normal)/np.dot(direction, tx_plane_normal)
        if distance <= 0.:
            raise ValueError("low-layer ray does not meet the ground tangent plane")
        lengths = np.linspace(0., distance*1000., max(5, int(distance*2.)+1))
        start = end-direction*distance
        changes = []
        for length in lengths:
            pos = start+direction*length/1000.
            ne = model.provider.get_Ne_ecef(pos, model.earth_radius_km, t=time_s)
            roots = appleton_hartree_roots(2.*np.pi*model.freq_MHz*1.e6, ne,
                    direction, bh, gyro, plasma_coefficient=model.plasma_coefficient)
            changes.append([abs(np.sqrt(roots[name].real)-1.) for name in ("O", "X")])
        phase.append(k0*np.trapezoid(np.asarray(changes), lengths, axis=0))
    return np.asarray(phase)


def prepare_ground_source_and_rays():
    case, model = controlled_model()
    print("S4r-b tracing ECEF reference", flush=True)
    ref = trace_ray_ah3d_ecef(model, tx_lat_deg=case.tx_lat_deg,
        tx_lon_deg=case.tx_lon_deg, tx_height_km=0., elevation_deg=case.elevation_deg,
        bearing_deg=case.bearing_deg, h_stop_km=500., max_path_km=1600., profile="research")
    if ref["termination_status"] != "ground":
        raise RuntimeError("controlled AH reference did not return to ground")
    positions = ref["trajectory_ecef_km"]
    wavevectors = ref["wavevector_ecef_km^-1"]
    heights = np.linalg.norm(positions, axis=1)-case.earth_radius_km
    apex = int(np.argmax(heights))
    first = int(np.argmin(abs(heights[:apex]-MATCH_HEIGHT_KM)))
    last = apex+int(np.argmin(abs(heights[apex:]-MATCH_HEIGHT_KM)))
    start, target = positions[first], positions[last]
    n0 = _normal(model, start, wavevectors[first], case.medium_time_s)
    n1 = _normal(model, target, wavevectors[last], case.medium_time_s)
    basis = _basis(n0)
    snapshot = MediumSnapshot.from_ah_model(model, start, case.medium_time_s)
    ref_tangent = basis[:, 1:].T@wavevectors[first]/1000.
    o_mode, gap = selected_forward_mode(snapshot, basis, ref_tangent, "O")

    source_case = GroundSourceCase(incident=case, gaussian_radius_m=SOURCE_RADIUS_M)
    # A fixed physical TE/TM vector is chosen at TX to launch the O polarization
    # of this controlled low-density matching section. Its complex components
    # are not fitted to a receiver measurement.
    elevation = np.deg2rad(case.elevation_deg)
    ground_basis = np.column_stack(([1., 0., 0.], [0., 0., 1.], [0., -1., 0.]))
    te = ground_basis@np.array([0., 0., 1.])
    tm = ground_basis@np.array([np.cos(elevation), -np.sin(elevation), 0.])
    polarization = np.array([np.vdot(te, o_mode.electric_ecef),
                             np.vdot(tm, o_mode.electric_ecef)])
    source = VectorVacuumSource(source_case, polarization=polarization)
    evaluated = evaluate_at_ecef(source, start[None, :], basis[:, 1:])
    if not evaluated["phase_valid"][0]:
        raise ValueError("source field phase is undefined at AH matching point")
    tangent = evaluated["phase_gradient_transverse_rad_m"][0]
    z0 = (evaluated["phase_hessian_transverse_rad_m2"][0]
          - 1j*evaluated["log_amplitude_hessian_transverse_m2"][0])
    if np.min(np.linalg.eigvalsh(z0.imag)) <= 0.:
        raise ValueError("actual source curvature is not a localized Gaussian")

    o_mode, gap = selected_forward_mode(snapshot, basis, tangent, "O")
    x_mode, _ = selected_forward_mode(snapshot, basis, tangent, "X")
    ports = modal_ports(snapshot, basis, *tangent)
    modes = (o_mode, x_mode, *ports.backward)
    matrix = np.column_stack([_state(np.r_[p.electric_ecef, p.magnetic_ecef], basis)
                              for p in modes])
    field = np.r_[evaluated["electric_ecef_V_m"][0], evaluated["magnetic_ecef_A_m"][0]]
    coefficients = np.linalg.solve(matrix, _state(field, basis))
    area = np.pi/np.sqrt(np.linalg.det(z0.imag))
    o_power = float(abs(coefficients[0])**2*area)
    mode_fraction = abs(coefficients[:2])**2/np.sum(abs(coefficients[:2])**2)
    bound = _low_layer_bound(model, start, n0, source.origin_ecef_km,
                             ground_basis[:, 0], basis[:, 1:], SOURCE_RADIUS_M,
                             case.medium_time_s)
    if np.max(bound) > .01:
        raise ValueError("low-layer vacuum phase approximation exceeds 0.01 rad")
    OUT.mkdir(parents=True, exist_ok=True)
    details = {"scope": "controlled Chapman ground source and O branch; no RX/scatter yet",
        "frequency_mhz": case.frequency_mhz, "source_power_W": source_case.source_power_W,
        "source_radius_m": SOURCE_RADIUS_M, "source_spectral_power_W": source.spectral_power_W,
        "match_height_km": float(heights[first]), "exit_height_km": float(heights[last]),
        "peak_height_km": float(heights[apex]), "mode_gap_rad_m": float(gap),
        "source_power_O_W": o_power, "forward_power_fractions_O_X": mode_fraction.tolist(),
        "backward_amplitude_relative": float(np.linalg.norm(coefficients[2:])/
                                             np.linalg.norm(coefficients[:2])),
        "phase_bound_O_X_rad_at_center_and_two_radii": bound.tolist(),
        "source_log_amplitude_gradient_transverse_m":
            evaluated["log_amplitude_gradient_transverse_m"][0].tolist(),
        "initial_Z_real_rad_m2": z0.real.tolist(), "initial_Z_imag_rad_m2": z0.imag.tolist(),
        "source_polarization_TE_TM": [[float(z.real), float(z.imag)] for z in source.polarization]}
    (OUT/"source_summary.json").write_text(json.dumps(details, indent=2, allow_nan=False), encoding="utf-8")
    print(f"S4r-b source matched: O={o_power:.6g} W, X fraction={mode_fraction[1]:.3g}", flush=True)

    rays = trace_natural_rays(model, start, basis, tangent, target, n1, "O",
                              momentum_step_rad_m=2.e-5, max_path_km=600.,
                              medium_time_s=case.medium_time_s)
    arrays = {"start_ecef_km": start, "target_ecef_km": target, "input_basis": basis,
              "output_normal": n1, "source_Z": z0, "source_coefficient_O": coefficients[0],
              "source_O_power_W": o_power, "source_polarization": source.polarization,
              "source_field_ecef": field, "source_tangent_rad_m": tangent,
              "reference_position_ecef_km": positions, "reference_k_ecef_rad_km": wavevectors}
    for i, ray in enumerate(rays):
        for name in ("path_km", "trajectory_ecef_km", "wavevector_ecef_rad_km",
                     "group_time_s", "action_rad", "max_normalized_dispersion_residual"):
            arrays[f"ray_{i}_{name}"] = ray[name]
    np.savez_compressed(OUT/"source_and_rays.npz", **arrays)
    print("S4r-b source and nine AH rays saved", flush=True)
    return details


def load_ground_rays(path=OUT/"source_and_rays.npz"):
    with np.load(path) as saved:
        arrays = {name: saved[name] for name in saved.files}
    rays = []
    for i in range(9):
        ray = {name: arrays[f"ray_{i}_{name}"] for name in
               ("path_km", "trajectory_ecef_km", "wavevector_ecef_rad_km",
                "group_time_s", "action_rad", "max_normalized_dispersion_residual")}
        ray["termination_status"] = "receiver_plane_crossed"
        rays.append(ray)
    return arrays, rays
