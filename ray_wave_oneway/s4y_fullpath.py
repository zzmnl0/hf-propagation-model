"""S4y full-medium ground-source to fixed-receiver transport.

All coordinates are ECEF kilometres, local transverse coordinates are metres,
and wavevectors are radians/metre unless a field explicitly names another unit.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
from types import MethodType

import numpy as np
from scipy.constants import c

from models.geomagnetic_field_3d import GYRO_MHZ_PER_T
from models.ray_tracer_ah_3d_ecef import project_dispersion_ah3d_ecef
from models.vector_pe_3d import ETA0_OHM, cold_plasma_dielectric_tensor, dielectric_tensor_local
from .ah_adapter import trace_to_plane
from .ecef_ground_source_link import OUT as LEGACY_SOURCE_OUT, controlled_model, load_ground_rays
from .ecef_ground_source_design import _o_spectral_polarization
from .full_path_validation import _model, PH_C, PH_G
from .ground_source import VectorVacuumSource
from .ground_source_config import GroundSourceCase
from .local_wave import MediumSnapshot, _make_mode, modal_ports
from .ecef_natural_gaussian import sample_natural_gaussian
from .ecef_selected_mode import selected_forward_mode
from .ecef_tid_ground import _window_index
from .ecef_actual_field_integral import propagate_to_section
from .ecef_receiver_integral import grid_integral
from .ecef_tid05_corrected import corrected_screen
from .ray_bundle_transport import align_phase, field_vector
from .s4y_receiver import fixed_receiver, forward_receiver_kernel


OUT = Path(__file__).resolve().parents[1] / "output2/ray_wave_oneway/s4/s4y_fullpath"
CASES = {"smooth": 0., "tid01": .01, "tid05": .05}


def acceptance(z, error):
    """Apply the existing 5% / low-power absolute-error contract."""
    low_power = abs(z)**2 < 1.e-8
    threshold = 5.e-6 if low_power else .05*abs(z)
    return {"estimated_error_abs": float(error), "threshold_abs": float(threshold),
            "low_power": bool(low_power), "pass": bool(error <= threshold)}


def _case_model(name, frequency_mhz=8.):
    if abs(float(frequency_mhz)-8.) < 1.e-12:
        return _model(CASES[name])
    if name != "smooth":
        raise ValueError("current wideband experiment is defined for the smooth background")
    case, model = controlled_model(float(frequency_mhz))
    model.plasma_coefficient = PH_C
    original_field = model._magnetic_field
    def matched_field(self, point, t=0.):
        gyro, direction = original_field(point, t=t)
        return gyro*(PH_G/GYRO_MHZ_PER_T), direction
    model._magnetic_field = MethodType(matched_field, model)
    return case, model, None


def _frequency_tag(frequency_mhz):
    return "" if abs(float(frequency_mhz)-8.) < 1.e-12 else f"_f{int(round(float(frequency_mhz)*1.e6))}"


def frozen_fullpath_contract():
    """Load frozen source/RX/body geometry without propagating through vacuum."""
    arrays, _ = load_ground_rays()
    contract_path = OUT.parent / "s4s_wideband" / "physical_contract.npz"
    with np.load(contract_path, allow_pickle=False) as f:
        frozen = {key: f[key].copy() for key in f.files}
    with np.load(LEGACY_SOURCE_OUT / "background_fine.npz", allow_pickle=False) as f:
        anchor_field = f["fields_ecef"][0, 0].copy()
    rx = {"center_ecef_km": frozen["receiver_center_ecef_km"],
          "basis_ecef": frozen["receiver_basis_ecef"],
          "template_ecef": frozen["receiver_template_ecef"],
          "carrier_tangent_rad_m": frozen["receiver_carrier_tangent_rad_m"],
          "radius_m": float(frozen["receiver_radius_m"])}
    body = {"center_ecef_km": frozen["body_center_ecef_km"],
            "longitudinal_ecef": frozen["body_longitudinal_ecef"],
            "parallel_ecef": frozen["body_parallel_ecef"],
            "perpendicular_ecef": frozen["body_perpendicular_ecef"]}
    return {"arrays": arrays, "beam": {"fields_ecef": anchor_field[None, None, :]},
            "body": body, "rx": rx, "reference_delay_s": float(frozen["reference_delay_s"])}


def ground_source(case, frozen_contract, model=None):
    """Construct the frozen physical source, evaluated only at its aperture."""
    arrays = frozen_contract["arrays"]
    ratio = case.frequency_mhz/8.
    z8, l8 = arrays["source_Z_ground"], arrays["source_linear"]
    kwargs = dict(polarization=arrays["source_polarization"],
                  initial_complex_hessian_rad_m2=ratio*z8.real+1j*z8.imag,
                  initial_linear_rad_m=ratio*l8.real+1j*l8.imag)
    source_case = GroundSourceCase(incident=case)
    if abs(ratio-1.) < 1.e-12:
        polarization = arrays["source_spectral_polarization"]
    else:
        if model is None:
            raise ValueError("a same-frequency AH model is required for the fixed source")
        prototype = VectorVacuumSource(source_case, **kwargs)
        raw = MediumSnapshot.from_ah_model(model, arrays["start_ecef_km"], case.medium_time_s)
        snapshot = replace(raw, B_ecef_T=raw.B_ecef_T*(PH_G/GYRO_MHZ_PER_T))
        polarization = _o_spectral_polarization(prototype, snapshot, arrays["input_basis"],
                                                 ratio*arrays["source_tangent_rad_m"])
        overlap = np.sum(arrays["source_spectral_polarization"].conj()*polarization, axis=-1)
        if np.any(abs(overlap) < 1.e-10):
            raise ValueError("fixed-frequency source O spectrum has no continuous gauge")
        polarization *= np.exp(-1j*np.angle(overlap))[..., None]
    return VectorVacuumSource(source_case, spectral_polarization=polarization, **kwargs)


def _unit_x_susceptibility(snapshot):
    """Analytic d(epsilon)/dX at actual B; this does not alter the medium Ne."""
    b_effective = snapshot.B_ecef_T * (PH_G/GYRO_MHZ_PER_T)
    unit_x_density = snapshot.frequency_hz**2 / snapshot.plasma_coefficient
    return (cold_plasma_dielectric_tensor(snapshot.omega, unit_x_density, b_effective,
                snapshot.collision_s, plasma_coefficient=snapshot.plasma_coefficient)
            - np.eye(3))


def _limiting_electric_pair(khat_ecef, susceptibility_ecef, reference_ecef):
    """O/X polarization in the actual low-Ne limit with a reference O gauge."""
    k = np.asarray(khat_ecef, float)
    k = k/np.linalg.norm(k, axis=-1, keepdims=True)
    axis = np.zeros_like(k)
    axis[..., 0] = 1.
    alternate = np.abs(k[..., 0]) > .9
    axis[alternate] = (0., 1., 0.)
    e1 = np.cross(k, axis)
    e1 /= np.linalg.norm(e1, axis=-1, keepdims=True)
    e2 = np.cross(k, e1)
    basis = np.stack((e1, e2), axis=-1)
    restricted = np.einsum("...ia,ij,...jb->...ab", basis, susceptibility_ecef, basis)
    restricted = .5*(restricted+np.swapaxes(restricted.conj(), -1, -2))
    eigenvalues, eigenvectors = np.linalg.eigh(restricted)
    candidates = np.einsum("...ia,...ab->...ib", basis, eigenvectors)
    overlap = np.einsum("i,...ij->...j", np.asarray(reference_ecef[:3]).conj(), candidates)
    choice = np.argmax(np.abs(overlap), axis=-1)
    ordinary = np.take_along_axis(candidates, choice[..., None, None], axis=-1)[..., 0]
    extraordinary = np.take_along_axis(candidates, (1-choice)[..., None, None], axis=-1)[..., 0]
    gauge = np.take_along_axis(overlap, choice[..., None], axis=-1)[..., 0]
    if np.any(np.abs(gauge) < 1e-12):
        raise ValueError("low-density O polarization cannot be continued from the reference")
    ordinary *= np.exp(-1j*np.angle(gauge))[..., None]
    return ordinary, extraordinary, eigenvalues


def physical_aperture(case, model, source, reference_field, *, n=51, half_width_m=12000.):
    """Project every fixed physical source spectrum component at the ground plane."""
    if n < 5 or n % 2 != 1 or half_width_m <= 0.:
        raise ValueError("source aperture grid must be odd and positive")
    snapshot = MediumSnapshot.from_ah_model(model, source.origin_ecef_km, case.medium_time_s)
    susceptibility = _unit_x_susceptibility(snapshot)
    k_ecef = np.einsum("ij,...j->...i", source.basis_ecef, source.k_hat)
    # Forbidden components have zero spectral amplitude; use a harmless unit
    # direction solely when constructing their unused polarization basis.
    k_ecef = np.where(source.allowed[..., None], k_ecef, source.basis_ecef[:, 0])
    ordinary, extraordinary, _ = _limiting_electric_pair(k_ecef, susceptibility, reference_field)
    e_ecef = np.einsum("ij,...j->...i", source.basis_ecef, source.e_spectrum)
    factor = np.sqrt(np.maximum(source.k_hat[..., 0], 0.)/(2.*ETA0_OHM))
    o_spectrum = np.einsum("...i,...i->...", ordinary.conj(), e_ecef)*factor
    x_spectrum = np.einsum("...i,...i->...", extraordinary.conj(), e_ecef)*factor
    o_spectrum = np.where(source.allowed, o_spectrum, 0.)
    x_spectrum = np.where(source.allowed, x_spectrum, 0.)
    o_full = source._inverse(o_spectrum)
    x_full = source._inverse(x_spectrum)
    o_power = float(np.sum(np.abs(o_full)**2)*source.spacing_m**2)
    x_power = float(np.sum(np.abs(x_full)**2)*source.spacing_m**2)
    center = source.case.grid_size//2
    center_value = o_full[center, center]
    if abs(center_value) < 1.e-14:
        raise ValueError("O-component of the physical source is zero at its center")
    du = source._inverse(1j*source.qu*o_spectrum)[center, center]/center_value
    dv = source._inverse(1j*source.qv*o_spectrum)[center, center]/center_value
    duu = source._inverse(-source.qu**2*o_spectrum)[center, center]/center_value-du*du
    duv = source._inverse(-source.qu*source.qv*o_spectrum)[center, center]/center_value-du*dv
    dvv = source._inverse(-source.qv**2*o_spectrum)[center, center]/center_value-dv*dv
    z0 = -1j*np.array([[duu, duv], [duv, dvv]])
    tangent = np.array([source.carrier_ku+du.imag, dv.imag])
    axis = np.linspace(-half_width_m, half_width_m, n)
    u, v = np.meshgrid(axis, axis, indexing="ij")
    q = np.stack((u, v), axis=-1)
    if half_width_m >= min(-source.x_m[0], source.x_m[-1]):
        raise ValueError("physical aperture extends beyond the sampled source plane")
    spectral_axis = 2.*np.pi*np.fft.fftfreq(source.case.grid_size, d=source.spacing_m)
    evaluation = np.exp(1j*np.outer(axis, spectral_axis))
    envelope = evaluation @ o_spectrum @ evaluation.T / source.case.grid_size**2
    # The canonical ray carries the actual O-mode central transverse k.
    # Remove its residual linear phase from the envelope while retaining the
    # physical E/H carrier below.
    envelope *= np.exp(-1j*(q @ (tangent-np.array([source.carrier_ku, 0.]))))
    carrier = np.exp(1j*source.carrier_ku*u)
    e_local = np.stack([evaluation @ source.e_spectrum[..., i] @ evaluation.T
                        for i in range(3)], axis=-1) * carrier[..., None] / source.case.grid_size**2
    h_local = np.stack([evaluation @ source.h_spectrum[..., i] @ evaluation.T
                        for i in range(3)], axis=-1) * carrier[..., None] / source.case.grid_size**2
    electric = np.einsum("ij,...j->...i", source.basis_ecef, e_local)
    magnetic = np.einsum("ij,...j->...i", source.basis_ecef, h_local)
    spacing = float(axis[1]-axis[0])
    sampled_power = float(np.sum(np.abs(envelope)**2)*spacing**2)
    return {"coordinates_m": q, "weights_m2": np.full((n, n), spacing**2),
            "electric_ecef_V_m": electric, "magnetic_ecef_A_m": magnetic,
            "O_envelope": envelope, "source_coefficient_O": center_value,
            "source_Z": z0, "source_tangent_rad_m": tangent,
            "O_full_spectral_power_W": o_power, "X_full_spectral_power_W": x_power,
            "O_grid_power_W": sampled_power, "grid_spacing_m": spacing,
            "source_power_W": float(source.spectral_power_W),
            "spectral_power_closure_W": o_power+x_power-float(source.spectral_power_W),
            "projection": "two forward limiting polarizations of actual B; every physical spectrum component projected at source plane"}


def _continued_mode(snapshot, basis, k_ecef_rad_m, tangent, label, reference):
    """Use an AH port away from degeneracy and its analytic low-Ne limit below it."""
    matched = replace(snapshot, B_ecef_T=snapshot.B_ecef_T*(PH_G/GYRO_MHZ_PER_T))
    density_parameter = snapshot.plasma_coefficient*snapshot.Ne_m3/snapshot.frequency_hz**2
    if density_parameter > 1.e-7:
        port, gap = selected_forward_mode(matched, basis, tangent, label)
        return port, gap, False
    susceptibility = _unit_x_susceptibility(snapshot)
    khat = k_ecef_rad_m/np.linalg.norm(k_ecef_rad_m)
    ordinary, _, eigenvalues = _limiting_electric_pair(khat, susceptibility, reference)
    magnetic = np.cross(khat, ordinary)/ETA0_OHM
    e_local, h_local = basis.T@ordinary, basis.T@magnetic
    state = np.r_[e_local[1:], h_local[1:]]
    epsilon = dielectric_tensor_local(matched.epsilon(), basis)
    k_local = basis.T@k_ecef_rad_m
    port = _make_mode(label, k_local, state, epsilon, matched.omega,
                      tangent[0], tangent[1], basis)
    gap = float(abs(eigenvalues[1]-eigenvalues[0])*density_parameter
                * matched.omega/c/2.)
    return port, gap, True


def continuous_field_sampler(model, start, basis, samples, momenta, label, medium_time_s):
    """Track one O gauge along the full ray and across its eight neighbours."""
    count = len(basis)
    fields = np.empty((9, count, 6), dtype=complex)
    gaps = np.empty(count)
    anchor = None
    for j in range(count):
        position = start+samples[0, j, :3]/1000.
        snapshot = MediumSnapshot.from_ah_model(model, position, medium_time_s)
        x = snapshot.plasma_coefficient*snapshot.Ne_m3/snapshot.frequency_hz**2
        if x <= 1.e-5:
            continue
        try:
            port, gap, _ = _continued_mode(snapshot, basis[j], samples[0, j, 3:6],
                                            momenta[0, j], label, None)
        except ValueError:
            continue
        fields[0, j] = field_vector(port)
        gaps[j] = gap
        anchor = j
        break
    if anchor is None:
        raise ValueError("no finite-density O-mode anchor for low-density continuation")

    limit_count = 0
    wave_error = 0.
    for indices, previous in ((range(anchor-1, -1, -1), anchor),
                               (range(anchor+1, count), anchor)):
        prev = previous
        for j in indices:
            position = start+samples[0, j, :3]/1000.
            snapshot = MediumSnapshot.from_ah_model(model, position, medium_time_s)
            port, gap, limited = _continued_mode(snapshot, basis[j], samples[0, j, 3:6],
                                                 momenta[0, j], label, fields[0, prev])
            vector = field_vector(port)
            fields[0, j] = vector*align_phase(fields[0, prev], vector)
            gaps[j] = gap
            limit_count += int(limited)
            wave_error = max(wave_error, float(np.linalg.norm(port.k_ecef_rad_km/1000.
                                                                -samples[0, j, 3:6])))
            prev = j
    for j in range(count):
        for r in range(1, 9):
            position = start+samples[r, j, :3]/1000.
            snapshot = MediumSnapshot.from_ah_model(model, position, medium_time_s)
            port, _, limited = _continued_mode(snapshot, basis[j], samples[r, j, 3:6],
                                                momenta[r, j], label, fields[0, j])
            vector = field_vector(port)
            fields[r, j] = vector*align_phase(fields[0, j], vector)
            limit_count += int(limited)
            wave_error = max(wave_error, float(np.linalg.norm(port.k_ecef_rad_km/1000.
                                                                -samples[r, j, 3:6])))
        if (j+1) % 500 == 0 or j+1 == count:
            print("S4Y_MODE_SECTIONS", j+1, "/", count, flush=True)
    print("S4Y_MODE_CONTINUATION", "anchor", anchor, "low_density_samples", limit_count,
          "wave_error_rad_m", wave_error, flush=True)
    return fields, gaps, wave_error


def trace_full_rays(name, *, frequency_mhz=8., max_step_km=.5, neighbor_m=30., momentum_step_rad_m=2.e-5):
    """Trace the nine actual source-aperture states to the frozen RX plane."""
    if name not in CASES:
        raise ValueError(f"unknown S4y case {name}")
    started = time.perf_counter()
    reference = frozen_fullpath_contract()
    case, model, _ = _case_model(name, frequency_mhz)
    source = ground_source(case, reference, model)
    aperture = physical_aperture(case, model, source, reference["beam"]["fields_ecef"][0, 0])
    tangent = np.asarray(aperture["source_tangent_rad_m"], dtype=float)
    if not np.all(np.isfinite(tangent)):
        raise ValueError("projected physical source phase gradient is not finite")
    rx = reference["rx"]
    offsets = np.array([[0.,0.],[neighbor_m,0.],[-neighbor_m,0.],
                        [0.,neighbor_m],[0.,-neighbor_m],
                        [0.,0.],[0.,0.],[0.,0.],[0.,0.]])
    d = momentum_step_rad_m
    increments = np.array([[0.,0.],[0.,0.],[0.,0.],[0.,0.],[0.,0.],
                           [d,0.],[-d,0.],[0.,d],[0.,-d]])
    OUT.mkdir(parents=True, exist_ok=True)
    rays = []
    for i, (offset, increment) in enumerate(zip(offsets, increments)):
        position = source.origin_ecef_km + source.basis_ecef[:, 1:] @ offset / 1000.
        transverse = 1000. * (tangent + increment)
        normal_sq = model.k0**2 - float(transverse @ transverse)
        if normal_sq <= 0.:
            raise ValueError("aperture phase gradient is outside the propagating cone")
        initial_k = source.basis_ecef @ np.r_[np.sqrt(normal_sq), transverse]
        state, correction, ok = project_dispersion_ah3d_ecef(
            np.r_[position, initial_k, 0.], model, t=case.medium_time_s)
        if not ok or np.linalg.norm(source.basis_ecef[:, 1:].T @ (state[3:6]-initial_k)) > 1e-8:
            raise ValueError("source initial AH shell projection changed the physical transverse phase gradient")
        part = OUT / f"rays_projected_o_{name}{_frequency_tag(frequency_mhz)}_part{i}.npz"
        if part.exists():
            with np.load(part, allow_pickle=False) as saved:
                if (not np.allclose(saved["launch_position"], position, rtol=0, atol=1e-11)
                        or not np.allclose(saved["launch_k"], state[3:6], rtol=0, atol=1e-10)
                        or not np.allclose(saved["rx_center"], rx["center_ecef_km"], rtol=0, atol=1e-11)
                        or float(saved["max_step_km"]) != max_step_km):
                    raise ValueError(f"stale S4y ray part {part}; rebuild with a clean case output")
                ray = {key: saved[key].copy() for key in saved.files
                       if key not in ("launch_position", "launch_k", "rx_center", "max_step_km")}
                ray["termination_status"] = "receiver_plane_crossed"
        else:
            ray = trace_to_plane(model, state[:3], state[3:6], rx["center_ecef_km"],
                        rx["basis_ecef"][:, 0], max_path_km=1000., direction=1,
                        max_step_km=max_step_km, medium_time_s=case.medium_time_s)
            if ray["termination_status"] != "receiver_plane_crossed":
                raise RuntimeError(f"{name} full ray {i} did not reach the fixed RX plane")
            saved_ray = {key: ray[key] for key in ("path_km", "trajectory_ecef_km",
                         "wavevector_ecef_rad_km", "group_time_s", "action_rad",
                         "max_normalized_dispersion_residual", "endpoint_ecef_km")}
            np.savez_compressed(part, **saved_ray, launch_position=position, launch_k=state[3:6],
                                rx_center=rx["center_ecef_km"], max_step_km=max_step_km)
        rays.append(ray)
        print("S4Y_RAY", name, f"{i+1}/9", "projection_correction", correction, flush=True)
    arrays = {"source_origin_ecef_km": source.origin_ecef_km,
              "source_basis_ecef": source.basis_ecef,
              "source_tangent_rad_m": tangent,
              "rx_center_ecef_km": rx["center_ecef_km"],
              "rx_basis_ecef": rx["basis_ecef"],
              "body_center_ecef_km": reference["body"]["center_ecef_km"],
              "neighbor_m": neighbor_m, "momentum_step_rad_m": momentum_step_rad_m,
              "max_step_km": max_step_km}
    for i, ray in enumerate(rays):
        for key in ("path_km", "trajectory_ecef_km", "wavevector_ecef_rad_km",
                    "group_time_s", "action_rad", "max_normalized_dispersion_residual"):
            arrays[f"ray_{i}_{key}"] = ray[key]
    np.savez_compressed(OUT / f"rays_{name}{_frequency_tag(frequency_mhz)}.npz", **arrays)
    result = {"case": name, "frequency_mhz": frequency_mhz, "max_step_km": max_step_km,
              "source_power_W": float(aperture["source_power_W"]),
              "source_O_spectral_power_W": aperture["O_full_spectral_power_W"],
              "source_X_spectral_power_W": aperture["X_full_spectral_power_W"],
              "source_tangent_rad_m": tangent.tolist(),
              "source_origin_ecef_km": source.origin_ecef_km.tolist(),
              "rx_plane_crossing_ecef_km": rays[0]["endpoint_ecef_km"].tolist(),
              "rx_fixed_center_ecef_km": rx["center_ecef_km"].tolist(),
              "plasma_coefficient_si": PH_C, "gyro_mhz_per_t": PH_G,
              "elapsed_s": time.perf_counter()-started}
    (OUT / f"rays_{name}{_frequency_tag(frequency_mhz)}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("S4Y_RAYS_COMPLETE", name, "elapsed_s", result["elapsed_s"], flush=True)
    return result


def _load_rays(name, frequency_mhz=8., data_dir=None):
    data_dir = OUT if data_dir is None else Path(data_dir)
    path = data_dir / f"rays_{name}{_frequency_tag(frequency_mhz)}.npz"
    with np.load(path, allow_pickle=False) as f:
        arrays = {key: f[key].copy() for key in f.files}
    keys = ("path_km", "trajectory_ecef_km", "wavevector_ecef_rad_km", "group_time_s",
            "action_rad", "max_normalized_dispersion_residual")
    rays = []
    for i in range(9):
        ray = {key: arrays[f"ray_{i}_{key}"] for key in keys}
        ray["endpoint_ecef_km"] = ray["trajectory_ecef_km"][-1]
        ray["termination_status"] = "receiver_plane_crossed"
        rays.append(ray)
    return arrays, rays


def build_full_path(name, frozen_contract=None, *, source_grid=51,
                    source_half_width_m=12000., max_spacing_m=200., beam_tag="", frequency_mhz=8.,
                    data_dir=None, model_factory=None):
    """Build the physical aperture, nine rays, beam and fixed RX geometry."""
    started = time.perf_counter()
    reference = frozen_fullpath_contract() if frozen_contract is None else frozen_contract
    data_dir = OUT if data_dir is None else Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    case, model, _ = (_case_model if model_factory is None else model_factory)(name, frequency_mhz)
    source = ground_source(case, reference, model)
    aperture = physical_aperture(case, model, source, reference["beam"]["fields_ecef"][0, 0],
                                  n=source_grid, half_width_m=source_half_width_m)
    saved, rays = _load_rays(name, frequency_mhz, data_dir=data_dir)
    if (not np.allclose(saved["source_origin_ecef_km"], source.origin_ecef_km, rtol=0, atol=1e-10)
            or not np.allclose(saved["source_tangent_rad_m"], aperture["source_tangent_rad_m"], rtol=0, atol=1e-13)
            or not np.allclose(saved["rx_center_ecef_km"], reference["rx"]["center_ecef_km"], rtol=0, atol=1e-10)):
        raise ValueError("saved full-ray source or fixed receiver no longer matches the frozen contract")
    z0 = aperture["source_Z"]
    rx_normal = reference["rx"]["basis_ecef"][:, 0]
    beam = sample_natural_gaussian(model, rays, source.origin_ecef_km, source.basis_ecef,
                rx_normal, "O", power_W=aperture["O_full_spectral_power_W"],
                neighbor_m=float(saved["neighbor_m"]),
                momentum_step_rad_m=float(saved["momentum_step_rad_m"]),
                initial_hessian_rad_m2=z0.real, initial_imaginary_hessian_rad_m2=z0.imag,
                max_spacing_m=max_spacing_m, medium_time_s=case.medium_time_s,
                output_direction_cos_min=.05, transported_frame=True,
                field_sampler=continuous_field_sampler)
    ground_snapshot = MediumSnapshot.from_ah_model(model, source.origin_ecef_km, case.medium_time_s)
    k = rays[0]["wavevector_ecef_rad_km"][0]/1000.
    ordinary, _, _ = _limiting_electric_pair(k, _unit_x_susceptibility(ground_snapshot),
                                            reference["beam"]["fields_ecef"][0, 0])
    beam_e = beam["fields_ecef"][0, 0, :3]
    overlap = np.vdot(beam_e, ordinary)
    overlap_norm = float(abs(overlap)/(np.linalg.norm(beam_e)*np.linalg.norm(ordinary)))
    if overlap_norm < .99:
        raise ValueError("source spectral O basis and full-path continued O branch disagree")
    gauge = overlap/abs(overlap)
    aperture["O_envelope"] *= gauge
    aperture["source_coefficient_O"] *= gauge
    arrays = {"start_ecef_km": source.origin_ecef_km, "input_basis": source.basis_ecef,
              "output_normal": rx_normal, "source_Z": z0,
              "source_coefficient_O": aperture["source_coefficient_O"],
              "source_O_power_W": aperture["O_full_spectral_power_W"],
              "source_tangent_rad_m": aperture["source_tangent_rad_m"]}
    rx_geometry = {"center_ecef_km": reference["rx"]["center_ecef_km"],
                   "basis_ecef": reference["rx"]["basis_ecef"],
                   "template_ecef": reference["rx"]["template_ecef"],
                   "carrier_tangent_rad_m": reference["rx"]["carrier_tangent_rad_m"],
                   "radius_m": reference["rx"]["radius_m"]}
    window_index = _window_index(case, arrays, beam, reference["body"])
    np.savez_compressed(data_dir / f"beam_{name}{_frequency_tag(frequency_mhz)}{beam_tag}.npz", **beam,
                        **{f"array_{k}": v for k, v in arrays.items()})
    np.savez_compressed(data_dir / f"source_{name}{_frequency_tag(frequency_mhz)}{beam_tag}.npz", **{k: v for k, v in aperture.items()
                        if isinstance(v, (np.ndarray, float, complex))})
    print("S4Y_BEAM_COMPLETE", name, "sections", len(beam["planes_m"]),
          "source_mode_overlap", overlap_norm, "elapsed_s", time.perf_counter()-started, flush=True)
    return {"source_grid": aperture, "rays9": rays, "beam": beam, "arrays": arrays,
            "window_index": window_index, "rx_geometry": rx_geometry,
            "source_mode_overlap": overlap_norm, "case": case, "model": model,
            "reference": reference}


def _load_full_path(name, source_grid=51, source_half_width_m=12000., beam_tag="", frequency_mhz=8.,
                    data_dir=None, model_factory=None):
    reference = frozen_fullpath_contract()
    data_dir = OUT if data_dir is None else Path(data_dir)
    case, model, _ = (_case_model if model_factory is None else model_factory)(name, frequency_mhz)
    source = ground_source(case, reference, model)
    aperture = physical_aperture(case, model, source, reference["beam"]["fields_ecef"][0, 0],
                                  n=source_grid, half_width_m=source_half_width_m)
    _, rays = _load_rays(name, frequency_mhz, data_dir=data_dir)
    with np.load(data_dir / f"beam_{name}{_frequency_tag(frequency_mhz)}{beam_tag}.npz", allow_pickle=False) as f:
        beam = {key: f[key].copy() for key in f.files if not key.startswith("array_")}
        arrays = {key[6:]: f[key].copy() for key in f.files if key.startswith("array_")}
    phase = complex(arrays["source_coefficient_O"])/aperture["source_coefficient_O"]
    phase /= abs(phase)
    aperture["O_envelope"] *= phase
    aperture["source_coefficient_O"] *= phase
    return {"source_grid": aperture, "rays9": rays, "beam": beam, "arrays": arrays,
            "window_index": _window_index(case, arrays, beam, reference["body"]),
            "rx_geometry": reference["rx"], "case": case, "model": model,
            "reference": reference}


def _window_context(case, model, arrays, beam, index, selected_branch="O"):
    if selected_branch not in ("O", "X"):
        raise ValueError("selected_branch must be O or X")
    center = arrays["start_ecef_km"] + beam["samples_relative_m"][0, index, :3]/1000.
    basis = beam["basis_suv_ecef"][index]
    raw = MediumSnapshot.from_ah_model(model, center, case.medium_time_s)
    snapshot = replace(raw, B_ecef_T=raw.B_ecef_T*(PH_G/GYRO_MHZ_PER_T))
    tangent = beam["p_rad_m"][0, index]
    ports = modal_ports(snapshot, basis, *tangent)
    scale = np.array([1., 1., ETA0_OHM, ETA0_OHM])
    references = []
    for modes in (ports.forward, ports.backward):
        state = np.column_stack([scale*port.state for port in modes])
        references.append(state/np.linalg.norm(state, axis=0))
    # Match the selected central port to the E/H gauge used by the forward beam.
    central = beam["fields_ecef"][0, index]
    local_e, local_h = basis.T@central[:3], basis.T@central[3:]
    o_state = scale*np.r_[local_e[1:], local_h[1:]]
    references[0][:, 0 if selected_branch == "O" else 1] = o_state/np.linalg.norm(o_state)
    eps = dielectric_tensor_local(cold_plasma_dielectric_tensor(snapshot.omega, 1.e10,
                 snapshot.B_ecef_T, snapshot.collision_s,
                 plasma_coefficient=snapshot.plasma_coefficient), basis)
    tensor = (eps-np.eye(3))/1.e10
    magnetic = basis[:, 1:].T@snapshot.B_ecef_T
    parallel = magnetic/np.linalg.norm(magnetic)
    return {"case": case, "model": model, "background_provider": model.provider,
            "index": index, "center": center,
            "height_km": float(np.linalg.norm(center)-case.earth_radius_km),
            "basis": basis, "snapshot": snapshot, "tangent": tangent,
            "references": references, "tensor": tensor, "parallel": parallel,
            "perpendicular": np.array([-parallel[1], parallel[0]]), "selected_branch": selected_branch}


def run_case(name, *, grid=101, slices=480, source_grid=51, source_half_width_m=12000.,
             span_sigma=6., extent_factor=6., strength=.05, with_split=False, beam_tag="", frequency_mhz=8.,
             output_dir=None, data_dir=None, model_factory=None):
    """Evaluate physical source to window and fixed RX with a common forward U."""
    started = time.perf_counter()
    data_dir = OUT if data_dir is None else Path(data_dir)
    if not (data_dir / f"beam_{name}{_frequency_tag(frequency_mhz)}{beam_tag}.npz").exists():
        raise FileNotFoundError(f"missing full-path beam for {name}{beam_tag}; run the beam stage")
    path = _load_full_path(name, source_grid=source_grid, source_half_width_m=source_half_width_m,
                           beam_tag=beam_tag, frequency_mhz=frequency_mhz,
                           data_dir=data_dir, model_factory=model_factory)
    case, model, beam, arrays = path["case"], path["model"], path["beam"], path["arrays"]
    source, reference, index = path["source_grid"], path["reference"], path["window_index"]
    rx = fixed_receiver(beam, arrays, path["rx_geometry"])
    kernel0 = forward_receiver_kernel(beam, arrays, 0, rx)
    q0, field0 = source["coordinates_m"], source["O_envelope"]
    h_bg = grid_integral(kernel0, field0, q0, source["grid_spacing_m"])
    context = _window_context(case, model, arrays, beam, index)
    radius = float(np.sqrt(2./np.min(np.linalg.eigvalsh(beam["Z_rad_m2"][index].imag))))
    axis = np.linspace(-extent_factor*radius, extent_factor*radius, grid)
    u, v = np.meshgrid(axis, axis, indexing="ij")
    q = np.stack((u, v), axis=-1)
    incident = propagate_to_section(beam, arrays, index, q0, field0, q)["field"]
    kernel = forward_receiver_kernel(beam, arrays, index, rx)
    h_from_window = grid_integral(kernel, incident, q, float(axis[1]-axis[0]))
    _, smooth_model, _ = _case_model("smooth", frequency_mhz)
    screen = corrected_screen(beam, arrays, context, q, incident, kernel,
                reference["body"], smooth_model.provider, slices=slices,
                span_sigma=span_sigma, strength=strength, with_split=with_split)
    delta = complex(screen["delta_H"])
    total = complex(h_bg+delta)
    h_bg = complex(h_bg)
    power = {"bg": abs(h_bg)**2, "delta": abs(delta)**2,
             "cross": 2.*float(np.real(h_bg*np.conj(delta))), "total": abs(total)**2}
    omitted_power = max(0., source["X_full_spectral_power_W"]
                          + source["O_full_spectral_power_W"]-source["O_grid_power_W"])
    source_bound = float(np.sqrt(omitted_power))
    complex_pair = lambda z: [float(np.real(z)), float(np.imag(z))]
    result = {
        "case": name, "frequency_mhz": frequency_mhz, "H_bg": complex_pair(h_bg), "delta_H": complex_pair(delta),
        "H_total": complex_pair(total), "power_components_W": power,
        "H_bg_via_window": complex_pair(h_from_window),
        "background_composition_residual_abs": float(abs(h_from_window-h_bg)),
        "error_estimate": {"background_estimate_abs": None, "delta_estimate_abs": None,
                           "delta_estimate_relative": None,
                           "source_omitted_power_W": omitted_power,
                           "source_omitted_receiver_bound_sqrtW": source_bound,
                           "delta_omitted_receiver_bound_sqrtW": 2.*source_bound,
                           "note": "Source bound assumes passive propagation and a unit-power receiver; grid convergence remains pending."},
        "source_grid": source_grid, "source_half_width_m": source_half_width_m,
        "grid": grid, "slices": slices, "span_sigma": span_sigma,
        "window_extent_factor": extent_factor, "window_index": index,
        "window_center_ecef_km": context["center"].tolist(),
        "body_center_ecef_km": reference["body"]["center_ecef_km"].tolist(),
        "source_origin_ecef_km": arrays["start_ecef_km"].tolist(),
        "rx_center_ecef_km": path["rx_geometry"]["center_ecef_km"].tolist(),
        "rx_plane_crossing_ecef_km": rx["intersection_ecef_km"].tolist(),
        "rx_plane_residual_m": rx["plane_residual_m"],
        "group_time_s": float(beam["samples_relative_m"][0, -1, 6]),
        "source_O_power_W": source["O_full_spectral_power_W"],
        "source_X_power_W": source["X_full_spectral_power_W"],
        "source_grid_O_power_W": source["O_grid_power_W"],
        "screen_unitarity_residual": float(screen["unitary_error"]),
        "background_screen_unitarity_residual": float(screen["S0_unitary_error"]),
        "screen_omitted_rx_amplitude_bound": float(screen["omitted_rx_amplitude_bound"]),
        "screen_X_power_W": float(screen["X_power_W"]),
        "screen_up_power_W": float(screen["up_power_W"]),
        "screen_background_X_power_W": float(screen["background_X_power_W"]),
        "screen_background_up_power_W": float(screen["background_up_power_W"]),
        "screen_feedback_norm_bound": float(screen["feedback_norm_bound"]),
        "screen_left_inverse_gain": float(screen["left_inverse_gain"]),
        "screen_right_inverse_gain": float(screen["right_inverse_gain"]),
        "screen_delta_operator_norm": float(np.linalg.svd(screen["S"]-screen["S0"],
                                                            compute_uv=False)[..., 0].max()),
        "screen_delta_field_norm": float(np.linalg.norm(screen["delta_field"])*screen["grid_spacing_m"]),
        "screen_conversion_residual": float(screen["conversion_residual"]),
        "elapsed_s": time.perf_counter()-started,
    }
    if with_split:
        result["split_delta_H"] = complex_pair(screen["split_delta_H"])
    strength_suffix = "" if strength == .05 else f"_strength{strength:.6g}"
    split_suffix = "_split" if with_split else ""
    suffix = f"{name}{_frequency_tag(frequency_mhz)}_g{grid}_s{slices}_src{source_grid}{beam_tag}{strength_suffix}{split_suffix}"
    result_dir = OUT if output_dir is None else Path(output_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / f"case_{suffix}.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    ray = path["rays9"][0]
    np.savez_compressed(result_dir / f"case_{suffix}.npz", H_bg=h_bg, delta_H=delta, H_total=total,
        path_ecef_km=ray["trajectory_ecef_km"], path_geom_km=ray["path_km"],
        path_group_time_s=ray["group_time_s"], source_origin_ecef_km=arrays["start_ecef_km"],
        source_basis_ecef=arrays["input_basis"], rx_center_ecef_km=path["rx_geometry"]["center_ecef_km"],
        rx_basis_ecef=path["rx_geometry"]["basis_ecef"], rx_intersection_ecef_km=rx["intersection_ecef_km"],
        body_center_ecef_km=reference["body"]["center_ecef_km"],
        body_basis_ecef=np.column_stack((reference["body"]["longitudinal_ecef"],
                                         reference["body"]["parallel_ecef"],
                                         reference["body"]["perpendicular_ecef"])), window_q_m=q,
                        window_incident=incident, window_delta_field=screen["delta_field"],
                        window_incident_left=screen["incident_left"],
                        window_left_to_mid=screen["left_to_mid"],
                        window_right_to_mid=screen["right_to_mid"],
        window_S=screen["S"], window_S0=screen["S0"])
    print("S4Y_CASE_COMPLETE", suffix, "H_bg", h_bg, "delta", delta,
          "composition_error", abs(h_from_window-h_bg), "elapsed_s", result["elapsed_s"], flush=True)
    return result


def compare_source_sampling(name, *, grid=101, slices=480, coarse_source_grid=31,
                            fine_source_grid=51, beam_tag="", frequency_mhz=8.,
                            data_dir=None, model_factory=None):
    """Reapply the saved linear window to a second physical source quadrature."""
    suffix = f"{name}{_frequency_tag(frequency_mhz)}_g{grid}_s{slices}_src{fine_source_grid}{beam_tag}"
    data_dir = OUT if data_dir is None else Path(data_dir)
    with np.load(data_dir / f"case_{suffix}.npz", allow_pickle=False) as f:
        q = f["window_q_m"].copy()
        incident = f["window_incident"].copy()
        delta_field = f["window_delta_field"].copy()
        h_ref, delta_ref = complex(f["H_bg"]), complex(f["delta_H"])
    path = _load_full_path(name, source_grid=coarse_source_grid, beam_tag=beam_tag,
                           frequency_mhz=frequency_mhz, data_dir=data_dir, model_factory=model_factory)
    beam, arrays, source = path["beam"], path["arrays"], path["source_grid"]
    rx = fixed_receiver(beam, arrays, path["rx_geometry"])
    kernel0 = forward_receiver_kernel(beam, arrays, 0, rx)
    h_coarse = grid_integral(kernel0, source["O_envelope"], source["coordinates_m"],
                             source["grid_spacing_m"])
    incident_coarse = propagate_to_section(beam, arrays, path["window_index"],
                       source["coordinates_m"], source["O_envelope"], q)["field"]
    good = np.abs(incident) > 1.e-12*np.max(np.abs(incident))
    transfer = np.zeros_like(delta_field)
    transfer[good] = delta_field[good]/incident[good]
    spacing = float(q[1, 0, 0]-q[0, 0, 0])
    kernel = forward_receiver_kernel(beam, arrays, path["window_index"], rx)
    delta_coarse = grid_integral(kernel, transfer*incident_coarse, q, spacing)
    dropped_bound = float(np.linalg.norm(delta_field[~good])*spacing)
    data = {"case": name, "frequency_mhz": frequency_mhz,
            "source_grid_coarse": coarse_source_grid, "source_grid_fine": fine_source_grid,
            "H_bg_difference_abs": float(abs(h_ref-h_coarse)),
            "delta_H_difference_abs": float(abs(delta_ref-delta_coarse)),
            "masked_reference_field_norm_bound_sqrtW": dropped_bound,
            "coarse_X_spectral_power_W": source["X_full_spectral_power_W"],
            "coarse_O_grid_power_W": source["O_grid_power_W"],
            "method": "same saved pointwise S-S0 operator, same full-path source/window/RX; source quadrature only"}
    (data_dir / f"source_sampling_{name}{_frequency_tag(frequency_mhz)}{beam_tag}.json").write_text(
        json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("S4Y_SOURCE_CONTROL", name, data, flush=True)
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("rays", "beam", "case", "source-control"))
    parser.add_argument("--case", choices=tuple(CASES), default="smooth")
    parser.add_argument("--frequency-mhz", type=float, default=8.)
    parser.add_argument("--max-step-km", type=float, default=.5)
    parser.add_argument("--grid", type=int, default=101)
    parser.add_argument("--slices", type=int, default=480)
    parser.add_argument("--source-grid", type=int, default=51)
    parser.add_argument("--section-spacing-m", type=float, default=200.)
    parser.add_argument("--beam-tag", default="")
    parser.add_argument("--strength", type=float, default=.05)
    parser.add_argument("--with-split", action="store_true")
    args = parser.parse_args()
    if args.stage == "rays":
        trace_full_rays(args.case, max_step_km=args.max_step_km, frequency_mhz=args.frequency_mhz)
    elif args.stage == "beam":
        build_full_path(args.case, source_grid=args.source_grid,
                        max_spacing_m=args.section_spacing_m, beam_tag=args.beam_tag,
                        frequency_mhz=args.frequency_mhz)
    elif args.stage == "case":
        run_case(args.case, grid=args.grid, slices=args.slices, source_grid=args.source_grid,
                 strength=args.strength, with_split=args.with_split, beam_tag=args.beam_tag,
                 frequency_mhz=args.frequency_mhz)
    elif args.stage == "source-control":
        compare_source_sampling(args.case, grid=args.grid, slices=args.slices,
                                fine_source_grid=args.source_grid, beam_tag=args.beam_tag,
                                frequency_mhz=args.frequency_mhz)


if __name__ == "__main__":
    main()
