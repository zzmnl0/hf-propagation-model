"""S4v fixed-source 5% TID: matched endpoint ports and resolved local slab."""
from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
from scipy.constants import c
from scipy.linalg import expm

from models.ionosphere_components_3d import Bubble3DComponent, TID3DComponent
from models.ne_provider_geocentric import (ChapmanGeocentricNeProvider3D,
                                           GeocentricParameterizedIonosphere3DProvider,
                                           geocentric_to_ecef)
from .ecef_actual_field_integral import propagate_to_section
from .ecef_actual_source import project_sampled_source_spectrum
from .ecef_ground_receiver import _continued_gaussian
from .ecef_ground_scatter_screen import _context, _operators, _ports, _sample_ne
from .ecef_ground_source_link import _low_layer_bound, _normal
from .ecef_receiver_integral import _blocks, grid_integral, receiver_kernel, weights
from .ecef_tid_ground import (_arrival, _as_complex, _beam_for, _complex, _models,
                               _physical_source, _window_index)
from .ecef_wideband_ground import _fixed_receiver, fixed_contract

OUT = Path(__file__).resolve().parents[1]/"output2/ray_wave_oneway/s4/s4v_tid05"


def _batch_ne(case, provider, positions):
    """Vector form of supported Chapman components; fallback is scalar."""
    points = np.asarray(positions, float)
    if not (type(provider) is GeocentricParameterizedIonosphere3DProvider and
            type(provider.background) is ChapmanGeocentricNeProvider3D and
            len(provider.components) == 1 and
            type(provider.components[0]) in (TID3DComponent, Bubble3DComponent)):
        return _sample_ne(case, provider, points)
    r = np.linalg.norm(points, axis=-1)
    up = points/r[..., None]
    dot = np.clip(up@provider._tx_up, -1., 1.)
    tangent = up-dot[..., None]*provider._tx_up
    tangent_norm = np.linalg.norm(tangent, axis=-1)
    direction = np.divide(tangent, tangent_norm[..., None], out=np.zeros_like(tangent),
                          where=tangent_norm[..., None] > 1.e-14)
    east_north = direction@provider._tx_enu[:, :2]
    relative = np.arctan2(east_north[..., 0], east_north[..., 1])-np.deg2rad(provider.link_bearing_deg)
    relative = np.where(tangent_norm > 1.e-14, relative, 0.)
    distance = provider.earth_radius_km*np.arctan2(tangent_norm, dot)
    x, y = distance*np.cos(relative), distance*np.sin(relative)
    z = r-provider.earth_radius_km
    base = _sample_ne(case, provider.background, points)
    component = provider.components[0]
    params = component.params
    if not component.enabled():
        return base
    if type(component) is Bubble3DComponent:
        t = float(case.medium_time_s)
        center = np.array([float(params.get("x0_km", 0.)) + float(params.get("drift_x_kms", 0.))*t,
                           float(params.get("y0_km", 0.)) + float(params.get("drift_y_kms", 0.))*t,
                           float(params.get("z0_km", 300.)) + float(params.get("drift_z_kms", 0.))*t])
        displacement = np.stack((x, y, z), axis=-1) - center
        along = displacement @ component._b_hat
        perpendicular = displacement - along[..., None]*component._b_hat
        sig_perp = max(float(params.get("sigma_perp_km", params.get("Lx_km", 50.))), 1e-6)
        sig_para = max(float(params.get("sigma_para_km", params.get("Lz_km", 500.))), 1e-6)
        bottomside = float(params.get("bottomside_height_km", 200.))
        transition = max(float(params.get("bottomside_transition_km", 20.)), 1e-6)
        gate = .5*(1. + np.tanh((z-bottomside)/transition))
        fraction = float(params.get("delta_max", 0.))*np.exp(
            -.5*np.sum(perpendicular*perpendicular, axis=-1)/sig_perp**2
            -.5*along**2/sig_para**2)*gate
        return np.maximum(base - base*np.clip(fraction, 0., 1.), 0.)
    amps = params.get("amplitude_list", [params.get("amplitude", .1)])
    azs = params.get("az_deg_list", [0.])
    periods = params.get("period_s_list", [params.get("T_s", 2400.)])
    wavelengths = params.get("lambda_h_km_list", [params.get("lambda_h_km", 300.)])
    phases = params.get("phase_rad_list", [params.get("phase_rad", 0.)])
    z0, sig = float(params.get("z0_km", 280.)), max(float(params.get("sigma_z_km", 70.)), 1.e-6)
    lam_z = float(params.get("lambda_z_km", 1.e30))
    kz = 0. if lam_z > 1.e20 else 2.*np.pi/max(lam_z, 1.e-9)
    envelope = np.exp(-.5*((z-z0)/sig)**2)
    delta = np.zeros_like(base)
    for i in range(int(params.get("n_components", 1))):
        az = np.deg2rad(float(azs[i % len(azs)])-float(params.get("link_bearing_deg", 0.)))
        period = max(float(periods[i % len(periods)]), 1.e-9)
        wavelength = max(float(wavelengths[i % len(wavelengths)]), 1.e-9)
        phase = (2.*np.pi/wavelength*(x*np.cos(az)+y*np.sin(az))+kz*z-
                 2.*np.pi*case.medium_time_s/period+float(phases[i % len(phases)]))
        delta += float(amps[i % len(amps)])*base*envelope*np.cos(phase)
    return np.maximum(base+delta, 0.)


def _matched_scattering(transfer, left, right):
    """Power-port scattering for different left and right background media."""
    lf, lb = left
    rf, rb = right
    lhs = np.concatenate((transfer@lb, -rf), axis=-1)
    rhs = np.concatenate((-transfer@lf, rb), axis=-1)
    return np.linalg.solve(lhs, rhs)


def _layer_exponential(operator, distance_m, *, return_fallback_count=False):
    """Diagonalize well-conditioned operators, using scipy expm otherwise."""
    operator = np.asarray(operator, complex)
    shape = operator.shape[:-2]
    flat = operator.reshape(-1, 4, 4)
    try:
        values, vectors = np.linalg.eig(flat)
        inverse = np.linalg.inv(vectors)
    except np.linalg.LinAlgError:
        result = expm(1j*flat*distance_m).reshape(shape+(4, 4))
        return (result, len(flat)) if return_fallback_count else result
    with np.errstate(over="ignore", invalid="ignore"):
        condition_bound = np.linalg.norm(vectors, axis=(-2, -1))*np.linalg.norm(inverse, axis=(-2, -1))
    good = np.isfinite(condition_bound) & (condition_bound <= 1.e4)
    result = np.empty_like(flat)
    if np.any(good):
        result[good] = ((vectors[good]*np.exp(1j*values[good]*distance_m)[:, None, :])
                        @inverse[good])
    if np.any(~good):
        result[~good] = expm(1j*flat[~good]*distance_m)
    result = result.reshape(shape+(4, 4))
    return (result, int(np.count_nonzero(~good))) if return_fallback_count else result


def corrected_screen(beam, arrays, context, q, incident, kernel, body, reference_provider,
                     *, slices, span_sigma=6., strength=.05, sigma_s_m=200.,
                     parallel_radius_m=4000., perpendicular_radius_m=1200., with_split=False,
                     capture_density=False):
    """Resolve S/S0 using physical end ports and map both halves to the AH plane."""
    if slices < 2 or slices % 2 or span_sigma <= 0.:
        raise ValueError("use an even positive number of slabs and a positive span")
    case, model, basis, j = context["case"], context["model"], context["basis"], context["index"]
    selected_branch = context.get("selected_branch", "O")
    if selected_branch not in ("O", "X"):
        raise ValueError("selected_branch must be O or X")
    selected = 0 if selected_branch == "O" else 1
    other = 1-selected
    n = q.shape[0]
    if q.shape != (n, n, 2) or incident.shape != (n, n):
        raise ValueError("window coordinates and incident field shapes differ")
    du = float(q[1, 0, 0]-q[0, 0, 0])
    position = context["center"]+q@basis[:, 1:].T/1000.
    tangent = context["tangent"]+q@beam["Z_rad_m2"][j].real.T
    ku, kv = tangent[..., 0], tangent[..., 1]
    omega, tensor = context["snapshot"].omega, context["tensor"]
    half_length = span_sigma*sigma_s_m
    ds = 2.*half_length/slices

    def get_ports(offset):
        points = position+offset*basis[:, 0]/1000.
        ne = _batch_ne(case, model.provider, points)
        return _ports(_operators(ne, ku, kv, tensor, omega), context["references"])

    left, mid, right = get_ports(-half_length), get_ports(0.), get_ports(half_length)
    eye4 = np.broadcast_to(np.eye(4, dtype=complex), (n, n, 4, 4)).copy()
    left_bg, right_bg, total = eye4.copy(), eye4.copy(), eye4.copy()
    exp_error = 0.
    fallback_count = 0
    density_samples = []
    split_layers = []
    interface_ports = left if with_split else None
    checkpoints = {0, slices//4, slices//2, slices-1}
    indices = [(0, 0), (n//2, n//2), (n-1, n-1), (n//3, 2*n//3)]
    started = time.perf_counter()
    for i in range(slices):
        s = -half_length+(i+.5)*ds
        points = position+s*basis[:, 0]/1000.
        ne = _batch_ne(case, model.provider, points)
        offset = 1000.*(points-body["center_ecef_km"])
        fraction = strength*np.exp(-((offset@body["parallel_ecef"])/parallel_radius_m)**2
                                   -((offset@body["perpendicular_ecef"])/perpendicular_radius_m)**2
                                   -((offset@body["longitudinal_ecef"])/sigma_s_m)**2)
        dn = _batch_ne(case, reference_provider, points)*fraction
        if capture_density:
            density_samples.append((points.copy(), ne.copy(), (ne+dn).copy()))
        op0, op1 = _operators(ne, ku, kv, tensor, omega), _operators(ne+dn, ku, kv, tensor, omega)
        b0, fallback0 = _layer_exponential(op0, ds, return_fallback_count=True)
        b1, fallback1 = _layer_exponential(op1, ds, return_fallback_count=True)
        fallback_count += fallback0+fallback1
        if with_split:
            next_ports = get_ports(-half_length+(i+1)*ds)
            split_layers.append((_matched_scattering(b0, interface_ports, next_ports)[..., 2:, :2],
                                 _matched_scattering(b1, interface_ports, next_ports)[..., 2:, :2]))
            interface_ports = next_ports
        if i in checkpoints:
            for row, col in indices:
                for matrix, candidate in ((op0[row, col], b0[row, col]), (op1[row, col], b1[row, col])):
                    expected = expm(1j*matrix*ds)
                    exp_error = max(exp_error, float(np.linalg.norm(candidate-expected)/np.linalg.norm(expected)))
        if i < slices//2:
            left_bg = b0@left_bg
        else:
            right_bg = b0@right_bg
        total = b1@total
        if (i+1) % 160 == 0:
            print(f"S4v matched window {n}x{n}: layer {i+1}/{slices}", flush=True)
    background = right_bg@left_bg
    s0 = _matched_scattering(background, left, right)
    scat = _matched_scattering(total, left, right)
    sl = _matched_scattering(left_bg, left, mid)
    sr = _matched_scattering(right_bg, mid, right)
    eye2 = np.broadcast_to(np.eye(2, dtype=complex), (n, n, 2, 2))
    # Incoming O field is fixed at the common AH middle plane. Include the
    # background's right-half return when converting it to the left face.
    left_to_mid = np.linalg.solve(eye2-sl[..., 2:, 2:]@sr[..., :2, :2], sl[..., 2:, :2])
    middle = np.zeros(incident.shape+(2,), dtype=complex)
    middle[..., selected] = incident
    incoming_left = np.linalg.solve(left_to_mid, middle[..., None])[..., 0]
    delta = scat-s0
    out_right = np.einsum("...ij,...j->...i", delta[..., 2:, :2], incoming_left)
    up_left = np.einsum("...ij,...j->...i", delta[..., :2, :2], incoming_left)
    bg_right = np.einsum("...ij,...j->...i", s0[..., 2:, :2], incoming_left)
    bg_up = np.einsum("...ij,...j->...i", s0[..., :2, :2], incoming_left)
    mid_equivalent = np.linalg.solve(sr[..., 2:, :2], out_right[..., None])[..., 0]
    delta_field = mid_equivalent[..., selected]
    delta_h = grid_integral(kernel, delta_field, q, du)
    rho = float(np.linalg.svd(scat[..., :2, :2], compute_uv=False)[..., 0].max())
    if rho >= 1.:
        raise ValueError("matched window return is not contractive")
    integrate = lambda field: float(np.sum(np.abs(field)**2)*du**2)
    x_power, up_power = integrate(out_right[..., other]), integrate(up_left)
    bg_x, bg_up_power = integrate(bg_right[..., other]), integrate(bg_up)
    unitary_error = float(np.max(np.linalg.norm(np.swapaxes(scat.conj(), -1, -2)@scat-eye4,
                                                axis=(-2, -1))))
    s0_unitary_error = float(np.max(np.linalg.norm(np.swapaxes(s0.conj(), -1, -2)@s0-eye4,
                                                   axis=(-2, -1))))
    reconstructed = np.einsum("...ij,...j->...i", left_to_mid, incoming_left)
    conversion_residual = float(np.linalg.norm(reconstructed-middle)/max(np.linalg.norm(middle), 1.e-300))
    inverse_gain = float(np.linalg.svd(np.linalg.inv(left_to_mid), compute_uv=False)[..., 0].max())
    right_inverse_gain = float(np.linalg.svd(np.linalg.inv(sr[..., 2:, :2]), compute_uv=False)[..., 0].max())
    body_offset = 1000.*(position-body["center_ecef_km"])
    body_profile = np.exp(-((body_offset@body["parallel_ecef"])/parallel_radius_m)**2
                          -((body_offset@body["perpendicular_ecef"])/perpendicular_radius_m)**2
                          -((body_offset@body["longitudinal_ecef"])/sigma_s_m)**2)
    split_delta_h = None
    if with_split:
        k0 = 2.*np.pi*case.frequency_mhz*1.e6/c
        k = 2.*np.pi*np.fft.fftfreq(n, d=du)
        kx, ky = np.meshgrid(k, k, indexing="ij")
        def advance(field, distance):
            phase = np.exp(-.5j*distance*(kx*kx+ky*ky)/k0)
            return np.fft.ifft2(np.fft.fft2(field, axes=(0, 1))*phase[..., None], axes=(0, 1))
        background_field = advance(incoming_left, -half_length)
        total_field = background_field.copy()
        for layer_bg, layer_total in split_layers:
            background_field = advance(np.einsum("...ij,...j->...i", layer_bg,
                                       advance(background_field, ds/2.)), ds/2.)
            total_field = advance(np.einsum("...ij,...j->...i", layer_total,
                                  advance(total_field, ds/2.)), ds/2.)
        difference = total_field-background_field
        for layer_bg, _ in reversed(split_layers[slices//2:]):
            difference = advance(difference, -ds/2.)
            difference = np.linalg.solve(layer_bg, difference[..., None])[..., 0]
            difference = advance(difference, -ds/2.)
        split_delta_h = grid_integral(kernel, difference[..., selected], q, du)
    result = {"delta_H": delta_h, "delta_field": delta_field, "S": scat, "S0": s0,
            "incident_left": incoming_left, "left_to_mid": left_to_mid,
            "right_to_mid": sr[..., 2:, :2], "grid_spacing_m": du,
            "X_power_W": x_power, "up_power_W": up_power,
            "background_X_power_W": bg_x, "background_up_power_W": bg_up_power,
            "feedback_norm_bound": rho,
            "omitted_rx_amplitude_bound": float((np.sqrt(x_power)+np.sqrt(up_power))/(1.-rho)),
            "unitary_error": unitary_error, "S0_unitary_error": s0_unitary_error,
            "conversion_residual": conversion_residual, "left_inverse_gain": inverse_gain,
            "right_inverse_gain": right_inverse_gain,
            "left_incident_power_W": integrate(incoming_left),
            "mid_incident_power_W": integrate(incident), "expm_sample_relative_error": exp_error,
            "expm_fallback_count": int(fallback_count),
            "body": body_profile, "mid_ne_m3": _batch_ne(case, model.provider, position),
            "tangents_rad_m": tangent, "slices": int(slices), "span_sigma": float(span_sigma),
            "ds_m": float(ds), "split_delta_H": split_delta_h,
            "elapsed_s": float(time.perf_counter()-started)}
    result["selected_branch"] = selected_branch
    result["other_forward_power_W"] = result.pop("X_power_W")
    result["background_other_forward_power_W"] = result.pop("background_X_power_W")
    other_label = "X" if selected_branch == "O" else "O"
    result[f"{other_label}_power_W"] = result["other_forward_power_W"]
    result[f"background_{other_label}_power_W"] = result["background_other_forward_power_W"]
    if capture_density:
        result["density_points_ecef_km"] = np.stack([item[0] for item in density_samples])
        result["density_background_m3"] = np.stack([item[1] for item in density_samples])
        result["density_total_m3"] = np.stack([item[2] for item in density_samples])
    return result


def _case_beam(name, reference, variant):
    local_standard = OUT/"tid_beam_05.npz"
    if name == "smooth" or (variant == "standard" and not local_standard.exists()):
        return _beam_for(name, reference, .05)
    path = local_standard if variant == "standard" else OUT/"tid_beam_05_refined.npz"
    arrays = dict(reference["arrays"])
    with np.load(path, allow_pickle=False) as data:
        if (float(data["amplitude"]) != .05 or
                json.loads(str(data["tid_parameters_json"])) != _models(.05)[3] or
                not np.array_equal(data["source_start_ecef_km"], arrays["start_ecef_km"]) or
                not np.array_equal(data["source_target_ecef_km"], arrays["target_ecef_km"])):
            raise ValueError("refined TID beam does not match fixed scenario")
        beam = {key[6:]: data[key] for key in data.files if key.startswith("beam__")}
        arrays["source_coefficient_O"] = data["source_coefficient_O"]
        arrays["source_O_power_W"] = float(data["source_O_power_W"])
    return arrays, beam


def run_case(name, *, grid=101, slices=480, span_sigma=6., extent_factor=6.,
             variant="standard", strength=.05, with_split=False, source_grid=31):
    """Compute a fixed-RX resolved local-window response for one background."""
    if name not in ("smooth", "tid"):
        raise ValueError("background must be smooth or tid")
    started = time.perf_counter()
    reference = fixed_contract()
    case, smooth, tid, params = _models(.05)
    model = smooth if name == "smooth" else tid
    arrays, beam = _case_beam(name, reference, variant)
    body, source = reference["body"], _physical_source(source_grid)
    spectral = project_sampled_source_spectrum(source, arrays, case, model)
    rx = _fixed_receiver(beam, arrays, case, reference["rx"])
    j = _window_index(case, arrays, beam, body)
    context = _context(beam, arrays, case=case, model=model, index_override=j)
    q0, sampled = source["coordinates_m"], spectral["O_envelope"]
    dx0 = float(q0[1, 0, 0]-q0[0, 0, 0])
    kernel0 = receiver_kernel(beam, arrays, 0, rx=rx, frequency_mhz=case.frequency_mhz)
    h_bg = grid_integral(kernel0, sampled, q0, dx0)
    radius = np.sqrt(2./np.min(np.linalg.eigvalsh(beam["Z_rad_m2"][j].imag)))
    axis = np.linspace(-extent_factor*radius, extent_factor*radius, grid)
    u, v = np.meshgrid(axis, axis, indexing="ij")
    q = np.stack((u, v), axis=-1)
    incident = propagate_to_section(beam, arrays, j, q0, sampled, q)["field"]
    kernel = receiver_kernel(beam, arrays, j, rx=rx, frequency_mhz=case.frequency_mhz)
    h_window = grid_integral(kernel, incident, q, axis[1]-axis[0])
    screen = corrected_screen(beam, arrays, context, q, incident, kernel, body, smooth.provider,
                              slices=slices, span_sigma=span_sigma, strength=strength, with_split=with_split)
    delta, total = screen["delta_H"], h_bg+screen["delta_H"]
    powers = np.array([abs(h_bg)**2, abs(delta)**2,
                       2.*np.real(h_bg*np.conj(delta)), abs(total)**2])
    bearing, elevation, height = _arrival(case, arrays, beam, rx)
    k0 = 2.*np.pi*case.frequency_mhz*1.e6/c
    z_ground, _, gouy_step = _continued_gaussian(beam["Z_rad_m2"][-1], rx["vacuum_distance_m"], k0)
    radii = np.sqrt(2./np.linalg.eigvalsh(.5*(z_ground.imag+z_ground.imag.T)))
    end = arrays["start_ecef_km"]+beam["samples_relative_m"][0, -1, :3]/1000.
    direction = beam["samples_relative_m"][0, -1, 3:6]
    direction = direction/np.linalg.norm(direction)
    exit_radius = np.sqrt(2./np.min(np.linalg.eigvalsh(.5*(beam["Z_rad_m2"][-1].imag+
                                                           beam["Z_rad_m2"][-1].imag.T))))
    rx_bound = _low_layer_bound(model, end, -direction, rx["intersection_ecef_km"],
                                -reference["rx"]["basis_ecef"][:, 0],
                                beam["basis_suv_ecef"][-1, :, 1:], exit_radius, case.medium_time_s)
    tx = geocentric_to_ecef(case.tx_lat_deg, case.tx_lon_deg, 0., case.earth_radius_km)
    start_normal = _normal(model, arrays["start_ecef_km"],
                           beam["samples_relative_m"][0, 0, 3:6]*1000., case.medium_time_s)
    tx_bound = _low_layer_bound(model, arrays["start_ecef_km"], start_normal,
                                tx, tx/np.linalg.norm(tx), arrays["input_basis"][:, 1:],
                                5000., case.medium_time_s)
    body_ne0 = float(_batch_ne(case, smooth.provider, body["center_ecef_km"]))
    body_ne = float(_batch_ne(case, model.provider, body["center_ecef_km"]))
    h_body = 1000.*(context["center"]-body["center_ecef_km"])
    grid_delta = screen["S"]-screen["S0"]
    info = {"background": name, "grid": int(grid), "slices": int(slices), "span_sigma": float(span_sigma),
            "source_grid": int(source_grid),
            "ds_m": screen["ds_m"], "extent_factor": float(extent_factor), "beam_variant": variant,
            "tid_parameters": params, "H_bg": _complex(h_bg), "DeltaH": _complex(delta),
            "H_total": _complex(total), "power_components_W": powers.tolist(),
            "ground_intersection_ecef_km": rx["intersection_ecef_km"].tolist(),
            "ground_offset_m": rx["receiver_offset_ground_m"].tolist(),
            "ground_beam_radii_m": radii.tolist(), "arrival_azimuth_deg": bearing,
            "arrival_elevation_deg": elevation, "reflection_apex_km": height,
            "group_time_ah_s": float(beam["samples_relative_m"][0, -1, 6]),
            "group_time_total_s": float(beam["samples_relative_m"][0, -1, 6]+
                (1000.*np.linalg.norm(arrays["start_ecef_km"]-tx)+rx["vacuum_distance_m"])/c),
            "low_layer_tx_bound_O_X_rad": np.asarray(tx_bound).tolist(),
            "low_layer_rx_bound_O_X_rad": np.asarray(rx_bound).tolist(),
            "vacuum_gouy_max_step_rad": float(gouy_step),
            "window_center_ecef_km": context["center"].tolist(),
            "window_center_minus_body_ecef_m": h_body.tolist(),
            "window_body_center_longitudinal_offset_m": float(h_body@context["basis"][:, 0]),
            "window_background_transfer_relative_mismatch": float(abs(h_window-h_bg)/max(abs(h_bg), 1.e-300)),
            "window_x_scattered_power_W": screen["X_power_W"],
            "window_up_scattered_power_W": screen["up_power_W"],
            "window_background_x_power_W": screen["background_X_power_W"],
            "window_background_up_power_W": screen["background_up_power_W"],
            "window_delta_operator_norm": float(np.linalg.svd(grid_delta, compute_uv=False)[..., 0].max()),
            "window_delta_field_norm": float(np.linalg.norm(screen["delta_field"])*screen["grid_spacing_m"]),
            "window_feedback_norm_bound": screen["feedback_norm_bound"],
            "window_omitted_rx_amplitude_bound": screen["omitted_rx_amplitude_bound"],
            "split_DeltaH": None if screen["split_delta_H"] is None else _complex(screen["split_delta_H"]),
            "window_split_relative_error": None if screen["split_delta_H"] is None else float(
                abs(screen["split_delta_H"]-delta)/max(abs(delta), 1.e-300)),
            "window_body_edge_max": float(max(np.max(screen["body"][[0, -1], :]),
                                               np.max(screen["body"][:, [0, -1]]))),
            "window_incident_edge_relative_max": float(max(np.max(abs(incident[[0, -1], :])),
                np.max(abs(incident[:, [0, -1]])))/max(np.max(abs(incident)), 1.e-300)),
            "window_unitarity_residual": screen["unitary_error"],
            "window_S0_unitarity_residual": screen["S0_unitary_error"],
            "mid_to_left_conversion_relative_residual": screen["conversion_residual"],
            "left_incident_power_W": screen["left_incident_power_W"],
            "mid_incident_power_W": screen["mid_incident_power_W"],
            "left_inverse_gain": screen["left_inverse_gain"], "right_inverse_gain": screen["right_inverse_gain"],
            "layer_expm_sample_relative_error": screen["expm_sample_relative_error"],
            "layer_expm_fallback_count": screen["expm_fallback_count"],
            "source_non_O_positive_power_W": spectral["non_O_positive_power_W"],
            "source_sampled_normal_flux_W": spectral["sampled_normal_flux_W"],
            "source_O_port_power_W": float(spectral["port_power_W"][0]),
            "source_spectrum_reconstruction_relative": spectral["spectrum_state_reconstruction_relative"],
            "source_frozen_Ne_m3": spectral["frozen_source_Ne_m3"],
            "max_symplectic_residual": float(np.max(beam["symplectic_residual"])),
            "window_symplectic_residual": float(beam["symplectic_residual"][j]),
            "final_symplectic_residual": float(beam["symplectic_residual"][-1]),
            "body_center_N0_m3": body_ne0, "body_center_background_m3": body_ne,
            "body_center_deltaNe_m3": strength*body_ne0,
            "body_center_total_Ne_m3": body_ne+strength*body_ne0,
            "elapsed_s": time.perf_counter()-started}
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = f"_src{source_grid}" + ("" if variant == "standard" else f"_{variant}")
    if with_split:
        suffix += "_split"
    if strength != .05:
        suffix += f"_strength{strength:g}"
    stem = OUT/f"{name}_{grid}x{slices}_span{span_sigma:g}_extent{extent_factor:g}{suffix}"
    stem.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    np.savez_compressed(stem.with_suffix(".npz"), H_bg=h_bg, DeltaH=delta, H_total=total,
                        power_components_W=powers, path_ecef_km=arrays["start_ecef_km"]+
                        beam["samples_relative_m"][0, :, :3]/1000.,
                        rx_intersection_ecef_km=rx["intersection_ecef_km"],
                        window_coordinates_m=q, window_ne_m3=screen["mid_ne_m3"],
                        window_body=screen["body"], window_incident=incident,
                        window_delta_field=screen["delta_field"], window_S=screen["S"], window_S0=screen["S0"],
                        window_left_to_mid=screen["left_to_mid"], window_right_to_mid=screen["right_to_mid"])
    print(f"S4v {name} {grid}x{slices} span={span_sigma:g}: Hbg={h_bg}, delta={delta}; "
          f"up={screen['up_power_W']:.4g}, {info['elapsed_s']:.1f} s", flush=True)
    return info


def source_diagnostics(name, *, grid=101, slices=480, span_sigma=6., extent_factor=6.):
    """Evaluate 21/31/41 samplings of the same frozen E/H with a saved window."""
    reference = fixed_contract()
    case, smooth, tid, _ = _models(.05)
    model = smooth if name == "smooth" else tid
    arrays, beam = _case_beam(name, reference, "standard")
    j = _window_index(case, arrays, beam, reference["body"])
    context = _context(beam, arrays, case=case, model=model, index_override=j)
    rx = _fixed_receiver(beam, arrays, case, reference["rx"])
    stem = OUT/f"{name}_{grid}x{slices}_span{span_sigma:g}_extent{extent_factor:g}_src31"
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as data:
        q = data["window_coordinates_m"]
        body = data["window_body"]
        s, s0 = data["window_S"], data["window_S0"]
        lm, mr = data["window_left_to_mid"], data["window_right_to_mid"]
        delta_field = data["window_delta_field"]
    du = float(q[1, 0, 0]-q[0, 0, 0])
    kernel = receiver_kernel(beam, arrays, j, rx=rx, frequency_mhz=case.frequency_mhz)
    kernel0 = receiver_kernel(beam, arrays, 0, rx=rx, frequency_mhz=case.frequency_mhz)
    q_start = time.perf_counter()
    sources, fields, spectra, details = {}, {}, {}, {}
    for n in (21, 31, 41):
        source = _physical_source(n)
        spectral = project_sampled_source_spectrum(source, arrays, case, model)
        q0 = source["coordinates_m"]
        incident = propagate_to_section(beam, arrays, j, q0, spectral["O_envelope"], q)["field"]
        middle = np.stack((incident, np.zeros_like(incident)), axis=-1)
        incoming_left = np.linalg.solve(lm, middle[..., None])[..., 0]
        out_right = np.einsum("...ij,...j->...i", (s-s0)[..., 2:, :2], incoming_left)
        equivalent = np.linalg.solve(mr, out_right[..., None])[..., 0]
        delta_h = grid_integral(kernel, equivalent[..., 0], q, du)
        h_bg = grid_integral(kernel0, spectral["O_envelope"], q0, q0[1, 0, 0]-q0[0, 0, 0])
        edge = float(max(np.max(abs(incident[[0, -1], :])), np.max(abs(incident[:, [0, -1]]))) /
                     max(np.max(abs(incident)), 1.e-300))
        details[str(n)] = {"H_bg": _complex(h_bg), "DeltaH": _complex(delta_h),
                           "window_incident_power_W": float(np.sum(abs(incident)**2)*du**2),
                           "window_edge_relative_max": edge,
                           "source_sampled_flux_W": spectral["sampled_normal_flux_W"],
                           "source_O_power_W": float(spectral["port_power_W"][0]),
                           "source_non_O_power_W": spectral["non_O_positive_power_W"]}
        sources[n], fields[n], spectra[n] = source, incident, spectral
    def common_difference(a, b, step_a, step_b, key):
        return float(np.max(abs(sources[a][key][::step_a, ::step_a]-
                                sources[b][key][::step_b, ::step_b])))
    consistency = {f"{a}_{b}_{field}": common_difference(a, b, sa, sb, field)
                   for a, b, sa, sb in ((21, 31, 2, 3), (31, 41, 3, 4))
                   for field in ("electric_ecef", "magnetic_ecef")}
    local = propagate_to_section(beam, arrays, j, sources[31]["coordinates_m"],
                                 sources[31]["O_envelope"], q)["field"]
    tangent = context["tangent"]+q@beam["Z_rad_m2"][j].real.T
    position = context["center"]+q@context["basis"][:, 1:].T/1000.
    ne = _batch_ne(case, model.provider, position)
    operator = _operators(ne, tangent[..., 0], tangent[..., 1], context["tensor"], context["snapshot"].omega)
    forward, backward = _ports(operator, context["references"])
    difference = forward[..., :, 0]*(fields[31]-local)[..., None]
    mid = grid//2
    ports = np.concatenate((forward[mid, mid], backward[mid, mid]), axis=-1)
    residual = np.linalg.solve(ports, difference[..., None])[..., 0]
    residual_power = float(np.sum(abs(residual)**2)*du**2)
    transformed = np.fft.fft2(residual, axes=(0, 1))
    weight = np.sum(abs(transformed)**2, axis=-1)
    k = 2.*np.pi*np.fft.fftfreq(grid, d=du)
    ku, kv = np.meshgrid(k, k, indexing="ij")
    k0 = 2.*np.pi*case.frequency_mhz*1.e6/c
    canonical = _blocks(beam, j)@np.linalg.inv(_blocks(beam, 0))
    extent_source = float(np.max(np.linalg.norm(sources[31]["coordinates_m"], axis=-1)))
    mapped = float(np.linalg.norm(canonical[2:, :2], 2)*extent_source/k0+
                   np.linalg.norm(canonical[2:, 2:], 2)*.04)
    extent = float(q[-1, mid, 0]-q[mid, mid, 0])
    grad = np.column_stack(((tangent[-1, mid]-tangent[mid, mid])/extent,
                            (tangent[mid, -1]-tangent[mid, mid])/extent))
    inscribed = float(extent*np.linalg.svd(grad, compute_uv=False)[-1]/k0)
    window_cone = .05
    tail = float(np.sum(weight[np.hypot(ku, kv) > window_cone*k0])/max(np.sum(weight), 1.e-300))
    info = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    rho = info["window_feedback_norm_bound"]
    op = 1.25*info["window_delta_operator_norm"]*info["left_inverse_gain"]*info["right_inverse_gain"]
    residual_bound = float((op*np.sqrt(residual_power*max(0., 1.-tail))+
                            2.*np.sqrt(residual_power*tail))/(1.-rho))
    source_points = arrays["start_ecef_km"]+sources[31]["coordinates_m"]@arrays["input_basis"][:, 1:].T/1000.
    source_delta_ne = float(np.max(abs(_batch_ne(case, model.provider, source_points)-
                                       _batch_ne(case, smooth.provider, source_points))))
    ring = np.zeros((grid, grid), dtype=bool)
    ring[:5, :] = ring[-5:, :] = ring[:, :5] = ring[:, -5:] = True
    weighted = np.abs(weights(kernel, q)*delta_field)
    result = {"source_contract": "same archived physical E/H, wavefront and polarization; different sampling only",
              "samples": details, "common_coordinate_EH_max_abs": consistency,
              "source_grid31_to41_H_bg_abs": float(abs(_as_complex(details["31"]["H_bg"])-
                                                        _as_complex(details["41"]["H_bg"]))),
              "source_grid31_to41_DeltaH_abs": float(abs(_as_complex(details["31"]["DeltaH"])-
                                                          _as_complex(details["41"]["DeltaH"]))),
              "body_weighted_field_31_to41_relative": float(np.linalg.norm((fields[31]-fields[41])*body)/
                                                             max(np.linalg.norm(fields[41]*body), 1.e-300)),
              "source_window_EH_residual_power_W": residual_power,
              "source_window_EH_residual_outside_cone_fraction": tail,
              "source_window_EH_residual_delta_estimate_abs": residual_bound,
              "source_window_mapped_cone_sin": mapped, "window_sampled_tangent_inscribed_cone_sin": inscribed,
              "window_residual_cone_sin": window_cone,
              "source_window_cone_valid": bool(inscribed >= window_cone and mapped <= window_cone),
              "source_plane_max_tid_delta_ne_m3": source_delta_ne,
              "source_plane_max_tid_delta_plasma_X": float(model.plasma_coefficient*source_delta_ne/
                                                             (case.frequency_mhz*1.e6)**2),
              "weighted_delta_outer5cells_abs_integral": float(np.sum(weighted[ring])*du**2),
              "elapsed_s": time.perf_counter()-q_start}
    (OUT/f"source_sampling_{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"S4v {name} source31/41 delta error {result['source_grid31_to41_DeltaH_abs']:.3g}", flush=True)
    return result


def _read_case(name, grid, slices, span_sigma=6., extent_factor=6., variant="standard", split=False):
    suffix = "_src31"+("" if variant == "standard" else f"_{variant}")+("_split" if split else "")
    stem = OUT/f"{name}_{grid}x{slices}_span{span_sigma:g}_extent{extent_factor:g}{suffix}"
    return json.loads(stem.with_suffix(".json").read_text(encoding="utf-8")), stem


def _estimate_budget(name):
    fine, _ = _read_case(name, 101, 480)
    coarse, _ = _read_case(name, 51, 480, split=True)
    numerical_fine, _ = _read_case(name, 101 if name == "tid" else 51, 960)
    longer, _ = _read_case(name, 101 if name == "tid" else 51, 640, span_sigma=8.)
    controls = [fine, coarse, numerical_fine, longer]
    if name == "tid":
        expanded, _ = _read_case(name, 135, 480, extent_factor=8.)
        refined, _ = _read_case(name, 101, 480, variant="refined")
        controls.extend((expanded, refined))
        for layers in (960, 1920):
            path = OUT/f"tid_51x{layers}_span6_extent6_src31.json"
            if path.exists():
                controls.append(json.loads(path.read_text(encoding="utf-8")))
    sampling = json.loads((OUT/f"source_sampling_{name}.json").read_text(encoding="utf-8"))
    if not sampling["source_window_cone_valid"]:
        raise ValueError(f"{name} physical sampled operator does not cover residual cone")
    d, h = _as_complex(fine["DeltaH"]), _as_complex(fine["H_bg"])
    dc = _as_complex(coarse["DeltaH"])
    rho = max(item["window_feedback_norm_bound"] for item in controls)
    op = 1.25*max(item["window_delta_operator_norm"]*item["left_inverse_gain"]*
                  item["right_inverse_gain"] for item in controls)
    non_o = 2.*max(sampling["samples"][str(n)]["source_non_O_power_W"] for n in (31, 41))
    tx = float(np.max(fine["low_layer_tx_bound_O_X_rad"]))
    rx = float(np.max(fine["low_layer_rx_bound_O_X_rad"]))
    delta_terms = {
        "transverse_grid_51_to_101": abs(d-dc),
        "longitudinal_step_5m_to_2p5m": abs(_as_complex(numerical_fine["DeltaH"])-
                                                (d if name == "tid" else dc)),
        "longitudinal_span_6sigma_to_8sigma": abs(_as_complex(longer["DeltaH"])-
                                                      (d if name == "tid" else dc)),
        "source_grid_31_to_41": sampling["source_grid31_to41_DeltaH_abs"],
        "split_screen": abs(_as_complex(coarse["split_DeltaH"])-dc),
        "generated_X_up_with_feedback": max(item["window_omitted_rx_amplitude_bound"] for item in controls),
        "non_O_input": 2.*np.sqrt(non_o)*max(item["left_inverse_gain"] for item in controls)/(1.-rho),
        "background_return_cross": op*np.sqrt(max(item["window_background_up_power_W"] for item in controls))/(1.-rho)**2,
        "source_EH_residual": sampling["source_window_EH_residual_delta_estimate_abs"],
        "low_layer_tx": 2.*np.sin(tx/2.)*op/(1.-rho),
        "low_layer_rx": 2.*np.sin(rx/2.)*fine["window_delta_field_norm"]/(1.-rho),
    }
    bg_terms = {
        "window_transfer": abs(h)*fine["window_background_transfer_relative_mismatch"],
        "source_grid_31_to_41": sampling["source_grid31_to41_H_bg_abs"],
        "source_EH_residual": np.sqrt(sampling["source_window_EH_residual_power_W"]),
        "non_O_input": np.sqrt(non_o),
        "background_X_up": (np.sqrt(max(item["window_background_x_power_W"] for item in controls))+
                            np.sqrt(max(item["window_background_up_power_W"] for item in controls)))/(1.-rho),
        "low_layers": abs(h)*(2.*np.sin(tx/2.)+2.*np.sin(rx/2.))/(1.-rho),
    }
    if name == "tid":
        delta_terms["transverse_extent_6_to_8"] = abs(d-_as_complex(expanded["DeltaH"]))
        delta_terms["neighbor_ray_refinement"] = abs(d-_as_complex(refined["DeltaH"]))
        bg_terms["neighbor_ray_refinement"] = abs(h-_as_complex(refined["H_bg"]))
    delta_terms = {key: float(value) for key, value in delta_terms.items()}
    bg_terms = {key: float(value) for key, value in bg_terms.items()}
    da, ha = sum(delta_terms.values()), sum(bg_terms.values())
    return {"delta_terms_abs": delta_terms, "background_terms_abs": bg_terms,
            "delta_estimate_abs": da, "background_estimate_abs": ha,
            "delta_estimate_relative": float(da/max(abs(d), 1.e-300)),
            "background_estimate_relative": float(ha/max(abs(h), 1.e-300))}


def compile_results():
    """Publish the four amplitudes, geometry and documented finite-sample budget."""
    smooth_info, smooth_stem = _read_case("smooth", 101, 480)
    tid_info, tid_stem = _read_case("tid", 101, 480)
    smooth_budget, tid_budget = _estimate_budget("smooth"), _estimate_budget("tid")
    reference = fixed_contract()
    case, smooth, tid, params = _models(.05)
    body = reference["body"]
    basis = np.column_stack((body["longitudinal_ecef"], body["parallel_ecef"], body["perpendicular_ecef"]))
    axis_u, axis_v = np.linspace(-12000., 12000., 101), np.linspace(-3600., 3600., 101)
    u, v = np.meshgrid(axis_u, axis_v, indexing="ij")
    q = np.stack((u, v), axis=-1)
    points = body["center_ecef_km"]+q@basis[:, 1:].T/1000.
    ne0, ne1 = _batch_ne(case, smooth.provider, points), _batch_ne(case, tid.provider, points)
    body_delta = .05*ne0*np.exp(-(u/4000.)**2-(v/1200.)**2)
    with np.load(smooth_stem.with_suffix(".npz"), allow_pickle=False) as s, \
         np.load(tid_stem.with_suffix(".npz"), allow_pickle=False) as t:
        h00, h01, ds = complex(s["H_bg"]), complex(s["H_total"]), complex(s["DeltaH"])
        h10, h11, dt = complex(t["H_bg"]), complex(t["H_total"]), complex(t["DeltaH"])
        np.savez_compressed(OUT/"results.npz", earth_radius_km=case.earth_radius_km,
            frequency_mhz=case.frequency_mhz, smooth_path_ecef_km=s["path_ecef_km"],
            tid_path_ecef_km=t["path_ecef_km"],
            tx_ecef_km=geocentric_to_ecef(case.tx_lat_deg, case.tx_lon_deg, 0., case.earth_radius_km),
            rx_ecef_km=reference["rx"]["center_ecef_km"], body_center_ecef_km=body["center_ecef_km"],
            body_basis_ecef=basis, body_plane_coordinates_m=q, body_plane_ne_smooth_m3=ne0,
            body_plane_ne_tid_m3=ne1, body_plane_delta_ne_m3=body_delta,
            smooth_rx_intersection_ecef_km=s["rx_intersection_ecef_km"],
            tid_rx_intersection_ecef_km=t["rx_intersection_ecef_km"],
            H00=h00, H01=h01, H10=h10, H11=h11, delta_H_smooth=ds, delta_H_tid=dt,
            power_smooth_W=s["power_components_W"], power_tid_W=t["power_components_W"],
            delta_error_abs_smooth=smooth_budget["delta_estimate_abs"],
            delta_error_abs_tid=tid_budget["delta_estimate_abs"])
    def acceptance(z, error):
        low_power = abs(z)**2 < 1.e-8
        threshold = 5.e-6 if low_power else .05*abs(z)
        return {"estimated_error_abs": float(error), "threshold_abs": float(threshold),
                "low_power": bool(low_power), "pass": bool(error <= threshold)}
    acceptance_checks = {
        "H00": acceptance(h00, smooth_budget["background_estimate_abs"]),
        "H01": acceptance(h01, smooth_budget["background_estimate_abs"]+smooth_budget["delta_estimate_abs"]),
        "H10": acceptance(h10, tid_budget["background_estimate_abs"]),
        "H11": acceptance(h11, tid_budget["background_estimate_abs"]+tid_budget["delta_estimate_abs"]),
        "DeltaH_smooth": acceptance(ds, smooth_budget["delta_estimate_abs"]),
        "DeltaH_tid": acceptance(dt, tid_budget["delta_estimate_abs"])}
    source_samples = {name: json.loads((OUT/f"source_sampling_{name}.json").read_text(encoding="utf-8"))
                      for name in ("smooth", "tid")}
    convergence = {}
    for name in ("smooth", "tid"):
        rows = [(51, 480, 6., 6., "standard", True), (101, 480, 6., 6., "standard", False),
                (101 if name == "tid" else 51, 960, 6., 6., "standard", False),
                (101 if name == "tid" else 51, 640, 8., 6., "standard", False)]
        if name == "tid":
            rows += [(135, 480, 6., 8., "standard", False), (101, 480, 6., 6., "refined", False)]
            for layers in (960, 1920):
                if (OUT/f"tid_51x{layers}_span6_extent6_src31.json").exists():
                    rows.append((51, layers, 6., 6., "standard", False))
        convergence[name] = []
        for n, layers, span, extent, variant, split in rows:
            item, _ = _read_case(name, n, layers, span, extent, variant, split)
            convergence[name].append({key: item.get(key) for key in (
                "grid", "slices", "span_sigma", "ds_m", "extent_factor", "beam_variant", "DeltaH",
                "H_bg", "window_up_scattered_power_W", "window_background_up_power_W",
                "window_unitarity_residual", "left_incident_power_W", "mid_incident_power_W")})
    old_path = Path(__file__).resolve().parents[1]/"output2/ray_wave_oneway/s4/s4u_tid/tid_05_101x9.json"
    old = json.loads(old_path.read_text(encoding="utf-8"))
    interaction = dt-ds
    error_sum = smooth_budget["delta_estimate_abs"]+tid_budget["delta_estimate_abs"]
    summary = {"status": "pending_independent_review", "frequency_mhz": case.frequency_mhz,
        "tid_parameters": params, "source_contract": "fixed physical E/H, 31x31 sampling, 41x41 check",
        "receiver_contract": "fixed ECEF center, plane, aperture, polarization and carrier",
        "local_body_contract": "same absolute deltaNe=N0*eta at fixed ECEF position",
        "smooth": smooth_info, "tid": tid_info, "source_sampling": source_samples,
        "responses": {"H00": _complex(h00), "H01": _complex(h01), "H10": _complex(h10),
                      "H11": _complex(h11), "DeltaH_smooth": _complex(ds), "DeltaH_tid": _complex(dt),
                      "interaction": _complex(interaction), "interaction_abs": float(abs(interaction))},
        "smooth_error_estimate": smooth_budget, "tid_error_estimate": tid_budget,
        "acceptance_checks": acceptance_checks, "numerical_convergence": convergence,
        "prior_5percent": {"source": str(old_path), "DeltaH": old["DeltaH"],
             "window_up_scattered_power_W": old["window_up_scattered_power_W"],
             "window_background_up_power_W": old["window_background_up_power_W"],
             "window_omitted_rx_amplitude_bound": old["window_omitted_rx_amplitude_bound"]},
        "interaction_error_estimate_abs_sum": float(error_sum),
        "interaction_over_estimate": float(abs(interaction)/max(error_sum, 1.e-300)),
        "estimate_scope": "finite sampled single-O adiabatic/paraxial model, matched endpoint "
                          "and source EH residual cone; not a continuous strict error bound"}
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("S4v budgets", smooth_budget["delta_estimate_relative"], tid_budget["delta_estimate_abs"],
          "all response checks", all(v["pass"] for v in acceptance_checks.values()), flush=True)
    return summary


def run_complete():
    """Reproduce the 5% contract, reusing only parameter-matched local assets."""
    from .ecef_tid_ground import build_tid_beam
    reference = fixed_contract()
    try:
        _case_beam("tid", reference, "standard")
    except FileNotFoundError:
        build_tid_beam(.05, output_dir=OUT)
    try:
        _case_beam("tid", reference, "refined")
    except FileNotFoundError:
        build_tid_beam(.05, neighbor_m=15., momentum_step_rad_m=1.e-5,
                       variant="refined", output_dir=OUT)
    jobs = [
        ("smooth", 51, 480, 6., 6., "standard", True),
        ("smooth", 101, 480, 6., 6., "standard", False),
        ("smooth", 51, 960, 6., 6., "standard", False),
        ("smooth", 51, 640, 8., 6., "standard", False),
        ("tid", 51, 480, 6., 6., "standard", True),
        ("tid", 101, 480, 6., 6., "standard", False),
        ("tid", 101, 960, 6., 6., "standard", False),
        ("tid", 101, 640, 8., 6., "standard", False),
        ("tid", 135, 480, 6., 8., "standard", False),
        ("tid", 101, 480, 6., 6., "refined", False),
        ("tid", 51, 960, 6., 6., "standard", False),
        ("tid", 51, 1920, 6., 6., "standard", False)]
    for name, grid, slices, span, extent, variant, split in jobs:
        try:
            info, stem = _read_case(name, grid, slices, span, extent, variant, split)
            if (info.get("source_grid") != 31 or info.get("tid_parameters") != _models(.05)[3] or
                    not stem.with_suffix(".npz").exists()):
                raise ValueError("case asset metadata is inconsistent")
            print(f"S4v reuse {stem.name}", flush=True)
        except FileNotFoundError:
            run_case(name, grid=grid, slices=slices, span_sigma=span,
                     extent_factor=extent, variant=variant, with_split=split)
    zero = OUT/"tid_15x60_span6_extent6_src31_strength0.npz"
    if not zero.exists():
        run_case("tid", grid=15, slices=60, strength=0.)
    source_diagnostics("smooth")
    source_diagnostics("tid")
    summary = compile_results()
    if not all(item["pass"] for item in summary["acceptance_checks"].values()):
        raise RuntimeError("S4v finite-sample response budget has not closed")
    return summary
