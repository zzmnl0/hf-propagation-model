"""Controlled anisotropic Maxwell thin window on the descending AH branch.

Each transverse point uses the actual Chapman Ne, ECEF B and local tangent
wavevector. Piecewise 4x4 Maxwell layers produce same-port S and S0. Their
complete forward O difference is propagated as a two-dimensional complex
field to a single fixed ground RX. A split-step diffraction control and bounds
for generated X/upgoing energy delimit this thin-window approximation.
"""
from __future__ import annotations

from dataclasses import replace
import json
import numpy as np
from scipy.constants import c, epsilon_0, mu_0
from scipy.linalg import expm
from models.ne_provider_geocentric import ChapmanGeocentricNeProvider3D

from models.vector_pe_3d import ETA0_OHM, cold_plasma_dielectric_tensor, dielectric_tensor_local
from .ecef_ground_receiver import ground_response
from .ecef_ground_source_link import OUT, controlled_model, load_ground_rays
from .ecef_receiver_integral import gaussian_input, grid_integral, receiver_kernel
from .local_wave import MediumSnapshot, modal_ports, solve_slab
from .nonlinear_background import _redheffer


def _operators(ne, ku, kv, tensor_per_density, omega):
    """Vectorized scaled Berreman matrices in the same convention as S1."""
    eye = np.eye(3, dtype=complex)
    epsilon = eye+ne[..., None, None]*tensor_per_density
    ss = epsilon[..., 0, 0]
    inv = 1./ss
    su, sv = -epsilon[..., 0, 1]*inv, -epsilon[..., 0, 2]*inv
    vu = epsilon[..., 2, 1]-epsilon[..., 2, 0]*epsilon[..., 0, 1]*inv
    vv = epsilon[..., 2, 2]-epsilon[..., 2, 0]*epsilon[..., 0, 2]*inv
    uu = epsilon[..., 1, 1]-epsilon[..., 1, 0]*epsilon[..., 0, 1]*inv
    uv = epsilon[..., 1, 2]-epsilon[..., 1, 0]*epsilon[..., 0, 2]*inv
    vs, us = epsilon[..., 2, 0]*inv, epsilon[..., 1, 0]*inv
    result = np.empty(ne.shape+(4, 4), complex)
    result[..., 0, 0], result[..., 0, 1] = ku*su, ku*sv
    result[..., 0, 2] = ku*kv*inv/(omega*epsilon_0)
    result[..., 0, 3] = -ku*ku*inv/(omega*epsilon_0)+omega*mu_0
    result[..., 1, 0], result[..., 1, 1] = kv*su, kv*sv
    result[..., 1, 2] = kv*kv*inv/(omega*epsilon_0)-omega*mu_0
    result[..., 1, 3] = -kv*ku*inv/(omega*epsilon_0)
    result[..., 2, 0] = -ku*kv/(omega*mu_0)-omega*epsilon_0*vu
    result[..., 2, 1] = ku*ku/(omega*mu_0)-omega*epsilon_0*vv
    result[..., 2, 2], result[..., 2, 3] = -vs*kv, vs*ku
    result[..., 3, 0] = -kv*kv/(omega*mu_0)+omega*epsilon_0*uu
    result[..., 3, 1] = kv*ku/(omega*mu_0)+omega*epsilon_0*uv
    result[..., 3, 2], result[..., 3, 3] = us*kv, -us*ku
    scale = np.array([1., 1., ETA0_OHM, ETA0_OHM])
    return result*scale[:, None]/scale[None, :]


def _ports(operator, reference):
    values, vectors = np.linalg.eig(operator)
    flux = .5/ETA0_OHM*np.real(vectors[..., 0, :]*vectors[..., 3, :].conj()
                                -vectors[..., 1, :]*vectors[..., 2, :].conj())
    if np.max(abs(values.imag)) > 1.e-8 or np.any(np.sum(flux > 0., axis=-1) != 2):
        raise ValueError("thin window requires two propagating modes in each direction")
    order = np.argsort(-flux, axis=-1)
    output = []
    for direction, idx in ((0, order[..., :2]), (1, order[..., 2:])):
        pair = np.take_along_axis(vectors, idx[..., None, :], axis=-1)
        pair_flux = np.take_along_axis(flux, idx, axis=-1)
        pair = pair/np.sqrt(abs(pair_flux))[..., None, :]
        norm = np.linalg.norm(pair, axis=-2, keepdims=True)
        ref = reference[direction]
        score = abs(np.einsum("ai,...aj->...ij", ref.conj(), pair/norm))**2
        swap = score[..., 0, 1]+score[..., 1, 0] > score[..., 0, 0]+score[..., 1, 1]
        selected = np.where(swap[..., None], np.array([1, 0]), np.array([0, 1]))
        pair = np.take_along_axis(pair, selected[..., None, :], axis=-1)
        overlap = np.einsum("ai,...ai->...i", ref.conj(), pair)
        pair *= (overlap.conj()/np.maximum(abs(overlap), 1.e-30))[..., None, :]
        output.append(pair)
    return output


def _scattering(transfer, forward, backward):
    lhs = np.concatenate((transfer@backward, -forward), axis=-1)
    rhs = np.concatenate((-transfer@forward, backward), axis=-1)
    return np.linalg.solve(lhs, rhs)


def _chapman(case, positions):
    height = np.linalg.norm(positions, axis=-1)-case.earth_radius_km
    u = (height-case.hmf2_km)/case.ymf2_km
    peak = (case.fof2_mhz*1.e6/8.98)**2
    return peak*np.exp(np.clip(.5*(1.-u-np.exp(np.clip(-u, -700., 700.))), -745., 700.))


def _sample_ne(case, provider, positions):
    """Sample the same ECEF provider used by AH, on arbitrary array-shaped points."""
    if provider is None:
        return _chapman(case, positions)
    points = np.asarray(positions, dtype=float)
    if points.shape[-1] != 3:
        raise ValueError("positions must end in an ECEF coordinate")
    if isinstance(provider, ChapmanGeocentricNeProvider3D):
        h = np.linalg.norm(points, axis=-1) - provider.earth_radius_km
        u = (h-provider.hmF2_km)/provider.ymF2_km
        return provider.peak_Ne_m3*np.exp(np.clip(
            .5*(1.-u-np.exp(np.clip(-u, -700., 700.))), -745., 700.))
    result = np.fromiter((provider.get_Ne_ecef(p, case.earth_radius_km,
                                               case.medium_time_s)
                          for p in points.reshape(-1, 3)), dtype=float,
                         count=points.size//3)
    return result.reshape(points.shape[:-1])


def _context(beam, arrays, height_km=215., frequency_mhz=8.,
             center_ecef_km=None, tangent_rad_m=None, *, case=None, model=None,
             index_override=None):
    explicit_model = model is not None
    if (case is None) != (model is None):
        raise ValueError("case and model must be supplied together")
    if not explicit_model:
        case, model = controlled_model(frequency_mhz)
    positions = arrays["start_ecef_km"]+beam["samples_relative_m"][0, :, :3]/1000.
    height = np.linalg.norm(positions, axis=1)-case.earth_radius_km
    apex = int(np.argmax(height))
    index = apex+int(np.argmin(abs(height[apex:]-height_km)))
    if index_override is not None:
        index = int(index_override)
        if index < apex or index >= len(height):
            raise ValueError("window index must be on the descending branch")
    center = positions[index] if center_ecef_km is None else np.asarray(center_ecef_km, float)
    basis = beam["basis_suv_ecef"][index]
    snapshot = MediumSnapshot.from_ah_model(model, center, case.medium_time_s)
    tangent = beam["p_rad_m"][0, index] if tangent_rad_m is None else np.asarray(tangent_rad_m, float)
    center_ports = modal_ports(snapshot, basis, *tangent)
    scale = np.array([1., 1., ETA0_OHM, ETA0_OHM])
    references = []
    for modes in (center_ports.forward, center_ports.backward):
        state = np.column_stack([scale*p.state for p in modes])
        references.append(state/np.linalg.norm(state, axis=0))
    eps_ref = dielectric_tensor_local(cold_plasma_dielectric_tensor(
        snapshot.omega, 1.e10, snapshot.B_ecef_T, snapshot.collision_s,
        plasma_coefficient=snapshot.plasma_coefficient), basis)
    tensor = (eps_ref-np.eye(3))/1.e10
    magnetic = basis[:, 1:].T@snapshot.B_ecef_T
    parallel = magnetic/np.linalg.norm(magnetic)
    perpendicular = np.array([-parallel[1], parallel[0]])
    return {"case": case, "model": model, "background_provider": model.provider if explicit_model else None,
            "index": index, "center": center,
            "height_km": float(np.linalg.norm(center)-case.earth_radius_km), "basis": basis, "snapshot": snapshot,
            "tangent": tangent, "references": references, "tensor": tensor,
            "parallel": parallel, "perpendicular": perpendicular}


def _fft_advance(field, dx, distance_m, k0):
    k = 2.*np.pi*np.fft.fftfreq(field.shape[0], d=dx)
    ku, kv = np.meshgrid(k, k, indexing="ij")
    return np.fft.ifft2(np.fft.fft2(field)*np.exp(-.5j*distance_m*(ku*ku+kv*kv)/k0))


def _screen(beam, arrays, context, n, slices, *, strength=.05,
            sigma_s_m=200., parallel_radius_m=4000., perpendicular_radius_m=1200.,
            incident_override=None, H_bg_override=None, fixed_body=None,
            receiver_kernel_override=None, extent_factor=4.5,
            perturbation_reference_provider=None, capture_density=False):
    case, basis = context["case"], context["basis"]
    j = context["index"]
    radius = np.sqrt(2./np.min(np.linalg.eigvalsh(beam["Z_rad_m2"][j].imag)))
    if not np.isfinite(extent_factor) or extent_factor <= 0.:
        raise ValueError("window extent factor must be finite and positive")
    extent = extent_factor*radius
    axis = np.linspace(-extent, extent, n)
    du = axis[1]-axis[0]
    u, v = np.meshgrid(axis, axis, indexing="ij")
    q = np.stack((u, v), axis=-1)
    position = context["center"]+q@basis[:, 1:].T/1000.
    ne_mid = _sample_ne(case, context["background_provider"], position)
    tangents = context["tangent"]+q@beam["Z_rad_m2"][j].real.T
    ku, kv = tangents[..., 0], tangents[..., 1]
    op_mid = _operators(ne_mid, ku, kv, context["tensor"], context["snapshot"].omega)
    forward, backward = _ports(op_mid, context["references"])
    shape = (n, n, 4, 4)
    total_transfer = np.broadcast_to(np.eye(4, dtype=complex), shape).copy()
    bg_transfer = total_transfer.copy()
    thickness = 6.*sigma_s_m
    ds = thickness/slices
    coordinate_s = -thickness/2.+(np.arange(slices)+.5)*ds
    par = q@context["parallel"]
    perp = q@context["perpendicular"]
    body = np.exp(-(par/parallel_radius_m)**2-(perp/perpendicular_radius_m)**2)
    if fixed_body is not None:
        offset = 1000.*(position-fixed_body["center_ecef_km"])
        par = offset@fixed_body["parallel_ecef"]
        perp = offset@fixed_body["perpendicular_ecef"]
        along = offset@fixed_body["longitudinal_ecef"]
        body = np.exp(-(par/parallel_radius_m)**2-(perp/perpendicular_radius_m)**2
                      -(along/sigma_s_m)**2)
    forward_layers, background_layers = [], []
    density_samples = []
    k0 = 2.*np.pi*case.frequency_mhz*1.e6/c
    for s in coordinate_s:
        points = position+s*basis[:, 0]/1000.
        ne = _sample_ne(case, context["background_provider"], points)
        if fixed_body is None:
            fraction = strength*body*np.exp(-(s/sigma_s_m)**2)
        else:
            offset = 1000.*(points-fixed_body["center_ecef_km"])
            fraction = strength*np.exp(-((offset@fixed_body["parallel_ecef"])/parallel_radius_m)**2
                                       -((offset@fixed_body["perpendicular_ecef"])/perpendicular_radius_m)**2
                                       -((offset@fixed_body["longitudinal_ecef"])/sigma_s_m)**2)
        base_op = _operators(ne, ku, kv, context["tensor"], context["snapshot"].omega)
        if perturbation_reference_provider is None:
            ne_total = ne*(1.+fraction)
        else:
            ne_total = ne + _sample_ne(case, perturbation_reference_provider, points)*fraction
        if capture_density:
            density_samples.append((points.copy(), ne.copy(), ne_total.copy()))
        total_op = _operators(ne_total, ku, kv, context["tensor"], context["snapshot"].omega)
        base = expm(1j*base_op*ds)
        total = expm(1j*total_op*ds)
        bg_transfer = base@bg_transfer
        total_transfer = total@total_transfer
        background_layers.append(_scattering(base, forward, backward)[..., 2, 0])
        forward_layers.append(_scattering(total, forward, backward)[..., 2, 0])
    s0 = _scattering(bg_transfer, forward, backward)
    scat = _scattering(total_transfer, forward, backward)
    delta = scat-s0
    bg_oo = s0[..., 2, 0]
    if np.min(abs(bg_oo)) < .9:
        raise ValueError("thin-screen background port is not transparently transmitted")
    kernel = (receiver_kernel(beam, arrays, j) if receiver_kernel_override is None
              else receiver_kernel_override)
    incident = (gaussian_input(kernel, q) if incident_override is None
                else np.asarray(incident_override, complex))
    if incident.shape != q.shape[:2] or not np.all(np.isfinite(incident)):
        raise ValueError("incident field does not match the physical window grid")
    delta_field = incident*delta[..., 2, 0]/bg_oo
    delta_h = grid_integral(kernel, delta_field, q, du)
    h_bg = complex(beam["H_bg"]) if H_bg_override is None else complex(H_bg_override)
    power_x = float(np.sum(abs(incident)**2*abs(delta[..., 3, 0])**2)*du**2)
    power_up = float(np.sum(abs(incident)**2*np.sum(abs(delta[..., :2, 0])**2, axis=-1))*du**2)
    power_bg_x = float(np.sum(abs(incident)**2*abs(s0[..., 3, 0])**2)*du**2)
    power_bg_up = float(np.sum(abs(incident)**2*np.sum(abs(s0[..., :2, 0])**2, axis=-1))*du**2)
    # The upper path returns the left-backward wave as a left-forward
    # incident wave; repeated visits are controlled by left reflection S11.
    max_feedback = float(np.linalg.svd(scat[..., :2, :2], compute_uv=False)[..., 0].max())
    if max_feedback >= 1.:
        raise ValueError("thin-window feedback bound is not contractive")
    omitted_bound = (np.sqrt(power_x)+np.sqrt(power_up))/(1.-max_feedback)

    # The same midpoint field, fixed RX, and Maxwell layer O transmissions are
    # used with inter-layer transverse paraxial diffraction as a thinness test.
    start_field = _fft_advance(incident, du, -thickness/2., k0)
    with_body, without_body = start_field.copy(), start_field.copy()
    for t1, t0 in zip(forward_layers, background_layers):
        with_body = _fft_advance(_fft_advance(with_body, du, ds/2., k0)*t1, du, ds/2., k0)
        without_body = _fft_advance(_fft_advance(without_body, du, ds/2., k0)*t0, du, ds/2., k0)
    difference = with_body-without_body
    for t0 in reversed(background_layers):
        difference = _fft_advance(difference, du, -ds/2., k0)/t0
        difference = _fft_advance(difference, du, -ds/2., k0)
    difference = _fft_advance(difference, du, thickness/2., k0)
    split_h = grid_integral(kernel, difference, q, du)
    split_error = abs(split_h-delta_h)/max(abs(split_h), 1.e-30)
    spectral = np.fft.fft2(delta_field)
    k = 2.*np.pi*np.fft.fftfreq(n, d=du)
    ku_s, kv_s = np.meshgrid(k, k, indexing="ij")
    angle = np.hypot(ku_s, kv_s)/k0
    weights = abs(spectral)**2
    sort = np.argsort(angle.ravel())
    cumulative = np.cumsum(weights.ravel()[sort])
    angle_999 = float(angle.ravel()[sort[np.searchsorted(cumulative, .999*cumulative[-1])]])
    result = {"n": n, "slices": slices, "grid_spacing_m": du, "coordinates_m": q,
            "S": scat, "S0": s0, "incident": incident, "delta_field": delta_field,
            "split_delta_field": difference, "delta_H": delta_h, "split_delta_H": split_h,
            "H_bg": h_bg, "H_total": h_bg+delta_h, "X_power_W": power_x,
            "up_power_W": power_up, "feedback_norm_bound": max_feedback,
            "background_X_power_W": power_bg_x, "background_up_power_W": power_bg_up,
            "omitted_rx_amplitude_bound": float(omitted_bound), "split_relative_error": float(split_error),
            "angular_spectrum_999_sin_theta": angle_999,
            "canonical_center_complex_residual": kernel["center_complex_residual"],
            "canonical_maslov_index": kernel["maslov_index"],
            "center_ne_m3": float(ne_mid[n//2, n//2]), "body": body,
            "longitudinal_coordinates_m": coordinate_s, "thickness_m": thickness,
            "sigma_s_m": sigma_s_m, "parallel_radius_m": parallel_radius_m,
            "perpendicular_radius_m": perpendicular_radius_m, "strength": strength,
            "mid_ne_m3": ne_mid, "tangents_rad_m": tangents}
    if capture_density:
        result["density_points_ecef_km"] = np.stack([item[0] for item in density_samples])
        result["density_background_m3"] = np.stack([item[1] for item in density_samples])
        result["density_total_m3"] = np.stack([item[2] for item in density_samples])
    return result


def _complex(value):
    return [float(value.real), float(value.imag)]


def run_ground_scatter():
    arrays, _ = load_ground_rays()
    with np.load(OUT/"background_fine.npz") as f:
        beam = {name: f[name] for name in f.files}
    context = _context(beam, arrays)
    print("S4r-b coarse Maxwell screen", flush=True)
    coarse = _screen(beam, arrays, context, 61, 5)
    print("S4r-b fine Maxwell screen", flush=True)
    fine = _screen(beam, arrays, context, 101, 9)
    print("S4r-b zero-perturbation screen", flush=True)
    zero = _screen(beam, arrays, context, 15, 3, strength=0.)
    hb, ht, dh = fine["H_bg"], fine["H_total"], fine["delta_H"]
    fields = {k: fine[k] for k in ("coordinates_m", "S", "S0", "incident", "delta_field",
                                    "split_delta_field", "body", "mid_ne_m3", "tangents_rad_m")}
    fields.update(H_bg=hb, H_total=ht, DeltaH=dh, center_ecef_km=context["center"],
                  basis_suv_ecef=context["basis"], B_ecef_T=context["snapshot"].B_ecef_T,
                  parallel_uv=context["parallel"], perpendicular_uv=context["perpendicular"])
    np.savez_compressed(OUT/"scatter_fields.npz", **fields)
    summary = {"scope": "one controlled Chapman ECEF ground TX/O reflection/anisotropic thin window/fixed RX",
        "H_bg": _complex(hb), "H_total": _complex(ht), "DeltaH": _complex(dh),
        "received_power_bg_W": float(abs(hb)**2), "received_power_total_W": float(abs(ht)**2),
        "delta_identity_error": float(abs(ht-hb-dh)),
        "window_center_ecef_km": context["center"].tolist(), "window_height_km": context["height_km"],
        "B_ecef_T": context["snapshot"].B_ecef_T.tolist(),
        "parallel_uv": context["parallel"].tolist(), "perpendicular_uv": context["perpendicular"].tolist(),
        "coarse_grid": [coarse["n"], coarse["slices"]], "fine_grid": [fine["n"], fine["slices"]],
        "grid_spacing_m": fine["grid_spacing_m"], "Ne_center_m3": fine["center_ne_m3"],
        "body_fraction_peak": fine["strength"], "body_sigma_s_m": fine["sigma_s_m"],
        "window_thickness_m": fine["thickness_m"],
        "parallel_radius_m": fine["parallel_radius_m"], "perpendicular_radius_m": fine["perpendicular_radius_m"],
        "complex_delta_grid_layer_refinement_relative": float(abs(dh-coarse["delta_H"])/max(abs(dh), 1.e-30)),
        "split_step_delta_H": _complex(fine["split_delta_H"]),
        "split_step_vs_screen_delta_relative": fine["split_relative_error"],
        "zero_delta_H_abs": float(abs(zero["delta_H"])),
        "zero_max_S_minus_S0": float(np.max(abs(zero["S"]-zero["S0"]))),
        "X_scattered_power_W": fine["X_power_W"], "upgoing_scattered_power_W": fine["up_power_W"],
        "local_feedback_norm_bound": fine["feedback_norm_bound"],
        "omitted_rx_amplitude_bound": fine["omitted_rx_amplitude_bound"],
        "omitted_bound_relative_to_Hbg": fine["omitted_rx_amplitude_bound"]/abs(hb),
        "angular_spectrum_999_sin_theta": fine["angular_spectrum_999_sin_theta"],
        "kernel_center_complex_residual": fine["canonical_center_complex_residual"],
        "kernel_maslov_index": fine["canonical_maslov_index"],
        "method": "2D local 4x4 Maxwell S/S0 layers, scalar-O interlayer Fresnel control, AH paraxial RX integral",
        "limitations": "thin-window control only; other generated modes bounded, not individually traced"}
    (OUT/"scatter_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"S4r-b H_bg={hb}; H_total={ht}; DeltaH={dh}", flush=True)
    print(f"refine={summary['complex_delta_grid_layer_refinement_relative']:.3g}; split={fine['split_relative_error']:.3g}; omitted={summary['omitted_bound_relative_to_Hbg']:.3g}", flush=True)
    return summary
