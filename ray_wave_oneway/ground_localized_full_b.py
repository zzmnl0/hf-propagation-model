"""Same-source finite-Gaussian ground link with a localized full-B window.

The calculation is a controlled, collisionless planar medium.  A two-sided
Maxwell-Galerkin window is closed against the full-field reflection operator
and the lower interface.  Source and receiver use the S4p 8 km, 1 W contract.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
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
from .galerkin import midpoint_grid, solve_galerkin_slab
from .ground_gaussian_full_b import OUT as GAUSSIAN_OUT, spatial_origins
from .ground_periodic_full_b import _insert_block, _transmission
from .ground_periodic_full_b import (
    GroundPeriodicCase, REFERENCE_BASIS_SUV_ECEF, _field, _interface,
    _reflection_in_window_gauge)
from .layered_reflection import layered_reflection_operator
from .local_wave import MediumSnapshot, modal_ports
from .propagation import prepare_windows


OUT = Path(__file__).resolve().parents[1] / "output2/ray_wave_oneway/s4/s4q_ground_localized"


@dataclass(frozen=True)
class LocalizedCase:
    source_radius_m: float = 8000.
    receiver_radius_m: float = 8000.
    source_power_W: float = 1.
    irregularity_radius_u_m: float = 8000.
    irregularity_radius_v_m: float = 8000.
    irregularity_fraction: float = .05
    body_center_uv_m: tuple = (100200., 7500.)


def _gaussian_reference(case):
    """Load the accepted fixed RX and the independent direct-branch overlap."""
    path = GAUSSIAN_OUT / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    medium = summary["medium_case"]
    required = {"frequency_hz": case.frequency_hz,
                "plasma_coefficient": case.plasma_coefficient,
                "x_at_window": case.x_at_window,
                "x_slope_per_km": case.x_slope_per_km,
                "carrier_u_over_k0": case.carrier_u_over_k0,
                "carrier_v_over_k0": case.carrier_v_over_k0,
                "vacuum_height_km": case.vacuum_height_km,
                "uniform_plasma_km": case.uniform_plasma_km,
                "irregularity_thickness_m": case.irregularity_thickness_m,
                "reflector_buffer_km": case.reflector_buffer_km,
                "reflector_step_m": case.reflector_step_m,
                "earth_radius_km": case.earth_radius_km}
    if (any(float(medium[key]) != float(value) for key, value in required.items())
            or not np.allclose(medium["field_suv_T"], case.field_suv_T, rtol=0., atol=1.e-18)
            or summary["source_power_W"] != 1. or summary["source_radius_m"] != 8000.
            or summary["receiver_radius_m"] != 8000.):
        raise ValueError("S4p Gaussian source, receiver, or background differs")
    direct = summary["H_direct_nonperiodic"]
    bg = summary["H_bg"]
    return (np.asarray(summary["receiver_offset_uv_m"], float),
            complex(direct["real"], direct["imag"]), complex(bg["real"], bg["imag"]))


def _full_normalization(width, f, carrier, radius):
    # Same lattice spacing and normalization as ground_gaussian_full_b.
    size = int(round(width / 937.5))
    if size % 2 or size < 32:
        raise ValueError("unsupported Gaussian source lattice")
    q = 2*np.pi*np.fft.fftfreq(size, d=width/size)
    qu, qv = np.meshgrid(q, q, indexing="ij")
    k0 = 2*np.pi*f/c
    ks2 = np.maximum(k0*k0-(carrier[0]+qu)**2-(carrier[1]+qv)**2, 0.)
    weight = np.exp(-radius*radius*(qu*qu+qv*qv)/4.)
    return float(np.sqrt(np.sum(np.sqrt(ks2)/k0*weight*weight)))


def _source_and_receiver(case, config, indices, width, carrier, tangent, rx):
    q = 2*np.pi*indices/width
    k0 = 2*np.pi*case.frequency_hz/c
    ks2 = k0*k0 - np.sum(tangent*tangent, axis=1)
    if np.any(ks2 <= 0):
        raise ValueError("vacuum source has an evanescent retained order")
    weight = np.exp(-config.source_radius_m**2*np.sum(q*q, axis=1)/4.)
    weight *= np.sqrt(np.sqrt(ks2)/k0)
    weight /= _full_normalization(width, case.frequency_hz, carrier, config.source_radius_m)
    source = np.zeros((len(indices), 2), complex)
    receiver = np.zeros_like(source)
    source[:, 0] = np.sqrt(config.source_power_W)*weight
    receiver[:, 0] = weight*np.exp(-1j*(tangent @ rx))
    return source.ravel(), receiver.ravel()


def _blocks(case, indices, window, cache):
    f, coefficient = case.frequency_hz, case.plasma_coefficient
    b = np.asarray(case.field_suv_T)
    ne0 = case.x_at_window*f*f/coefficient
    gradient = case.x_slope_per_km*f*f/coefficient
    m = 2*len(indices)
    p11, p12, p21, p22, R = [np.zeros((m, m), complex) for _ in range(5)]
    up, down = np.empty(m, complex), np.empty(m, complex)
    vacuum = MediumSnapshot(f, 0., np.array([case.earth_radius_km, 0., 0.]), 0., b, 0.,
                            coefficient, case.earth_radius_km, COORDINATE_MODEL, .02)
    vac_ports = []
    turn_heights = []
    for i, (kt, slab) in enumerate(zip(window["tangent_k_rad_m"], window["slabs"])):
        vp, pp = modal_ports(vacuum, np.eye(3), *kt), slab.left_ports
        vac_ports.append(vp)
        interface = _interface(vp, pp)
        pu = np.diag(np.exp(1j*np.array([p.k_suv_rad_m[0] for p in pp.forward])
                            * case.uniform_plasma_km*1000.))
        pd = np.diag(np.exp(-1j*np.array([p.k_suv_rad_m[0] for p in pp.backward])
                            * case.uniform_plasma_km*1000.))
        sl = slice(2*i, 2*i+2)
        p11[sl, sl] = interface[:2, :2]
        p12[sl, sl] = interface[:2, 2:] @ pd
        p21[sl, sl] = pu @ interface[2:, :2]
        p22[sl, sl] = pu @ interface[2:, 2:] @ pd
        up[sl] = np.exp(1j*np.array([p.k_suv_rad_m[0] for p in vp.forward])
                        * case.vacuum_height_km*1000.)
        down[sl] = np.exp(-1j*np.array([p.k_suv_rad_m[0] for p in vp.backward])
                          * case.vacuum_height_km*1000.)
        key = tuple(np.round(kt, 13))
        if key not in cache:
            reflection = layered_reflection_operator(
                f, *kt, ne0, gradient, b[2], coefficient, B_suv_T=b, start_height_km=0.,
                evanescent_buffer_km=case.reflector_buffer_km, step_m=case.reflector_step_m)
            cache[key] = reflection
            if len(cache) % 40 == 0:
                print(f"localized reflection spectra computed: {len(cache)}", flush=True)
        reflection = cache[key]
        R[sl, sl] = _reflection_in_window_gauge(reflection, slab.right_ports)
        turn_heights.append(reflection["turn_heights_km"])
    return {"p11": p11, "p12": p12, "p21": p21, "p22": p22, "R": R,
            "up": up, "down": down, "vac_ports": vac_ports,
            "turn_heights_km": np.asarray(turn_heights)}


def _close_window(window_S, blocks, incident):
    """Close the upper reflector and the lower interface, retaining ports."""
    m = len(incident)
    s11, s12 = window_S[:m, :m], window_S[:m, m:]
    s21, s22 = window_S[m:, :m], window_S[m:, m:]
    R = blocks["R"]
    A = np.linalg.solve(np.eye(m)-R @ s22, R @ s21)
    reflected = s11 + s12 @ A
    F = np.linalg.solve(np.eye(m)-blocks["p22"] @ reflected, blocks["p21"] @ incident)
    B = reflected @ F
    D = A @ F
    C = s21 @ F + s22 @ D
    out = blocks["p11"] @ incident + blocks["p12"] @ B
    r_top = np.linalg.norm(D-R @ C)/max(np.linalg.norm(D), 1.e-30)
    r_lower = np.linalg.norm(F-blocks["p21"] @ incident-blocks["p22"] @ B)/max(np.linalg.norm(F), 1.e-30)
    return {"output_at_interface": out, "window_forward_in": F, "window_backward_out": B,
            "window_forward_out": C, "window_backward_in": D,
            "feedback_residual": float(max(r_top, r_lower))}


def _density(config, width, samples, ne0, shift_uv=(0., 0.), strength=None):
    u, v = midpoint_grid([width, width], samples)
    # Keep the physical body fixed if the computational origin is translated.
    du = (u + shift_uv[0] + width/2.) % width - width/2.
    dv = (v + shift_uv[1] + width/2.) % width - width/2.
    fraction = config.irregularity_fraction if strength is None else float(strength)
    envelope = np.exp(-du[:, None]**2/config.irregularity_radius_u_m**2
                      -dv[None, :]**2/config.irregularity_radius_v_m**2)
    return ne0*(1. + fraction*envelope)


def _mode_coupling(delta, n_modes):
    # Mode indices repeat in both ports; block rows to limit temporary storage.
    ids = (np.arange(4*n_modes)//2) % n_modes
    norm2 = 0.
    for first in range(0, len(ids), 64):
        last = min(first + 64, len(ids))
        mask = ids[first:last, None] != ids[None, :]
        off_diagonal = delta[first:last][mask]
        norm2 += float(np.vdot(off_diagonal, off_diagonal).real)
    return float(np.sqrt(norm2))


def _uniform_window_scattering(window):
    """Exact independent-mode scattering of the homogeneous window."""
    count = len(window["slabs"])
    m = 2*count
    scattering = np.zeros((2*m, 2*m), dtype=complex)
    for index, slab in enumerate(window["slabs"]):
        _insert_block(scattering, _transmission(slab.left_ports, slab.thickness_m),
                      index, m)
    return scattering


def _evaluate(case, config, width, n, samples, rx, direct_h, cache, *,
              origin_shift=(0., 0.), strength=None, store_matrices=False):
    f, coefficient = case.frequency_hz, case.plasma_coefficient
    k0 = 2*np.pi*f/c
    carrier = k0*np.array([case.carrier_u_over_k0, case.carrier_v_over_k0])
    modes = np.arange(-(n//2), n//2+1)
    indices = np.array([(i, j) for i in modes for j in modes])
    ne0 = case.x_at_window*f*f/coefficient
    provider = _UniformProvider(case.earth_radius_km, ne0)
    model = RefractiveIndexAH3DECEF(
        provider, earth_radius_km=case.earth_radius_km, freq_MHz=f/1.e6,
        wave_mode="O", geomagnetic_provider=ConstantGeomagneticField3D(np.asarray(case.field_suv_T)),
        plasma_coefficient=coefficient, integration_profile="L2", **ONEWAY_AH_FD_SETTINGS)
    entrance = np.array([case.earth_radius_km + case.vacuum_height_km + case.uniform_plasma_km,
                         0., 0.])
    medium = MediumSnapshot.from_ah_model(model, entrance, 0.)
    window = prepare_windows(model, medium, entrance, np.eye(3), case.irregularity_thickness_m,
                             [width, width], indices, 0., carrier_kuv_rad_m=carrier)
    blocks = _blocks(case, indices, window, cache)
    source_global, receiver_global = _source_and_receiver(
        case, config, indices, width, carrier, window["tangent_k_rad_m"], rx)
    origin = np.asarray(config.body_center_uv_m) + np.asarray(origin_shift)
    shift_phase = np.repeat(np.exp(1j*(window["tangent_k_rad_m"] @ origin)), 2)
    source = source_global*shift_phase
    receiver = receiver_global*shift_phase
    incident = blocks["up"]*source
    ne = _density(config, width, samples, ne0, origin_shift, strength)
    S_bg = _uniform_window_scattering(window)
    S_total = solve_galerkin_slab(window, medium, ne)
    bg = _close_window(S_bg, blocks, incident)
    total = _close_window(S_total, blocks, incident)
    bg_out = blocks["down"]*bg["output_at_interface"]
    total_out = blocks["down"]*total["output_at_interface"]
    direct_out = blocks["down"]*(blocks["p11"] @ incident)
    H_raw_bg = np.vdot(receiver, bg_out)
    H_raw_total = np.vdot(receiver, total_out)
    H_direct_periodic = np.vdot(receiver, direct_out)
    H_bg = H_raw_bg-H_direct_periodic+direct_h
    H_total = H_raw_total-H_direct_periodic+direct_h
    H_delta = np.vdot(receiver, total_out-bg_out)
    captured = float(np.vdot(source_global, source_global).real)
    power_bg = float(np.vdot(bg_out, bg_out).real)
    power_total = float(np.vdot(total_out, total_out).real)
    def net(port):
        return float(np.vdot(port["window_forward_in"], port["window_forward_in"]).real
                     - np.vdot(port["window_backward_out"], port["window_backward_out"]).real)
    result = {"width_m": width, "n": n, "material_samples": samples, "indices": indices,
              "tangent_k_rad_m": window["tangent_k_rad_m"], "origin_uv_m": origin,
              "source_global": source_global, "receiver_global": receiver_global,
              "source_local": source, "receiver_local": receiver, "shift_phase": shift_phase,
              "vac_ports": blocks["vac_ports"], "window": window, "blocks": blocks,
              "background": bg, "total": total, "background_out_local": bg_out,
              "total_out_local": total_out, "direct_out_local": direct_out,
              "H_bg": H_bg, "H_total": H_total, "H_delta": H_delta,
              "H_raw_bg": H_raw_bg, "H_raw_total": H_raw_total,
              "H_direct_periodic": H_direct_periodic, "captured_power_W": captured,
              "source_power_tail_W": config.source_power_W-captured,
              "energy_residual_bg_W": abs(power_bg-captured),
              "energy_residual_total_W": abs(power_total-captured),
              "window_net_bg_W": net(bg), "window_net_total_W": net(total),
              "feedback_residual": max(bg["feedback_residual"], total["feedback_residual"]),
              "delta_identity": abs(H_total-H_bg-H_delta),
              # The homogeneous background has no cross-harmonic terms.
              "cross_harmonic_operator_norm": _mode_coupling(S_total, len(indices)),
              "ne_min_m3": float(np.min(ne)), "ne_max_m3": float(np.max(ne))}
    if store_matrices:
        result.update(S_bg=S_bg, S_total=S_total, density_ne_m3=ne)
    return result


def _complex(value):
    return {"real": float(value.real), "imag": float(value.imag), "abs": float(abs(value))}


def _relative(a, b):
    return float(abs(a-b)/max(abs(b), 1.e-30))


def _summary_level(result):
    keep = ("width_m", "n", "material_samples", "captured_power_W", "source_power_tail_W",
            "energy_residual_bg_W", "energy_residual_total_W", "window_net_bg_W",
            "window_net_total_W", "feedback_residual", "delta_identity",
            "cross_harmonic_operator_norm", "ne_min_m3", "ne_max_m3")
    return {**{key: result[key] for key in keep},
            **{key: _complex(result[key]) for key in ("H_bg", "H_total", "H_delta")}}


def _reference_inputs(case, config, rx, direct_h):
    # JSON normalization converts dataclass tuples to the representation on disk.
    return json.loads(json.dumps({"case": asdict(case), "localized_case": asdict(config),
                                  "receiver_offset_uv_m": rx.tolist(),
                                  "H_direct_nonperiodic": _complex(direct_h)}))


def _load_reference_probes(case, config, rx, direct_h):
    """Load measured refinement runs and reject incompatible physical inputs."""
    root = OUT.parent
    paths = (root/"s4q_domain_probe_180km_n33_m67/summary.json",
             root/"s4q_resolution_probe_150km/summary.json")
    if not all(path.exists() for path in paths):
        raise FileNotFoundError("run the S4q 180 km domain and 150 km resolution probes first")
    wide, resolution = (json.loads(path.read_text(encoding="utf-8")) for path in paths)
    expected = _reference_inputs(case, config, rx, direct_h)
    legacy = any("input_contract" not in item for item in (wide, resolution))
    if legacy:
        # Earlier completed probes used the same fixed case but did not record
        # their complete inputs. Check the retained original run and the saved
        # 180 km spectral geometry; report the reconstructed provenance.
        initial = root/"s4q_ground_localized_initial_failure"
        if not (initial/"summary.json").exists() or not (initial/"localized_fields.npz").exists():
            raise FileNotFoundError("legacy probe inputs need the retained initial S4q snapshot")
        original = json.loads((initial/"summary.json").read_text(encoding="utf-8"))
        with np.load(initial/"localized_fields.npz") as saved:
            recorded_direct = complex(saved["H_direct_nonperiodic"])
        if (original["case"] != expected["case"] or
                original["localized_case"] != expected["localized_case"] or
                not np.allclose(original["receiver_offset_uv_m"], rx, rtol=0., atol=1.e-8) or
                abs(recorded_direct-direct_h) > 1.e-12):
            raise ValueError("initial S4q snapshot does not match current source/receiver contract")
    for item in (wide, resolution):
        if "input_contract" in item:
            recorded = item["input_contract"]
            recorded_direct = complex(recorded["H_direct_nonperiodic"]["real"],
                                      recorded["H_direct_nonperiodic"]["imag"])
            if (recorded["case"] != expected["case"] or
                    recorded["localized_case"] != expected["localized_case"] or
                    not np.allclose(recorded["receiver_offset_uv_m"], rx, rtol=0., atol=1.e-8) or
                    abs(recorded_direct-direct_h) > 1.e-12):
                raise ValueError("S4q reference probe inputs do not match the current physical contract")
    wl, levels = wide["level"], resolution["levels"]
    if ((wl["width_m"], wl["n"], wl["material_samples"]) != (180000., 33, 67) or
            len(levels) != 2 or
            [(x["width_m"], x["n"], x["material_samples"]) for x in levels] !=
            [(150000., 27, 55), (150000., 27, 83)]):
        raise ValueError("unexpected S4q reference domain or resolution")
    fields_path = paths[0].parent/"feedback_field.npz"
    with np.load(fields_path) as fields:
        indices = fields["indices"]
        modes = np.arange(-16, 17)
        expected_indices = np.array([(i, j) for i in modes for j in modes])
        carrier = (2*np.pi*case.frequency_hz/c)*np.array(
            [case.carrier_u_over_k0, case.carrier_v_over_k0])
        expected_k = carrier + 2*np.pi*expected_indices/180000.
        u, v = fields["u_m"], fields["v_m"]
        expected_u = ((np.arange(len(u)) + .5)/len(u)-.5)*180000.
        expected_v = ((np.arange(len(v)) + .5)/len(v)-.5)*180000.
        if (not np.array_equal(indices, expected_indices) or
                not np.allclose(fields["tangent_k_rad_m"], expected_k, rtol=0., atol=1.e-12) or
                not np.allclose(u, expected_u, rtol=0., atol=1.e-8) or
                not np.allclose(v, expected_v, rtol=0., atol=1.e-8)):
            raise ValueError("180 km reference spectral or spatial geometry does not match")
        e, h = fields["electric"], fields["magnetic"]
        norm = np.sum(abs(e)**2 + abs(ETA0_OHM*h)**2, axis=-1)
        edge = (abs(u[:, None]) >= 85000.) | (abs(v[None, :]) >= 85000.)
        total_norm = float(norm.sum())
        if not np.isfinite(total_norm) or total_norm <= 0.:
            raise ValueError("180 km reference feedback field has invalid norm")
        edge_fraction = float(norm[edge].sum()/total_norm)
    if abs(edge_fraction-wide["window_delta_backward_edge"]["5km"]["field_norm_fraction"]) > 1.e-10:
        raise ValueError("180 km reference edge diagnostic disagrees with saved fields")
    provenance = ("legacy probe input identity reconstructed from initial S4q snapshot and "
                  "fixed probe setup; saved 180 km spectral geometry and edge field verified"
                  if legacy else "full input contracts and saved 180 km field geometry verified")
    return wide, resolution, provenance


def _level_as_result(level):
    return {name: complex(level[name]["real"], level[name]["imag"])
            for name in ("H_bg", "H_total", "H_delta")}


def _feedback_diagnostics(result):
    """Window down-going difference field in its periodic local domain."""
    delta = result["total"]["window_backward_out"]-result["background"]["window_backward_out"]
    ports = [slab.left_ports for slab in result["window"]["slabs"]]
    width = result["width_m"]
    u, v, e, h = _field(delta, ports, result["tangent_k_rad_m"], [width, width],
                         direction="backward", size=96)
    norm = np.sum(abs(e)**2 + abs(ETA0_OHM*h)**2, axis=-1)
    flux = -.5*np.real(np.cross(e, np.conj(h))[..., 0])
    peak = np.unravel_index(np.argmax(norm), norm.shape)
    edges = {}
    for border_km in (5., 10.):
        mask = (abs(u[:, None]) >= width/2.-border_km*1000.) | (abs(v[None, :]) >= width/2.-border_km*1000.)
        edges[str(int(border_km))+"km"] = {"field_norm_fraction": float(norm[mask].sum()/norm.sum()),
                                           "signed_flux_fraction": float(flux[mask].sum()/flux.sum())}
    return u, v, e, h, {"edge": edges,
                        "peak_uv_km": [float(u[peak[0]]/1000.), float(v[peak[1]]/1000.)]}


def _ensure_gaussian_reference(case):
    if not (GAUSSIAN_OUT/"summary.json").exists():
        from .ground_gaussian_full_b import run_gaussian_background
        print("S4q missing reference: generating S4p Gaussian background", flush=True)
        run_gaussian_background(case)


def run_ground_localized():
    case, config = GroundPeriodicCase(), LocalizedCase()
    _ensure_gaussian_reference(case)
    rx, direct_h, s4p_bg = _gaussian_reference(case)
    if config.source_radius_m != config.receiver_radius_m:
        raise ValueError("the S4p reference currently uses equal source and receiver radii")
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    from .ground_localized_references import ensure_reference_artifacts
    ensure_reference_artifacts(OUT.parent, case, config, rx, direct_h)
    wide, resolution, reference_provenance = _load_reference_probes(case, config, rx, direct_h)
    cache = {}
    print("localized case: domain=150km spectrum=29 material=59", flush=True)
    selected = _evaluate(case, config, 150000., 29, 59, rx, direct_h, cache,
                         store_matrices=True)
    def comparisons(a, b):
        return {name+"_relative": _relative(a[name], b[name])
                for name in ("H_bg", "H_total", "H_delta")}
    reference_levels = resolution["levels"]
    refinement = {"150km_spectrum_27_to_29": comparisons(_level_as_result(reference_levels[0]), selected),
                  "150km_material_55_to_83": comparisons(_level_as_result(reference_levels[0]),
                                                           _level_as_result(reference_levels[1])),
                  "domain_150_to_180": comparisons(selected, _level_as_result(wide["level"]))}

    # Independent material resolution and coordinate reparameterization at
    # the smaller control grid; the physical object and source remain fixed.
    print("localized controls: material grid, zero density and shifted window", flush=True)
    material = _evaluate(case, config, 60000., 11, 47, rx, direct_h, cache)
    zero = _evaluate(case, config, 60000., 9, 19, rx, direct_h, cache, strength=0.)
    shifted = _evaluate(case, config, 60000., 11, 47, rx, direct_h, cache,
                        origin_shift=(1000., -500.))
    refinement["origin_shift"] = comparisons(material, shifted)
    feedback_u, feedback_v, feedback_e, feedback_h, feedback = _feedback_diagnostics(selected)
    source, receiver = selected["source_global"], selected["receiver_global"]
    local_to_global = np.conj(selected["shift_phase"])
    bg_global = selected["background_out_local"]*local_to_global
    total_global = selected["total_out_local"]*local_to_global
    direct_global = selected["direct_out_local"]*local_to_global
    delta_global = total_global-bg_global
    width = selected["width_m"]
    kt = selected["tangent_k_rad_m"]
    ports = selected["vac_ports"]
    phase_rx = np.repeat(np.exp(1j*(kt @ rx)), 2)
    field_args = (ports, kt, [width, width])
    u, v, tx_e, tx_h = _field(source, *field_args, direction="forward", size=96)
    _, _, rx_e, rx_h = _field(receiver*phase_rx, *field_args, direction="backward", size=96)
    _, _, bg_e, bg_h = _field((bg_global-direct_global)*phase_rx, *field_args,
                              direction="backward", size=96)
    _, _, total_e, total_h = _field((total_global-direct_global)*phase_rx, *field_args,
                                    direction="backward", size=96)
    _, _, delta_e, delta_h = _field(delta_global*phase_rx, *field_args, direction="backward", size=96)
    area = width*width
    def overlap(e, h):
        return -.25*area*np.mean((np.cross(np.conj(rx_e), h)+np.cross(e, np.conj(rx_h)))[..., 0])
    H_field_bg = overlap(bg_e, bg_h)+direct_h
    H_field_total = overlap(total_e, total_h)+direct_h
    H_field_delta = overlap(delta_e, delta_h)
    H_bg, H_total, H_delta = selected["H_bg"], selected["H_total"], selected["H_delta"]
    phase = np.exp(1j*.73)
    phase_H = np.vdot(receiver, phase*delta_global)
    scaled_H = np.vdot(receiver, np.sqrt(1000.)*delta_global)
    P_bg, P_total, P_delta = abs(H_bg)**2, abs(H_total)**2, abs(H_delta)**2
    P_cross = 2*np.real(np.conj(H_bg)*H_delta)
    controls = {
        "zero_perturbation_H_delta_abs": float(abs(zero["H_delta"])),
        "zero_perturbation_operator_delta": zero["cross_harmonic_operator_norm"],
        "bg_vs_s4p_relative": _relative(H_bg, s4p_bg),
        "delta_source_phase_relative": _relative(phase_H, phase*H_delta),
        "delta_source_power_1000_relative": float(abs(abs(scaled_H)**2-1000.*P_delta)
                                                   / max(1000.*P_delta, 1.e-30)),
        "field_H_bg_relative": _relative(H_field_bg, H_bg),
        "field_H_total_relative": _relative(H_field_total, H_total),
        "field_H_delta_relative": _relative(H_field_delta, H_delta),
        "coherent_power_identity_W": float(abs(P_total-P_bg-P_delta-P_cross)),
        "window_delta_identity_abs": selected["delta_identity"],
        "feedback_residual": selected["feedback_residual"],
        "energy_residual_bg_W": selected["energy_residual_bg_W"],
        "energy_residual_total_W": selected["energy_residual_total_W"],
        "cross_harmonic_operator_norm": selected["cross_harmonic_operator_norm"],
        "source_power_tail_W": selected["source_power_tail_W"],
    }
    tx_origin, rx_origin = spatial_origins(case, rx)
    window_origin = (tx_origin + REFERENCE_BASIS_SUV_ECEF[:, 0]
                     *(case.vacuum_height_km + case.uniform_plasma_km)
                     + REFERENCE_BASIS_SUV_ECEF[:, 1:] @ selected["origin_uv_m"]/1000.)
    np.savez_compressed(
        OUT/"localized_fields.npz", u_m=u, v_m=v, basis_suv_ecef=REFERENCE_BASIS_SUV_ECEF,
        tx_origin_ecef_km=tx_origin, rx_origin_ecef_km=rx_origin,
        window_origin_ecef_km=window_origin, body_center_uv_m=np.asarray(config.body_center_uv_m),
        receiver_offset_uv_m=rx, area_m2=area, indices=selected["indices"], tangent_k_rad_m=kt,
        source_coefficients=source, receiver_coefficients=receiver,
        background_coefficients=bg_global, total_coefficients=total_global,
        delta_coefficients=delta_global, direct_coefficients=direct_global,
        H_bg=H_bg, H_total=H_total, H_delta=H_delta, H_direct_nonperiodic=direct_h,
        source_electric_V_m=tx_e, source_magnetic_A_m=tx_h,
        receiver_electric_V_m=rx_e, receiver_magnetic_A_m=rx_h,
        background_reflected_layer_electric_V_m=bg_e, background_reflected_layer_magnetic_A_m=bg_h,
        total_reflected_layer_electric_V_m=total_e, total_reflected_layer_magnetic_A_m=total_h,
        delta_electric_V_m=delta_e, delta_magnetic_A_m=delta_h,
        feedback_u_m=feedback_u, feedback_v_m=feedback_v,
        window_delta_backward_electric_V_m=feedback_e,
        window_delta_backward_magnetic_A_m=feedback_h,
        background_window_forward_in=selected["background"]["window_forward_in"],
        background_window_backward_out=selected["background"]["window_backward_out"],
        background_window_forward_out=selected["background"]["window_forward_out"],
        background_window_backward_in=selected["background"]["window_backward_in"],
        total_window_forward_in=selected["total"]["window_forward_in"],
        total_window_backward_out=selected["total"]["window_backward_out"],
        total_window_forward_out=selected["total"]["window_forward_out"],
        total_window_backward_in=selected["total"]["window_backward_in"],
        window_operator_background=selected["S_bg"],
        window_operator_delta=selected["S_total"]-selected["S_bg"],
        density_ne_m3=selected["density_ne_m3"],
        turn_heights_km=selected["blocks"]["turn_heights_km"])
    summary = {"scope": "controlled planar full-B localized irregularity; same 8 km Gaussian source/RX as S4p",
               "input_contract": _reference_inputs(case, config, rx, direct_h),
               "case": asdict(case), "localized_case": asdict(config),
               "receiver_offset_uv_m": rx.tolist(), "window_origin_ecef_km": window_origin.tolist(),
               "field_origins": "source fields at TX; RX and output fields at RX; window ports at window_origin",
               "direct_branch": "common periodic interface return replaced by the same nonperiodic S4p GH projection",
               "H_bg": _complex(H_bg), "H_total": _complex(H_total), "H_delta": _complex(H_delta),
               "P_bg_W": float(P_bg), "P_total_W": float(P_total), "P_delta_W": float(P_delta),
               "P_cross_W": float(P_cross),
               "levels": [*reference_levels, _summary_level(selected), wide["level"]],
               "reference_provenance": reference_provenance,
               "reference_dependencies": ["s4q_domain_probe_180km_n33_m67",
                                          "s4q_resolution_probe_150km"],
               "window_feedback": {"selected_150km_periodic": feedback,
                                   "wide_180km_reference": {
                                       "edge": wide["window_delta_backward_edge"],
                                       "peak_uv_km": wide["window_delta_backward_peak_uv_km"]}},
               "refinement": refinement, "controls": controls, "runtime_s": time.perf_counter()-started}
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    run_ground_localized()
