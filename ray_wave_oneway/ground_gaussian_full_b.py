"""Finite-Gaussian full-source background in the S4p planar reference."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from scipy.constants import c

from models.ray_tracer_ah_3d_ecef import COORDINATE_MODEL
from .ground_periodic_full_b import (GroundPeriodicCase, REFERENCE_BASIS_SUV_ECEF,
                                     _close, _field, _interface,
                                     _reflection_in_window_gauge, _transmission)
from .layered_reflection import layered_reflection_operator
from .local_wave import MediumSnapshot, modal_ports
from .nonlinear_background import _redheffer


OUT = Path(__file__).resolve().parents[1] / "output2/ray_wave_oneway/s4/s4p_ground_gaussian_bg"


def spatial_origins(case, receiver_offset_uv_m):
    """ECEF origins for the TX and RX local arrays in the tangent-plane case."""
    source = case.earth_radius_km * REFERENCE_BASIS_SUV_ECEF[:, 0]
    receiver = (source + REFERENCE_BASIS_SUV_ECEF[:, 1:] @
                np.asarray(receiver_offset_uv_m, dtype=float) / 1000.)
    return source, receiver


def _mode_response(case, tangent_k):
    """Exact two-polarization reflection of the background for one k_t."""
    f, coefficient = case.frequency_hz, case.plasma_coefficient
    b = np.asarray(case.field_suv_T)
    ne0 = case.x_at_window*f*f/coefficient
    gradient = case.x_slope_per_km*f*f/coefficient
    position = np.array([case.earth_radius_km, 0., 0.])
    vacuum = MediumSnapshot(f, 0., position, 0., b, 0., coefficient,
                            case.earth_radius_km, COORDINATE_MODEL, .02)
    plasma = MediumSnapshot(f, 0., position, ne0, b, 0., coefficient,
                            case.earth_radius_km, COORDINATE_MODEL, .02)
    vp = modal_ports(vacuum, np.eye(3), *tangent_k)
    pp = modal_ports(plasma, np.eye(3), *tangent_k)
    args = (f, *tangent_k, ne0, gradient, b[2], coefficient)
    reflector = layered_reflection_operator(
        *args, B_suv_T=b, start_height_km=0.,
        evanescent_buffer_km=case.reflector_buffer_km, step_m=case.reflector_step_m)
    reflection = _reflection_in_window_gauge(reflector, pp)
    slab = _transmission(pp, case.uniform_plasma_km*1000. + case.irregularity_thickness_m)
    interface = _interface(vp, pp)
    network = _redheffer(interface, slab)
    phase_up = np.exp(1j*np.array([p.k_suv_rad_m[0] for p in vp.forward])
                      * case.vacuum_height_km*1000.)
    phase_down = np.exp(-1j*np.array([p.k_suv_rad_m[0] for p in vp.backward])
                        * case.vacuum_height_km*1000.)
    response = np.empty((2, 2), complex)
    for j in range(2):
        incoming = np.zeros(2, complex)
        incoming[j] = phase_up[j]
        output, _ = _close(network, reflection, incoming)
        response[:, j] = phase_down*output
    direct = phase_down[:, None] * interface[:2, :2] * phase_up[None, :]
    return response, vp, direct


def _receiver_position(case, carrier):
    """Centre the receiver near the stationary phase of the TE background."""
    delta = 1.e-7
    position = np.zeros(2)
    for direction in range(2):
        displacement = np.zeros(2)
        displacement[direction] = delta
        plus, _, _ = _mode_response(case, carrier + displacement)
        minus, _, _ = _mode_response(case, carrier - displacement)
        position[direction] = -np.angle(plus[0, 0]/minus[0, 0])/(2*delta)
    return position


def _spectrum(case, width_m, size, radius_m, rx_uv_m, cache):
    k0 = 2*np.pi*case.frequency_hz/c
    carrier = k0*np.array([case.carrier_u_over_k0, case.carrier_v_over_k0])
    q = 2*np.pi*np.fft.fftfreq(size, d=width_m/size)
    qu, qv = np.meshgrid(q, q, indexing="ij")
    ku, kv = carrier[0] + qu, carrier[1] + qv
    ks2 = k0*k0-ku*ku-kv*kv
    allowed = ks2 > 0
    weight = np.exp(-radius_m**2*(qu*qu+qv*qv)/4.)
    # A prescribed Gaussian electric envelope has normal-power weights
    # proportional to ks/k0; each vacuum modal state is unit normal flux.
    power_weight = np.sqrt(np.maximum(ks2, 0.)**.5/k0) * weight
    power_weight[~allowed] = 0.
    normalization = np.sqrt(np.sum(power_weight**2))
    if normalization == 0:
        raise ValueError("Gaussian spectrum has no upward propagating power")
    amplitudes = power_weight/normalization
    selected = weight > 1.e-4
    indices = np.argwhere(selected & allowed)
    omitted = float(np.sum(amplitudes[~(selected & allowed)]**2))
    response_coeff = np.zeros((len(indices), 2), complex)
    direct_coeff = np.zeros_like(response_coeff)
    source_coeff = np.zeros_like(response_coeff)
    receiver_coeff = np.zeros_like(response_coeff)
    tangent = np.empty((len(indices), 2))
    ports = []
    errors = []
    for count, (i, j) in enumerate(indices):
        kt = np.array([ku[i, j], kv[i, j]])
        key = tuple(np.round(kt, 13))
        if key not in cache:
            cache[key] = _mode_response(case, kt)
        matrix, port, direct = cache[key]
        if (count+1) % 40 == 0:
            print(f"Gaussian {width_m/1000:.0f}km spectrum {count+1}/{len(indices)}", flush=True)
        amp = amplitudes[i, j]
        source_coeff[count, 0] = amp
        receiver_coeff[count, 0] = amp*np.exp(-1j*np.dot(kt, rx_uv_m))
        response_coeff[count] = matrix[:, 0]*amp
        direct_coeff[count] = direct[:, 0]*amp
        tangent[count] = kt
        ports.append(port)
        errors.append(np.linalg.norm(matrix.conj().T @ matrix - np.eye(2)))
    source_flat, receiver_flat, output_flat = (a.ravel() for a in
                                               (source_coeff, receiver_coeff, response_coeff))
    H = np.vdot(receiver_flat, output_flat)
    H_direct = np.vdot(receiver_flat, direct_coeff.ravel())
    return {"H_bg": H, "source": source_flat, "receiver": receiver_flat,
            "H_direct_periodic": H_direct, "direct": direct_coeff.ravel(),
            "output": output_flat, "tangent": tangent, "ports": ports,
            "omitted_power_fraction": omitted,
            "max_spectral_unitarity_residual": max(errors),
            "selected_count": len(indices), "grid_size": size, "width_m": width_m}


def _direct_interface_hermite(case, carrier, rx, radius_m, order):
    """Nonperiodic Gaussian overlap of the direct lower-interface branch."""
    from numpy.polynomial.hermite import hermgauss

    nodes, weights = hermgauss(order)
    f = case.frequency_hz
    k0 = 2*np.pi*f/c
    b = np.asarray(case.field_suv_T)
    pos = np.array([case.earth_radius_km, 0., 0.])
    vacuum = MediumSnapshot(f, 0., pos, 0., b, 0., case.plasma_coefficient,
                            case.earth_radius_km, COORDINATE_MODEL, .02)
    plasma = MediumSnapshot(f, 0., pos, case.x_at_window*f*f/case.plasma_coefficient,
                            b, 0., case.plasma_coefficient, case.earth_radius_km,
                            COORDINATE_MODEL, .02)
    total = 0j
    normalizer = 0.
    for i, u in enumerate(nodes):
        for j, v in enumerate(nodes):
            kt = carrier + np.sqrt(2.)*np.array([u, v])/radius_m
            vacuum_port = modal_ports(vacuum, np.eye(3), *kt)
            plasma_port = modal_ports(plasma, np.eye(3), *kt)
            interface = _interface(vacuum_port, plasma_port)
            ks = vacuum_port.forward[0].k_suv_rad_m[0]
            weight = weights[i]*weights[j]*ks/k0
            phase = 2*ks*case.vacuum_height_km*1000. + np.dot(kt, rx)
            total += weight*interface[0, 0]*np.exp(1j*phase)
            normalizer += weight
    return total/normalizer


def run_gaussian_background(case=None):
    case = GroundPeriodicCase() if case is None else case
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    radius_m = 8000.
    carrier = 2*np.pi*case.frequency_hz/c*np.array([case.carrier_u_over_k0,
                                                    case.carrier_v_over_k0])
    rx = _receiver_position(case, carrier)
    cache = {}
    coarse = _spectrum(case, 60000., 64, radius_m, rx, cache)
    fine = _spectrum(case, 90000., 96, radius_m, rx, cache)
    direct_64 = _direct_interface_hermite(case, carrier, rx, radius_m, 64)
    direct_80 = _direct_interface_hermite(case, carrier, rx, radius_m, 80)
    corrected_coarse = coarse["H_bg"] - coarse["H_direct_periodic"] + direct_80
    corrected_fine = fine["H_bg"] - fine["H_direct_periodic"] + direct_80
    relative = float(abs(corrected_coarse-corrected_fine)/max(abs(corrected_fine), 1.e-30))
    raw_relative = float(abs(coarse["H_bg"]-fine["H_bg"])/max(abs(fine["H_bg"]), 1.e-30))
    # Fields on the output cell use the same discrete physical spectrum and
    # a carrier-centred local coordinate around the chosen ground RX.
    translated_ports = fine["ports"]
    phase = np.repeat(np.exp(1j*(fine["tangent"] @ rx)), 2)
    u, v, e_rx, h_rx = _field(fine["receiver"]*phase, translated_ports, fine["tangent"],
                               [fine["width_m"]]*2, direction="backward", size=96)
    _, _, e_bg, h_bg = _field(fine["output"]*phase, translated_ports, fine["tangent"],
                               [fine["width_m"]]*2, direction="backward", size=96)
    _, _, e_direct, h_direct = _field(fine["direct"]*phase, translated_ports, fine["tangent"],
                                       [fine["width_m"]]*2, direction="backward", size=96)
    e_layer, h_layer = e_bg-e_direct, h_bg-h_direct
    _, _, e_tx, h_tx = _field(fine["source"], translated_ports, fine["tangent"],
                               [fine["width_m"]]*2, direction="forward", size=96)
    area = fine["width_m"]**2
    def overlap(ea, ha, eb, hb):
        return -.25*area*np.mean((np.cross(np.conj(ea), hb)
                                  + np.cross(eb, np.conj(ha)))[..., 0])
    H_field = overlap(e_rx, h_rx, e_layer, h_layer) + direct_80
    source_flux = .5*area*np.mean(np.real(np.cross(e_tx, np.conj(h_tx))[..., 0]))
    output_flux = -.5*area*np.mean(np.real(np.cross(e_bg, np.conj(h_bg))[..., 0]))
    checks = {"domain_refinement_relative": relative,
              "raw_periodic_domain_relative": raw_relative,
              "direct_hermite_64_to_80_absolute": float(abs(direct_64-direct_80)),
              "source_spectrum_omitted_power_fraction": fine["omitted_power_fraction"],
              "source_flux_W": float(source_flux), "reflected_flux_W": float(output_flux),
              "physical_RX_overlap_relative": float(abs(H_field-corrected_fine)
                                                     / max(abs(corrected_fine), 1.e-30)),
              "max_spectral_unitarity_residual": fine["max_spectral_unitarity_residual"]}
    h = corrected_fine
    medium_case = {key: value for key, value in vars(case).items()
                   if key not in ("source_radius_m", "receiver_radius_m", "source_power_per_cell_W",
                                  "irregularity_fraction", "period_u_m", "period_v_m")}
    def complex_value(z):
        return {"real": float(z.real), "imag": float(z.imag), "abs": float(abs(z))}
    tx_origin, rx_origin = spatial_origins(case, rx)
    summary = {"scope": "8 km Gaussian isolated-source background; periodic direct-interface image replaced by nonperiodic Gauss-Hermite overlap",
               "source_power_W": 1., "source_radius_m": radius_m,
               "receiver_radius_m": radius_m, "medium_case": medium_case,
               "receiver_offset_uv_m": rx.tolist(), "H_bg": complex_value(h),
               "tx_origin_ecef_km": tx_origin.tolist(), "rx_origin_ecef_km": rx_origin.tolist(),
               "array_coordinates": "TX E/H use tx_origin; RX and reflected E/H use rx_origin; both use saved local u_m/v_m and basis_suv_ecef",
               "H_bg_raw_periodic_60km": complex_value(coarse["H_bg"]),
               "H_bg_raw_periodic_90km": complex_value(fine["H_bg"]),
               "H_direct_nonperiodic": complex_value(direct_80),
               "H_direct_periodic_60km": complex_value(coarse["H_direct_periodic"]),
               "H_direct_periodic_90km": complex_value(fine["H_direct_periodic"]),
               "P_rx_background_W": float(abs(h)**2), "checks": checks,
               "spectra_count_60km": coarse["selected_count"],
               "spectra_count_90km": fine["selected_count"],
               "runtime_s": time.perf_counter()-started}
    np.savez_compressed(OUT/"gaussian_background_fields.npz", u_m=u, v_m=v,
                        source_electric_V_m=e_tx, source_magnetic_A_m=h_tx,
                        receiver_electric_V_m=e_rx, receiver_magnetic_A_m=h_rx,
                        background_raw_periodic_electric_V_m=e_bg,
                        background_raw_periodic_magnetic_A_m=h_bg,
                        ionospheric_reflection_electric_V_m=e_layer,
                        ionospheric_reflection_magnetic_A_m=h_layer,
                        receiver_offset_uv_m=rx, tangent_k_rad_m=fine["tangent"],
                        source_coefficients=fine["source"], receiver_coefficients=fine["receiver"],
                        output_coefficients=fine["output"], direct_coefficients=fine["direct"],
                        basis_suv_ecef=REFERENCE_BASIS_SUV_ECEF,
                        ground_origin_ecef_km=tx_origin, tx_origin_ecef_km=tx_origin,
                        rx_origin_ecef_km=rx_origin,
                        plane_normal_ecef=REFERENCE_BASIS_SUV_ECEF[:, 0],
                        area_m2=area, H_direct_nonperiodic=direct_80, H_bg=h)
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    run_gaussian_background()
