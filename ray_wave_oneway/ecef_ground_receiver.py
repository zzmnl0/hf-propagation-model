"""Controlled ground-to-ground background through an ECEF AH O-branch.

The low-altitude Chapman segments are vacuum continuations with recorded
finite-aperture phase diagnostics. The receiver is a specified unit-power
Gaussian aperture on the local ground tangent plane. A scattering window is
not included by this background-only module.
"""
from __future__ import annotations

import json

import numpy as np
from scipy.constants import c

from .ecef_ground_source_link import (OUT, SOURCE_RADIUS_M, _basis, _low_layer_bound,
                                      controlled_model, load_ground_rays)
from .ecef_natural_gaussian import sample_natural_gaussian
from .ray_bundle_transport import normal_poynting


def _ground_intersection(position, direction, radius_km):
    """First forward intersection of a vacuum ray with the spherical Earth."""
    p, d = np.asarray(position, float), np.asarray(direction, float)
    d = d/np.linalg.norm(d)
    b = np.dot(p, d)
    discriminant = b*b-(np.dot(p, p)-radius_km**2)
    if discriminant <= 0.:
        raise ValueError("downward ray misses the spherical ground")
    distance = -b-np.sqrt(discriminant)
    if distance <= 0.:
        raise ValueError("ground intersection is not forward")
    return p+distance*d, float(distance*1000.)


def _continued_gaussian(z, distance_m, k0):
    """Propagate a Gaussian in a parallel vacuum section, retaining Gouy phase."""
    distances = np.linspace(0., distance_m, 401)
    maps = np.eye(2)[None, :, :]+distances[:, None, None]*z[None, :, :]/k0
    det = np.linalg.det(maps)
    if np.min(abs(det)) < 1.e-14:
        raise ValueError("vacuum Gaussian map is singular")
    logdet = np.log(abs(det))+1j*np.unwrap(np.angle(det))
    result = z@np.linalg.inv(maps[-1])
    return result, np.exp(-.5*logdet[-1]), float(np.max(abs(np.diff(logdet.imag))))


def _sqrt_determinant_positive_real(matrix):
    # The real part is positive definite, so the two eigenvalues stay in the
    # right half-plane and their principal logarithms define the integral.
    eigenvalues = np.linalg.eigvals(matrix)
    if np.min(eigenvalues.real) <= 0.:
        raise ValueError("receiver Gaussian integral is not convergent")
    return np.exp(.5*np.sum(np.log(eigenvalues)))


def ground_response(beam, arrays, *, receiver_radius_m=5000., receiver_template_ecef=None):
    """Project the physical O-branch field onto a fixed finite ground RX."""
    if receiver_radius_m <= 0.:
        raise ValueError("receiver radius must be positive")
    case, model = controlled_model()
    k0 = 2.*np.pi*case.frequency_mhz*1.e6/c
    start = arrays["start_ecef_km"]
    end = start+beam["samples_relative_m"][0, -1, :3]/1000.
    k = beam["samples_relative_m"][0, -1, 3:6]
    direction = k/np.linalg.norm(k)
    ground, distance = _ground_intersection(end, direction, case.earth_radius_km)
    rx_normal = -ground/np.linalg.norm(ground)  # the incoming Poynting direction
    ground_basis = _basis(rx_normal)
    natural_basis = beam["basis_suv_ecef"][-1]
    z, vacuum_factor, max_step = _continued_gaussian(beam["Z_rad_m2"][-1], distance, k0)
    source_phase = arrays["source_coefficient_O"]/abs(arrays["source_coefficient_O"])
    center_amplitude = (beam["amplitude_sqrtW_m"][-1]*source_phase
                        *np.exp(1j*beam["samples_relative_m"][0, -1, 7])
                        *vacuum_factor*np.exp(1j*k0*distance))
    field = beam["fields_ecef"][0, -1]
    ground_flux = float(normal_poynting(field, rx_normal))
    exit_flux = float(normal_poynting(field, natural_basis[:, 0]))
    if ground_flux <= 0. or exit_flux <= 0.:
        raise ValueError("ground receiver must face the incident physical energy flux")
    template = (field/np.sqrt(ground_flux) if receiver_template_ecef is None
                else np.asarray(receiver_template_ecef, complex))
    if (template.shape != (6,) or not np.all(np.isfinite(template))
            or abs(normal_poynting(template, rx_normal)-1.) > 1.e-6):
        raise ValueError("fixed receiver E/H template must have unit ground-normal power")
    modal_overlap = .25*np.dot(rx_normal,
        np.cross(template[:3].conj(), field[3:])
        +np.cross(field[:3], template[3:].conj()))
    mapping = natural_basis[:, 1:].T@ground_basis[:, 1:]
    z_ground = mapping.T@z@mapping
    receiver_matrix = 2.*np.eye(2)/receiver_radius_m**2-1j*z_ground
    receiver_norm = np.sqrt(2./(np.pi*receiver_radius_m**2))
    coefficient = (center_amplitude*modal_overlap*receiver_norm*2.*np.pi
                   /_sqrt_determinant_positive_real(receiver_matrix))
    # O branch power is the modelled coherent RX power for 1 W transmitted.
    h = coefficient/np.sqrt(1.)
    imaginary = .5*(z.imag+z.imag.T)
    vacuum_power = float(abs(center_amplitude)**2*np.pi/np.sqrt(np.linalg.det(imaginary)))
    equivalent_exit_radius = float(np.sqrt(2./np.min(np.linalg.eigvalsh(
        .5*(beam["Z_rad_m2"][-1].imag+beam["Z_rad_m2"][-1].imag.T)))))
    # Trace the reverse low-layer physical ray only to bound the approximation;
    # this is not a reverse-propagation model for the ionospheric segment.
    bound = _low_layer_bound(model, end, -direction, ground, -rx_normal,
                             natural_basis[:, 1:], equivalent_exit_radius,
                             case.medium_time_s)
    if np.max(bound) > .01:
        raise ValueError("ground-receiver low-layer phase approximation exceeds 0.01 rad")
    return {"H_bg": h, "center_amplitude": center_amplitude,
            "ground_ecef_km": ground, "ground_basis": ground_basis,
            "output_ecef_km": end, "direction_ecef": direction,
            "vacuum_distance_m": distance, "receiver_radius_m": receiver_radius_m,
            "receiver_Z_rad_m2": z_ground, "ground_flux": ground_flux,
            "modal_overlap": modal_overlap, "receiver_template_ecef": template,
            "exit_flux": exit_flux, "vacuum_power_W": vacuum_power,
            "max_vacuum_gouy_phase_step_rad": max_step,
            "low_layer_phase_bound_O_X_rad": bound,
            "field_mode_ecef": field, "natural_to_ground": mapping}


def _complex(value):
    return [float(value.real), float(value.imag)]


def run_ground_background():
    """Use already-saved nine rays and produce two resolution levels."""
    case, model = controlled_model()
    arrays, rays = load_ground_rays()
    z0 = arrays["source_Z"]
    kwargs = dict(waist_m=SOURCE_RADIUS_M, power_W=float(arrays["source_O_power_W"]),
                  neighbor_m=30., momentum_step_rad_m=2.e-5,
                  initial_hessian_rad_m2=z0.real,
                  initial_imaginary_hessian_rad_m2=z0.imag,
                  medium_time_s=case.medium_time_s)
    results = []
    for name, spacing, phase_step in (("coarse", 300., .06), ("fine", 150., .03)):
        print(f"S4r-b {name} physical-source AH Gaussian", flush=True)
        beam = sample_natural_gaussian(model, rays, arrays["start_ecef_km"],
                    arrays["input_basis"], arrays["output_normal"], "O",
                    max_spacing_m=spacing, max_phase_step=phase_step, **kwargs)
        result = ground_response(beam, arrays)
        results.append((beam, result))
    coarse, fine = results
    # Freeze one physical RX E/H template from the fine background, then use
    # that same template when comparing the coarse propagation.
    coarse = (coarse[0], ground_response(coarse[0], arrays,
                        receiver_template_ecef=fine[1]["receiver_template_ecef"]))
    for name, (this_beam, this_rx) in (("coarse", coarse), ("fine", fine)):
        np.savez_compressed(OUT/f"background_{name}.npz", **this_beam,
                            receiver_ecef_km=this_rx["ground_ecef_km"],
                            receiver_basis=this_rx["ground_basis"], H_bg=this_rx["H_bg"],
                            receiver_template_ecef=fine[1]["receiver_template_ecef"],
                            source_start_ecef_km=arrays["start_ecef_km"])
    h0, h1 = coarse[1]["H_bg"], fine[1]["H_bg"]
    beam, rx = fine
    radius = np.sqrt(2./np.max(np.linalg.eigvalsh(
        .5*(beam["Z_rad_m2"].imag+beam["Z_rad_m2"].imag.transpose(0, 2, 1))), axis=1))
    kabs = np.linalg.norm(beam["samples_relative_m"][0, :, 3:6], axis=1)
    summary = {"scope": "controlled ground TX to fixed ground RX, O-branch background only",
        "source_power_W": 1., "source_O_power_W": float(arrays["source_O_power_W"]),
        "receiver_ecef_km": rx["ground_ecef_km"].tolist(),
        "receiver_normal_ecef": rx["ground_basis"][:, 0].tolist(),
        "receiver_radius_m": rx["receiver_radius_m"],
        "H_bg_coarse": _complex(h0), "H_bg": _complex(h1),
        "received_port_power_W": float(abs(h1)**2),
        "complex_rx_refinement_relative": float(abs(h1-h0)/max(abs(h1), 1.e-30)),
        "phase_rx_refinement_rad": float(np.angle(h1/h0)),
        "coarse_planes": len(coarse[0]["planes_m"]), "fine_planes": len(beam["planes_m"]),
        "min_beam_radius_m": float(radius.min()), "min_k_times_radius": float(np.min(kabs*radius)),
        "beam_power_min_W": float(beam["beam_power_W"].min()),
        "beam_power_max_W": float(beam["beam_power_W"].max()),
        "vacuum_power_W": rx["vacuum_power_W"],
        "max_symplectic_residual": float(beam["symplectic_residual"].max()),
        "max_mode_wave_error_rad_m": float(beam["max_mode_wave_error_rad_m"]),
        "max_ray_shell_residual": float(beam["max_ray_shell_residual"]),
        "min_mode_gap_rad_m": float(beam["mode_gap_rad_m"].min()),
        "low_layer_rx_phase_bounds_O_X_rad": rx["low_layer_phase_bound_O_X_rad"].tolist(),
        "group_time_ms": float(1000.*(rays[0]["group_time_s"][-1]
                            +(np.linalg.norm(arrays["start_ecef_km"]-
                               np.array([case.earth_radius_km, 0., 0.]))*1000.
                              +rx["vacuum_distance_m"])/c)),
        "vacuum_approximation": "Chapman low layers only; finite-aperture phase diagnostics",
        "source_and_receiver_polarization": "fixed TX vector; RX matches incoming O polarization",
        "scatter_status": "not included"}
    (OUT/"background_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"S4r-b H_bg={h1}, power={abs(h1)**2:.6g} W, refinement={summary['complex_rx_refinement_relative']:.3g}", flush=True)
    return summary
