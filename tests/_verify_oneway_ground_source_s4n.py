"""Replay S4n physical fields, local ports, and sampled convergence controls."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
from scipy.constants import c, epsilon_0, mu_0

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.vector_pe_3d import ETA0_OHM
from ray_wave_oneway.ground_source import OUT, VectorVacuumSource
from ray_wave_oneway.ground_source_config import GroundSourceCase
from ray_wave_oneway.local_wave import MediumSnapshot, modal_ports
from ray_wave_oneway.parameterized_incident import _model, _providers
from ray_wave_oneway.ray_bundle_transport import state_matrix


def relative(actual, expected):
    return float(np.linalg.norm(actual-expected) / max(np.linalg.norm(expected), 1e-30))


def normal_flux(e, h):
    return .5*np.real(e[..., 1]*np.conj(h[..., 2])-e[..., 2]*np.conj(h[..., 1]))


def integrate2(a, x):
    return float(np.trapezoid(np.trapezoid(a, x, axis=0), x, axis=0))


def max_matrix_residual(field, modes_e, modes_h, coefficients):
    e = np.einsum("...m,...mj->...j", coefficients, modes_e)
    h = np.einsum("...m,...mj->...j", coefficients, modes_h)
    residual = np.concatenate((e[..., 1:]-field[0][..., 1:],
                               ETA0_OHM*(h[..., 1:]-field[1][..., 1:])), axis=-1)
    actual = np.concatenate((field[0][..., 1:], ETA0_OHM*field[1][..., 1:]), axis=-1)
    return float(np.max(np.linalg.norm(residual, axis=-1) /
                        np.maximum(np.linalg.norm(actual, axis=-1), 1e-30)))


def record(results, name, value, limit):
    value = float(value)
    results[name] = {"value": value, "limit": limit,
                     "pass": bool(np.isfinite(value) and value <= limit)}


def main():
    case = GroundSourceCase()
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    if summary["format"] != "s4n_ground_source_v1":
        raise ValueError("unexpected S4n result format")
    source = VectorVacuumSource(case)
    coarse = VectorVacuumSource(replace(case, grid_size=128))
    wide = VectorVacuumSource(replace(case, grid_size=256, grid_width_m=80000.))
    boosted = VectorVacuumSource(replace(case, source_power_W=1000.))
    background, *_ = _providers(case.incident)
    model = _model(case.incident, background, "O")
    tests = {}
    observations = {}
    planes = {}
    basis = source.basis_ecef
    for height in (0.,) + case.matching_planes_km:
        key = f"{int(height):03d}km"
        with np.load(OUT / f"plane_{key}.npz", allow_pickle=False) as data:
            planes[key] = {k: data[k] for k in data.files}
        p = planes[key]
        electric = p["electric_ecef_V_m"] @ basis
        magnetic = p["magnetic_ecef_A_m"] @ basis
        flux = normal_flux(electric, magnetic)
        power = float(flux.sum() * source.spacing_m**2)
        record(tests, f"{key}_poynting_power_error_W", abs(power-1.), 1e-10)
        record(tests, f"{key}_saved_flux_relative", relative(flux, p["flux_W_m2"]), 1e-12)

        # Reconstruct the envelope spectrum independently from the saved E/H.
        phase = p["reference_phase_rad"] + p["carrier_ku_rad_m"]*p["offset_m"][:, None]
        demod = np.exp(-1j*phase)[..., None]
        ek = np.fft.fft2(np.fft.ifftshift(electric*demod, axes=(0, 1)), axes=(0, 1))
        hk = np.fft.fft2(np.fft.ifftshift(magnetic*demod, axes=(0, 1)), axes=(0, 1))
        q = 2*np.pi*np.fft.fftfreq(case.grid_size, d=source.spacing_m)
        qu, qv = np.meshgrid(q, q, indexing="ij")
        ku, kv = source.carrier_ku+qu, qv
        ks = np.sqrt(source.k0**2-ku**2-kv**2)
        khat = np.stack((ks, ku, kv), axis=-1)/source.k0
        record(tests, f"{key}_spectral_transverse_relative",
               np.linalg.norm(np.sum(khat*ek, axis=-1))/np.linalg.norm(ek), 1e-10)
        record(tests, f"{key}_spectral_maxwell_relative",
               relative(ETA0_OHM*hk, np.cross(khat, ek)), 1e-10)
        record(tests, f"{key}_dispersion_relative",
               np.max(np.abs(np.sum(khat*khat, axis=-1)-1.)), 1e-12)

        # Carrier + common reference + stored envelope phase reproduce Ev.
        expected_phase = np.exp(1j*(phase+p["envelope_phase_rad"]))
        ev = electric[..., 2]
        valid = p["phase_valid"].astype(bool)
        record(tests, f"{key}_phase_reference_relative",
               relative(ev[valid], (np.abs(ev)*expected_phase)[valid]), 1e-10)

        # Independent finite differences of the demodulated Ev phase, in the
        # high-signal central 10 km square, check the saved spectral derivatives.
        phi = np.unwrap(np.unwrap(p["envelope_phase_rad"], axis=0), axis=1)
        gu = np.gradient(phi, source.spacing_m, axis=0, edge_order=2)
        gv = np.gradient(phi, source.spacing_m, axis=1, edge_order=2)
        hu = np.gradient(gu, source.spacing_m, axis=0, edge_order=2)
        hv = np.gradient(gv, source.spacing_m, axis=1, edge_order=2)
        huv = np.gradient(gu, source.spacing_m, axis=1, edge_order=2)
        region = ((np.abs(p["offset_m"][:, None]) <= 5000.) &
                  (np.abs(p["offset_m"][None, :]) <= 5000.) & valid)
        gradient_fd = np.stack((gu+source.carrier_ku, gv), axis=-1)
        hessian_fd = np.stack((hu, huv, huv, hv), axis=-1).reshape(hu.shape+(2, 2))
        record(tests, f"{key}_phase_gradient_fd_max_rad_m",
               np.max(np.abs(gradient_fd[region]-p["kt_rad_m"][region])), 1e-7)
        record(tests, f"{key}_phase_hessian_fd_max_rad_m2",
               np.max(np.abs(hessian_fd[region]-p["phase_hessian_rad_m2"][region])), 1e-9)

        # 128/256 comparison addresses complex fields and phase curvature.
        low = coarse.propagate(height)
        record(tests, f"{key}_grid_electric_relative",
               relative(low["electric"], electric[::2, ::2]), 2e-8)
        record(tests, f"{key}_grid_magnetic_relative",
               relative(low["magnetic"], magnetic[::2, ::2]), 2e-8)
        low_region = region[::2, ::2]
        record(tests, f"{key}_grid_hessian_max_rad_m2",
               np.max(np.abs(low["phase_hessian_rad_m2"][low_region] -
                             p["phase_hessian_rad_m2"][::2, ::2][low_region])), 1e-10)
        # Same 312.5 m spatial step on 40 km/128 and 80 km/256 grids:
        # this doubles the computational cell and halves spectral spacing.
        large = wide.propagate(height)
        crop = np.s_[64:192, 64:192]
        record(tests, f"{key}_period_cell_electric_relative",
               relative(large["electric"][crop], low["electric"]), 1e-7)
        record(tests, f"{key}_period_cell_magnetic_relative",
               relative(large["magnetic"][crop], low["magnetic"]), 1e-7)
        record(tests, f"{key}_period_cell_hessian_max_rad_m2",
               np.max(np.abs(large["phase_hessian_rad_m2"][crop][low_region] -
                             low["phase_hessian_rad_m2"][low_region])), 1e-10)
        edge = ((np.abs(p["offset_m"][:, None]) >= 15000.) |
                (np.abs(p["offset_m"][None, :]) >= 15000.))
        record(tests, f"{key}_outer_cell_flux_fraction",
               np.sum(np.abs(flux[edge]))/np.sum(flux), 1e-7)
        if height == 0.:
            x = p["offset_m"]/1000.
            radial = np.sqrt(case.incident.earth_radius_km**2 + x[:, None]**2 + x[None, :]**2)
            record(tests, "ground_below_sphere_km",
                   max(case.incident.earth_radius_km-float(np.min(radial)), 0.), 1e-10)
        if height == 200.:
            high = boosted.propagate(height)
            record(tests, "pt_1000_electric_scaling_relative",
                   relative(high["electric"], electric*np.sqrt(1000.)), 1e-11)
            record(tests, "pt_1000_magnetic_scaling_relative",
                   relative(high["magnetic"], magnetic*np.sqrt(1000.)), 1e-11)
            record(tests, "pt_1000_power_error_W", abs(high["power_W"]-1000.), 1e-7)

        if height == 0.:
            continue
        with np.load(OUT / f"matching_{key}.npz", allow_pickle=False) as data:
            m = {k: data[k] for k in data.files}
        e, h = m["physical_electric_suv_V_m"], m["physical_magnetic_suv_A_m"]
        axis = m["axis_m"]
        indices = np.rint(axis/source.spacing_m).astype(int)+case.grid_size//2
        sampled_e = electric[np.ix_(indices, indices)]
        sampled_h = magnetic[np.ix_(indices, indices)]
        record(tests, f"{key}_saved_modal_e_relative", relative(e, sampled_e), 1e-12)
        record(tests, f"{key}_saved_modal_h_relative", relative(h, sampled_h), 1e-12)
        record(tests, f"{key}_ah_four_state_reconstruction",
               max_matrix_residual((e, h), m["port_electric_suv"], m["port_magnetic_suv"],
                                   m["ah_coefficients"]), 1e-11)
        record(tests, f"{key}_vacuum_four_state_reconstruction",
               max_matrix_residual((e, h), m["vacuum_port_electric_suv"],
                                   m["vacuum_port_magnetic_suv"], m["vacuum_coefficients"]), 1e-11)
        # 17 and nested 9 point quadrature compared to a 129-point integral
        # over the same finite +/-10 km physical rectangle.
        fine_indices = np.arange(indices[0], indices[-1]+1)
        fine_axis = p["offset_m"][fine_indices]
        reference = integrate2(flux[np.ix_(fine_indices, fine_indices)], fine_axis)
        dense = integrate2(m["physical_flux_W_m2"], axis)
        sparse = integrate2(m["physical_flux_W_m2"][::2, ::2], axis[::2])
        record(tests, f"{key}_17point_capture_error_W", abs(dense-reference), 2e-4)
        record(tests, f"{key}_9point_capture_error_W", abs(sparse-reference), 2e-3)
        observations[f"{key}_capture_reference_W"] = reference

        max_mode_residual = 0.
        max_zero_reflected = 0.
        max_ne_difference = 0.
        for i, j in ((0, 0), (0, 16), (8, 8), (16, 0), (16, 16)):
            snap = MediumSnapshot.from_ah_model(model, m["position_ecef_km"][i, j],
                                                case.incident.medium_time_s)
            max_ne_difference = max(max_ne_difference, abs(snap.Ne_m3-m["Ne_m3"][i, j]))
            eps = basis.T @ snap.epsilon() @ basis
            omega = snap.omega
            for k in range(4):
                ke = m["port_k_suv_rad_m"][i, j, k]
                ee = m["port_electric_suv"][i, j, k]
                hh = m["port_magnetic_suv"][i, j, k]
                r1 = relative(np.cross(ke, ee), omega*mu_0*hh)
                r2 = relative(np.cross(ke, hh), -omega*epsilon_0*(eps @ ee))
                max_mode_residual = max(max_mode_residual, r1, r2)
            # Zero Ne: four vacuum states reconstruct the physical field; a
            # forward vacuum interface to itself has no reflected solution.
            ku, kv = m["kt_rad_m"][i, j]
            vac = modal_ports(replace(snap, Ne_m3=0.), basis, ku, kv)
            vf, vb = state_matrix(vac, "forward"), state_matrix(vac, "backward")
            a = m["vacuum_coefficients"][i, j, :2]
            sol = np.linalg.solve(np.column_stack((vf, -vb)), vf @ a)
            max_zero_reflected = max(max_zero_reflected,
                                     np.linalg.norm(sol[2:])/max(np.linalg.norm(a), 1e-30))
        record(tests, f"{key}_AH_port_maxwell_relative", max_mode_residual, 1e-8)
        record(tests, f"{key}_zero_Ne_boundary_reflection_relative", max_zero_reflected, 1e-10)
        record(tests, f"{key}_Ne_replay_absolute_m3", max_ne_difference, 1e-4)
        record(tests, f"{key}_interface_balance_relative",
               np.max(m["interface_balance_relative"]), 1e-10)
        observations[f"{key}_forward_projection_max"] = float(np.max(m["forward_projection_relative"]))
        observations[f"{key}_minimum_ox_ks_gap_rad_m"] = float(np.min(np.abs(
            m["port_k_suv_rad_m"][..., 0, 0]-m["port_k_suv_rad_m"][..., 1, 0])))

    with np.load(OUT / "phase_samples.npz", allow_pickle=False) as data:
        phase = {k: data[k] for k in data.files}
    for i, height in enumerate(case.matching_planes_km):
        fine, medium, coarse_phase = (phase[name][:, :, i, :] for name in
                                      ("phase_fine_rad", "phase_medium_rad", "phase_coarse_rad"))
        norm = np.max(np.abs(fine))
        record(tests, f"{int(height)}km_phase_step_025_05_relative",
               np.max(np.abs(fine-medium))/norm, .01)
        observations[f"{int(height)}km_phase_step_05_1_relative"] = float(
            np.max(np.abs(medium-coarse_phase))/norm)
        observations[f"{int(height)}km_sampled_max_phase_rad"] = float(norm)
        observations[f"{int(height)}km_ox_phase_difference_rad"] = float(
            np.max(np.abs(fine[..., 0]-fine[..., 1])))
    failed = [name for name, entry in tests.items() if not entry["pass"]]
    result = {"format": "s4n_ground_source_verification_v1", "tests": tests,
              "observations": observations, "failed": failed,
              "passed_count": len(tests)-len(failed), "test_count": len(tests),
              "status": "PASS" if not failed else "FAIL",
              "scope": "Worker replay of controlled vacuum-to-local-AH stage; independent scientific review pending."}
    (OUT / "validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("S4n verification:", result["status"], result["passed_count"], "/", result["test_count"])
    for name in failed:
        print("FAIL", name, tests[name])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
