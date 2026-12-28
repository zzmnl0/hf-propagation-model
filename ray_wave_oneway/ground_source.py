"""S4n: power-normalized vector vacuum source and local AH matching.

Coordinates are a fixed ground tangent frame (s, u, v), with s upward and
u north for the controlled case.  Complex fields use exp(i k.r - i omega t).
The FFT samples a slowly varying envelope; the shortwave carrier is explicit.
Each matching plane is the same ECEF tangent plane translated along s, not a
spherical constant-height surface.  No scatter window is coupled here.
"""

from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
from scipy.constants import c

from models.vector_pe_3d import ETA0_OHM
from .ground_source_config import GroundSourceCase
from .local_wave import MediumSnapshot, modal_ports
from .parameterized_incident import _model, _providers
from .ray_bundle_transport import state_matrix


OUT = (Path(__file__).resolve().parents[1] / "output2" / "ray_wave_oneway"
       / "s4" / "ground_source")
FORMAT = "s4n_ground_source_v1"


def _geometry(case):
    """Return TX ECEF origin and right-handed tangent basis in km."""
    incident = case.incident
    # _model uses a field defined for this controlled equatorial case.
    if (incident.tx_lat_deg, incident.tx_lon_deg, incident.bearing_deg) != (0., 0., 0.):
        raise ValueError("S4n controlled background requires equatorial northward TX")
    return (np.array([incident.earth_radius_km, 0., 0.]),
            np.column_stack(([1., 0., 0.], [0., 0., 1.], [0., -1., 0.])))


def _flux(electric, magnetic):
    """Time-average SI normal Poynting density for (..., s/u/v) fields."""
    return .5 * np.real(electric[..., 1] * np.conj(magnetic[..., 2])
                        - electric[..., 2] * np.conj(magnetic[..., 1]))


def _state_flux(state):
    # State = [Eu, Ev, ETA0*Hu, ETA0*Hv].
    return .5 / ETA0_OHM * np.real(state[0] * np.conj(state[3])
                                  - state[1] * np.conj(state[2]))


def _integrate_grid(values, spacing_m):
    return float(np.sum(values) * spacing_m**2)


def _trapz2(values, axis_m):
    return float(np.trapezoid(np.trapezoid(values, axis_m, axis=0), axis_m, axis=0))


class VectorVacuumSource:
    """Finite Gaussian vector envelope propagated with the exact vacuum spectrum.

    ``polarization`` contains the complex TE/TM amplitudes at each spectral
    component. The default preserves the original TE-only source.
    """

    def __init__(self, case, *, polarization=(1., 0.),
                 initial_complex_hessian_rad_m2=None, initial_linear_rad_m=None,
                 spectral_polarization=None):
        self.case = case
        n = case.grid_size
        if (not isinstance(n, int) or n < 32 or n % 2 or case.grid_width_m <= 0
                or case.gaussian_radius_m <= 0 or case.source_power_W <= 0):
            raise ValueError("invalid Gaussian source or grid")
        inc = case.incident
        if not 0. < inc.elevation_deg <= 90.:
            raise ValueError("source elevation must point upward")
        self.origin_ecef_km, self.basis_ecef = _geometry(case)
        self.k0 = 2 * np.pi * inc.frequency_mhz * 1e6 / c
        self.elevation_rad = np.deg2rad(inc.elevation_deg)
        self.carrier_ku = self.k0 * np.cos(self.elevation_rad)
        self.carrier_ks = self.k0 * np.sin(self.elevation_rad)
        self.spacing_m = case.grid_width_m / n
        self.x_m = (np.arange(n) - n // 2) * self.spacing_m
        u, v = np.meshgrid(self.x_m, self.x_m, indexing="ij")
        if initial_complex_hessian_rad_m2 is None:
            self.initial_complex_hessian_rad_m2 = (2j*np.eye(2)
                                                  /case.gaussian_radius_m**2)
        else:
            z = np.asarray(initial_complex_hessian_rad_m2, dtype=complex)
            if (z.shape != (2, 2) or not np.all(np.isfinite(z))
                    or not np.allclose(z, z.T, rtol=0., atol=1.e-13)
                    or np.min(np.linalg.eigvalsh(z.imag)) <= 0.):
                raise ValueError("source Gaussian curvature must be symmetric with positive imaginary part")
            self.initial_complex_hessian_rad_m2 = .5*(z+z.T)
        z = self.initial_complex_hessian_rad_m2
        linear = (np.zeros(2, complex) if initial_linear_rad_m is None
                  else np.asarray(initial_linear_rad_m, complex))
        if linear.shape != (2,) or not np.all(np.isfinite(linear)):
            raise ValueError("source linear phase must contain two finite values")
        self.initial_linear_rad_m = linear.copy()
        envelope = np.exp(.5j*(z[0, 0]*u*u + 2*z[0, 1]*u*v + z[1, 1]*v*v)
                          + 1j*(linear[0]*u+linear[1]*v))
        a = np.fft.fft2(np.fft.ifftshift(envelope))
        q = 2 * np.pi * np.fft.fftfreq(n, d=self.spacing_m)
        self.qu, self.qv = np.meshgrid(q, q, indexing="ij")
        self.ku = self.carrier_ku + self.qu
        self.kv = self.qv
        ksq = self.k0**2 - self.ku**2 - self.kv**2
        allowed = ksq > 0.
        self.allowed = allowed
        self.ks = np.sqrt(np.maximum(ksq, 0.))
        self.removed_spectral_fraction = float(
            np.sum(np.abs(a[~allowed])**2) / np.sum(np.abs(a)**2))
        a = np.where(allowed, a, 0.)
        kt = np.hypot(self.ku, self.kv)
        # TE = (s cross k) / |s cross k|. The kt=0 fallback is +v.
        te = np.zeros((n, n, 3), dtype=float)
        np.divide(-self.kv, kt, out=te[..., 1], where=kt > 0.)
        np.divide(self.ku, kt, out=te[..., 2], where=kt > 0.)
        te[..., 2] = np.where(kt > 0., te[..., 2], 1.)
        self.k_hat = np.stack((self.ks, self.ku, self.kv), axis=-1) / self.k0
        polarization = np.asarray(polarization, dtype=complex)
        if (polarization.shape != (2,) or not np.all(np.isfinite(polarization))
                or np.linalg.norm(polarization) == 0.):
            raise ValueError("source TE/TM polarization must be finite and nonzero")
        self.polarization = polarization / np.linalg.norm(polarization)
        tm = np.cross(self.k_hat, te)
        if spectral_polarization is None:
            self.spectral_polarization = None
            polar_te, polar_tm = self.polarization
        else:
            spectral = np.asarray(spectral_polarization, dtype=complex)
            if (spectral.shape != (n, n, 2) or not np.all(np.isfinite(spectral))
                    or np.any(np.linalg.norm(spectral, axis=-1) < 1.e-15)):
                raise ValueError("invalid spectral TE/TM polarization")
            self.spectral_polarization = spectral/np.linalg.norm(spectral, axis=-1, keepdims=True)
            polar_te, polar_tm = (self.spectral_polarization[..., 0, None],
                                  self.spectral_polarization[..., 1, None])
        self.e_spectrum = a[..., None] * (polar_te * te + polar_tm * tm)
        self.h_spectrum = np.cross(self.k_hat, self.e_spectrum) / ETA0_OHM
        # At z=0 both E and H have the same explicit carrier, which cancels
        # in E cross H*. Integrate the actual vector fields on the source plane.
        unscaled_e = self._inverse(self.e_spectrum)
        unscaled_h = self._inverse(self.h_spectrum)
        unscaled_power = _integrate_grid(_flux(unscaled_e, unscaled_h), self.spacing_m)
        if not np.isfinite(unscaled_power) or unscaled_power <= 0.:
            raise ValueError("source angular spectrum has no positive flux")
        scale = np.sqrt(case.source_power_W / unscaled_power)
        self.e_spectrum *= scale
        self.h_spectrum *= scale
        self.spectral_power_W = float(self.spacing_m**2 / n**2 *
                                      np.sum(_flux(self.e_spectrum, self.h_spectrum)))

    def _inverse(self, spectrum):
        return np.fft.fftshift(np.fft.ifft2(spectrum, axes=(0, 1)), axes=(0, 1))

    def propagate(self, height_km):
        """Evaluate fields, phase derivatives and normal flux in a moving cell."""
        z_m = float(height_km) * 1000.
        if z_m < 0.:
            raise ValueError("height must be nonnegative")
        shift_u_m = z_m / np.tan(self.elevation_rad)
        ref_phase = self.carrier_ks * z_m + self.carrier_ku * shift_u_m
        envelope_phase = np.exp(1j * ((self.ks - self.carrier_ks) * z_m
                                      + self.qu * shift_u_m))
        eu = self._inverse(self.e_spectrum * envelope_phase[..., None])
        hu = self._inverse(self.h_spectrum * envelope_phase[..., None])
        carrier = np.exp(1j * (ref_phase + self.carrier_ku * self.x_m[:, None]))
        electric = eu * carrier[..., None]
        magnetic = hu * carrier[..., None]
        scalar_spectrum = self.e_spectrum[..., 2] * envelope_phase
        scalar = eu[..., 2]
        du = self._inverse(1j * self.qu * scalar_spectrum)
        dv = self._inverse(1j * self.qv * scalar_spectrum)
        duu = self._inverse(-self.qu**2 * scalar_spectrum)
        duv = self._inverse(-self.qu * self.qv * scalar_spectrum)
        dvv = self._inverse(-self.qv**2 * scalar_spectrum)
        mask = np.abs(scalar) > np.max(np.abs(scalar)) * 1e-8
        inverse = np.zeros_like(scalar)
        np.divide(1., scalar, out=inverse, where=mask)
        ru, rv = du * inverse, dv * inverse
        kt = np.stack((self.carrier_ku + np.imag(ru), np.imag(rv)), axis=-1)
        hessian = np.empty(scalar.shape + (2, 2), dtype=float)
        hessian[..., 0, 0] = np.imag(duu * inverse - ru * ru)
        hessian[..., 0, 1] = np.imag(duv * inverse - ru * rv)
        hessian[..., 1, 0] = hessian[..., 0, 1]
        hessian[..., 1, 1] = np.imag(dvv * inverse - rv * rv)
        kt[~mask] = np.nan
        hessian[~mask] = np.nan
        flux = _flux(electric, magnetic)
        return {"height_km": float(height_km), "shift_u_m": float(shift_u_m),
                "reference_phase_rad": float(ref_phase), "electric": electric,
                "magnetic": magnetic, "flux_W_m2": flux,
                "power_W": _integrate_grid(flux, self.spacing_m),
                "envelope_phase_rad": np.angle(scalar), "phase_valid": mask,
                "kt_rad_m": kt, "phase_hessian_rad_m2": hessian}

    def spectral_residuals(self):
        e, h, kh = self.e_spectrum, self.h_spectrum, self.k_hat
        scale_e = np.linalg.norm(e)
        return {"dispersion_relative": float(np.max(np.abs(
                    np.sum(kh[self.allowed]*kh[self.allowed], axis=-1) - 1.))),
                "transverse_relative": float(np.linalg.norm(np.sum(kh*e, axis=-1)) / scale_e),
                "maxwell_eh_relative": float(np.linalg.norm(
                    ETA0_OHM*h - np.cross(kh, e)) / scale_e),
                "removed_spectral_fraction": self.removed_spectral_fraction}


def _port_matrix(ports):
    return np.column_stack((state_matrix(ports, "forward"),
                            state_matrix(ports, "backward")))


def _mode_arrays(ports):
    modes = ports.forward + ports.backward
    return (np.array([m.electric_suv for m in modes]),
            np.array([m.magnetic_suv for m in modes]),
            np.array([m.k_suv_rad_m for m in modes]),
            np.array([m.label for m in modes]))


def match_plane(case, source, plane, *, model=None):
    """Decompose sampled physical fields and solve a local vacuum/AH boundary.

    A finite beam is not a single plane wave.  Its local kt comes from the
    physical Ev phase.  A four-state decomposition exactly reconstructs its
    sampled tangential E/H; the forward vacuum projection error is reported.
    The local boundary solve uses that projection, avoiding interpreting the
    beam's small non-plane-wave remainder as boundary-reflected power.
    """
    if model is None:
        background, *_ = _providers(case.incident)
        model = _model(case.incident, background, "O")
    n = case.modal_samples
    axis = np.linspace(-case.modal_half_width_m, case.modal_half_width_m, n)
    nearest = np.rint(axis / source.spacing_m).astype(int) + source.case.grid_size//2
    if (n < 3 or n % 2 != 1 or np.any(nearest < 0)
            or np.any(nearest >= source.case.grid_size)
            or not np.allclose(source.x_m[nearest], axis, rtol=0., atol=1e-8)):
        raise ValueError("modal sample coordinates must lie on the FFT grid")
    shape = (n, n)
    position = np.empty(shape + (3,))
    ne = np.empty(shape)
    bfield = np.empty(shape + (3,))
    wavevector = np.empty(shape + (2,))
    coefficients = np.empty(shape + (4,), complex)
    vacuum_coefficients = np.empty(shape + (4,), complex)
    transmitted = np.empty(shape + (2,), complex)
    reflected = np.empty(shape + (2,), complex)
    port_e = np.empty(shape + (4, 3), complex)
    port_h = np.empty(shape + (4, 3), complex)
    port_k = np.empty(shape + (4, 3))
    vacuum_port_e = np.empty(shape + (4, 3), complex)
    vacuum_port_h = np.empty(shape + (4, 3), complex)
    vacuum_port_k = np.empty(shape + (4, 3))
    physical_e = np.empty(shape + (3,), complex)
    physical_h = np.empty(shape + (3,), complex)
    reconstruct_error = np.empty(shape)
    vacuum_reconstruct_error = np.empty(shape)
    forward_projection_error = np.empty(shape)
    interface_balance = np.empty(shape)
    condition = np.empty(shape)
    interface_condition = np.empty(shape)
    reflected_power = np.empty(shape)
    incident_power = np.empty(shape)
    transmitted_power = np.empty(shape)
    labels = vacuum_labels = None
    basis = source.basis_ecef
    for i, ii in enumerate(nearest):
        for j, jj in enumerate(nearest):
            p = (source.origin_ecef_km + basis[:, 0] * plane["height_km"]
                 + basis[:, 1] * ((plane["shift_u_m"] + axis[i])/1000.)
                 + basis[:, 2] * (axis[j]/1000.))
            snap = MediumSnapshot.from_ah_model(model, p, case.incident.medium_time_s)
            ku, kv = plane["kt_rad_m"][ii, jj]
            if not np.isfinite(ku + kv):
                raise ValueError("modal sample outside valid phase region")
            ah = modal_ports(snap, basis, ku, kv)
            vacuum = modal_ports(replace(snap, Ne_m3=0.), basis, ku, kv)
            m, mv = _port_matrix(ah), _port_matrix(vacuum)
            e, h = plane["electric"][ii, jj], plane["magnetic"][ii, jj]
            y = np.r_[e[1:], ETA0_OHM*h[1:]]
            denom = max(np.linalg.norm(y), np.finfo(float).tiny)
            a = np.linalg.solve(m, y)
            av = np.linalg.solve(mv, y)
            yf = mv[:, :2] @ av[:2]
            boundary = np.column_stack((m[:, :2], -mv[:, 2:]))
            tr = np.linalg.solve(boundary, yf)
            yt, yr = m[:, :2] @ tr[:2], mv[:, 2:] @ tr[2:]
            f_inc, f_ref, f_trans = _state_flux(yf), -_state_flux(yr), _state_flux(yt)
            port_e[i, j], port_h[i, j], port_k[i, j], mode_labels = _mode_arrays(ah)
            vacuum_port_e[i, j], vacuum_port_h[i, j], vacuum_port_k[i, j], vac_labels = _mode_arrays(vacuum)
            if labels is None:
                labels = mode_labels
                vacuum_labels = vac_labels
            if not np.array_equal(labels, mode_labels):
                raise ValueError("AH mode labels changed within sampled plane")
            if not np.array_equal(vacuum_labels, vac_labels):
                raise ValueError("vacuum mode labels changed within sampled plane")
            position[i, j], ne[i, j], bfield[i, j] = p, snap.Ne_m3, snap.B_ecef_T
            physical_e[i, j], physical_h[i, j] = e, h
            wavevector[i, j] = (ku, kv)
            coefficients[i, j], vacuum_coefficients[i, j] = a, av
            transmitted[i, j], reflected[i, j] = tr[:2], tr[2:]
            reconstruct_error[i, j] = np.linalg.norm(m @ a - y) / denom
            vacuum_reconstruct_error[i, j] = np.linalg.norm(mv @ av - y) / denom
            forward_projection_error[i, j] = np.linalg.norm(yf - y) / denom
            interface_balance[i, j] = abs(f_inc - f_ref - f_trans) / max(abs(f_inc), 1e-30)
            condition[i, j], interface_condition[i, j] = np.linalg.cond(m), np.linalg.cond(boundary)
            incident_power[i, j], reflected_power[i, j], transmitted_power[i, j] = f_inc, f_ref, f_trans
    return {"axis_m": axis, "position_ecef_km": position, "Ne_m3": ne,
            "B_ecef_T": bfield, "kt_rad_m": wavevector, "ah_coefficients": coefficients,
            "vacuum_coefficients": vacuum_coefficients,
            "boundary_transmitted_coefficients": transmitted,
            "boundary_reflected_coefficients": reflected, "port_electric_suv": port_e,
            "port_magnetic_suv": port_h, "port_k_suv_rad_m": port_k, "port_labels": labels,
            "vacuum_port_electric_suv": vacuum_port_e,
            "vacuum_port_magnetic_suv": vacuum_port_h,
            "vacuum_port_k_suv_rad_m": vacuum_port_k, "vacuum_port_labels": vacuum_labels,
            "physical_electric_suv_V_m": physical_e, "physical_magnetic_suv_A_m": physical_h,
            "reconstruction_relative": reconstruct_error,
            "vacuum_reconstruction_relative": vacuum_reconstruct_error,
            "forward_projection_relative": forward_projection_error,
            "interface_balance_relative": interface_balance, "condition": condition,
            "interface_condition": interface_condition,
            "incident_flux_W_m2": incident_power, "reflected_flux_W_m2": reflected_power,
            "transmitted_flux_W_m2": transmitted_power,
            "physical_flux_W_m2": plane["flux_W_m2"][np.ix_(nearest, nearest)]}


def sampled_background_phase(case, source, offsets_m, step_km):
    """Straight-path AH-versus-vacuum phase on finitely sampled offsets."""
    background, *_ = _providers(case.incident)
    model = _model(case.incident, background, "O")
    heights = case.matching_planes_km
    z = np.arange(round(max(heights)/step_km) + 1) * step_km
    if not all(np.any(np.isclose(z, h, atol=1e-10, rtol=0.)) for h in heights):
        raise ValueError("path samples do not include both matching planes")
    b = source.basis_ecef
    cot = 1. / np.tan(source.elevation_rad)
    direction = b[:, 0] * np.sin(source.elevation_rad) + b[:, 1] * np.cos(source.elevation_rad)
    output = np.empty((len(offsets_m), len(offsets_m), len(heights), 2))
    for i, u in enumerate(offsets_m):
        for j, v in enumerate(offsets_m):
            nminus1 = np.empty((len(z), 2))
            for k, zz in enumerate(z):
                p = source.origin_ecef_km + b[:, 0]*zz + b[:, 1]*(u/1000. + cot*zz) + b[:, 2]*(v/1000.)
                roots = model.roots(p, direction, t=case.incident.medium_time_s)
                for m, label in enumerate(("O", "X")):
                    n2 = roots[label]
                    if not np.isfinite(n2.real) or abs(n2.imag) > 1e-10 or n2.real <= 0.:
                        raise ValueError("nonpropagating sample along phase path")
                    # Stable near unity, including the very dilute lower ionosphere.
                    nminus1[k, m] = (n2.real - 1.) / (np.sqrt(n2.real) + 1.)
            for h, height in enumerate(heights):
                count = int(np.flatnonzero(np.isclose(z, height, rtol=0., atol=1e-10))[0]) + 1
                for m in range(2):
                    output[i, j, h, m] = (source.k0 * 1000. / np.sin(source.elevation_rad)
                                           * np.trapezoid(nminus1[:count, m], z[:count]))
    return output


def _save_plane(path, source, plane):
    e_ecef = np.einsum("ab,ijb->ija", source.basis_ecef, plane["electric"])
    h_ecef = np.einsum("ab,ijb->ija", source.basis_ecef, plane["magnetic"])
    np.savez_compressed(path, offset_m=source.x_m, basis_suv_ecef=source.basis_ecef,
                        origin_ecef_km=source.origin_ecef_km,
                        height_km=plane["height_km"], center_shift_u_m=plane["shift_u_m"],
                        carrier_ku_rad_m=source.carrier_ku,
                        reference_phase_rad=plane["reference_phase_rad"],
                        electric_ecef_V_m=e_ecef, magnetic_ecef_A_m=h_ecef,
                        flux_W_m2=plane["flux_W_m2"], envelope_phase_rad=plane["envelope_phase_rad"],
                        phase_valid=plane["phase_valid"], kt_rad_m=plane["kt_rad_m"],
                        phase_hessian_rad_m2=plane["phase_hessian_rad_m2"])


def _finite(value):
    return float(value) if np.isfinite(value) else None


def run_ground_source():
    case = GroundSourceCase()
    source = VectorVacuumSource(case)
    background, *_ = _providers(case.incident)
    model = _model(case.incident, background, "O")
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"format": FORMAT, "case": asdict(case), "spectral": source.spectral_residuals(),
               "spectral_power_W": source.spectral_power_W, "planes": {},
               "conventions": {
                   "source": "Ideal upward Gaussian TE field through the ground tangent plane; normalized by its E cross H* integral, not calibrated feed power or EIRP.",
                   "coordinates": "s,u,v = up,north,west at equatorial TX; planes translate along s, not spherical height surfaces.",
                   "phase": "Ev phase = reference_phase + carrier_ku*offset_u + envelope_phase, modulo 2pi; kt and Hessian from physical Ev, not AH eigenvector gauge.",
                   "matching": "Full four-state AH decomposition of physical E/H; boundary uses forward vacuum projection with its residual recorded. Local kt approximation, not full-beam boundary solve.",
                   "port_gauge": "Each existing port has unit absolute normal W/m2 and its largest E component real positive; E/H/k bases saved at every point.",
                   "phase_sampling": "Straight-path finite transverse and z samples in parameterized smooth background; no continuous aperture bound.",
                   "excluded": "No scattering window, AH continuation to 230 km, receiver or absolute transmitter-to-receiver power."}}
    for h in (0.,) + case.matching_planes_km:
        plane = source.propagate(h)
        key = f"{int(h):03d}km"
        _save_plane(OUT / f"plane_{key}.npz", source, plane)
        item = {"height_along_up_km": h, "center_shift_u_m": plane["shift_u_m"],
                "cell_power_W": plane["power_W"], "reference_phase_rad": plane["reference_phase_rad"]}
        if h == 0.:
            u, v = np.meshgrid(source.x_m/1000., source.x_m/1000., indexing="ij")
            radial_height = np.sqrt(case.incident.earth_radius_km**2 + u*u + v*v) - case.incident.earth_radius_km
            item.update({"min_spherical_height_km": float(np.min(radial_height)),
                         "max_spherical_height_km": float(np.max(radial_height))})
        if h != 0.:
            matching = match_plane(case, source, plane, model=model)
            np.savez_compressed(OUT / f"matching_{key}.npz", **matching)
            item.update({"sample_half_width_m": case.modal_half_width_m,
                         "sample_count_per_axis": case.modal_samples,
                         "sampled_cell_power_W": _trapz2(matching["physical_flux_W_m2"], matching["axis_m"]),
                         "max_ah_reconstruction_relative": _finite(np.max(matching["reconstruction_relative"])),
                         "max_vacuum_reconstruction_relative": _finite(np.max(matching["vacuum_reconstruction_relative"])),
                         "max_forward_projection_relative": _finite(np.max(matching["forward_projection_relative"])),
                         "max_interface_balance_relative": _finite(np.max(matching["interface_balance_relative"])),
                         "max_ah_condition": _finite(np.max(matching["condition"])),
                         "min_forward_ox_ks_gap_rad_m": _finite(np.min(np.abs(
                             matching["port_k_suv_rad_m"][..., 0, 0] -
                             matching["port_k_suv_rad_m"][..., 1, 0]))),
                         "max_interface_condition": _finite(np.max(matching["interface_condition"])),
                         "integrated_reflected_over_incident": _finite(
                             _trapz2(matching["reflected_flux_W_m2"], matching["axis_m"]) /
                             _trapz2(matching["incident_flux_W_m2"], matching["axis_m"]))})
        summary["planes"][key] = item
    offsets = np.linspace(-10000., 10000., 5)
    phase_fine = sampled_background_phase(case, source, offsets, .25)
    phase_medium = sampled_background_phase(case, source, offsets, .5)
    phase_coarse = sampled_background_phase(case, source, offsets, 1.)
    np.savez_compressed(OUT / "phase_samples.npz", offsets_m=offsets,
                        heights_km=case.matching_planes_km, fine_step_km=.25,
                        medium_step_km=.5, coarse_step_km=1.,
                        phase_fine_rad=phase_fine, phase_medium_rad=phase_medium,
                        phase_coarse_rad=phase_coarse,
                        branch_labels=np.array(["O", "X"]))
    for h, height in enumerate(case.matching_planes_km):
        v = phase_fine[:, :, h, :]
        coarse9 = v[::2, ::2]
        summary["planes"][f"{int(height):03d}km"]["sampled_ah_vacuum_phase"] = {
            "offset_half_width_m": 10000., "transverse_samples_per_axis": [3, 5],
            "path_step_km": [.25, .5, 1.], "max_abs_rad_3x3": float(np.max(np.abs(coarse9))),
            "max_abs_rad_5x5": float(np.max(np.abs(v))),
            "max_ox_difference_rad_5x5": float(np.max(np.abs(v[..., 0]-v[..., 1]))),
            "max_path_delta_025_vs_05_rad": float(np.max(np.abs(v-phase_medium[:, :, h, :]))),
            "max_path_delta_05_vs_1_rad": float(np.max(np.abs(phase_medium[:, :, h, :]-phase_coarse[:, :, h, :])))}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")
    print("S4n ground source written:", OUT)
    print("source/195km/200km W:", *(summary["planes"][k]["cell_power_W"]
                                    for k in ("000km", "195km", "200km")))
    return True
