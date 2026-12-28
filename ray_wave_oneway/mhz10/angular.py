"""Radiating O and X modes of a finite equivalent polarization source.

The field convention is exp(i*k.r-i*omega*t). The source P=(epsilon- epsilon_b)E
is relative polarization in V/m. A frozen *lossless* magnetoionic reference
defines single-mode intensity and energy direction. Collisions remain in P.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import sys
import zipfile

import numpy as np
from scipy.constants import c
from scipy.ndimage import spline_filter
from numpy.polynomial.legendre import leggauss

from utils import ecef_to_geodetic, enu_basis_wgs84
from .maxwell import tensor, ETA

OUTPUT = Path(__file__).resolve().parents[2] / "output2/ray_wave_oneway/mhz10_v1/angular"
MODES = ("O", "X")
COVERAGE_LIMIT = .6


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def tangent_frame(n):
    """Right-handed frame with the last column normal to the wavefront."""
    ref = np.where(abs(n[..., 2:3]) > .9, [0., 1., 0.], [0., 0., 1.])
    u = unit(np.cross(ref, n))
    return np.stack((u, np.cross(n, u), n), axis=-1)


def mode_fields(k0, eps, normals):
    """Return (k, E, g), each (..., O/X, three components).

    E is normalized to 1 W/m² flux through a plane normal to k.
    The formula assumes undercritical propagation and Hermitian epsilon.
    """
    q = tangent_frame(normals)
    a = q.swapaxes(-2, -1) @ np.asarray(eps, complex) @ q
    et = a[..., :2, :2] - (
        a[..., :2, 2, None] * a[..., None, 2, :2] / a[..., 2:3, 2:3]
    )
    n2, polarization = np.linalg.eigh(et)
    if np.min(n2) <= 0.:
        raise ValueError("reference dielectric has cut-off or evanescent modes")
    n = np.sqrt(n2[..., ::-1])
    et = polarization[..., :, ::-1]
    es = -(a[..., 2:3, :2] @ et) / a[..., 2:3, 2:3]
    e = q @ np.concatenate((et, es), axis=-2)
    idx = np.argmax(abs(e), axis=-2, keepdims=True)
    e *= np.exp(-1j * np.angle(np.take_along_axis(e, idx, axis=-2)))
    e = e.swapaxes(-2, -1) * np.sqrt(2*ETA/n)[..., :, None]
    kv = k0 * n[..., :, None] * normals[..., None, :]
    g = unit(np.cross(e, np.cross(kv/k0, e).conj()).real)
    return kv, e, g


def energy_jacobian(k0, eps, normals, step=5.e-5):
    """Jacobian dΩ_g/dΩ_k on a local orthonormal tangent frame."""
    q = tangent_frame(normals)
    dg = []
    for i in range(2):
        offset = step*q[..., :, i]
        _, _, plus = mode_fields(k0, eps, unit(normals+offset))
        _, _, minus = mode_fields(k0, eps, unit(normals-offset))
        dg.append((plus-minus)/(2*step))
    jac = np.linalg.norm(np.cross(*dg), axis=-1)
    if np.min(jac) < .01:
        raise ValueError("energy-direction caustic intersects the observation grid")
    return jac


def invert_energy(k0, eps, directions):
    """Find O and X wave normals that carry flux in the specified directions."""
    inverse = []
    for i in range(2):
        x = directions.copy()
        for _ in range(16):
            _, _, g = mode_fields(k0, eps, x)
            delta = g[..., i, :]-directions
            if np.max(abs(delta)) < 3.e-13:
                break
            x = unit(x-delta)
        else:
            raise ValueError("wave normal/energy direction inversion failed")
        inverse.append(x)
    return np.stack(inverse, axis=-2)


def import_finufft():
    try:
        import finufft
    except ModuleNotFoundError as exception:
        dep = OUTPUT/"deps"
        if not (dep/"finufft").is_dir():
            raise ModuleNotFoundError(
                "Install FINUFFT 2.5.1 in the active environment or angular/deps"
            ) from exception
        sys.path.insert(0, str(dep))
        import finufft
    return finufft


class SourceSpectrum:
    """Continuous tensor-product quintic spline interpolation of sampled P.

    The envelope vanishes toward the edges. A zero extension and sinc^6 factor
    retain the finite spatial extent and remove the raw FFT periodic replicas.
    Frequencies outside the documented fraction of Nyquist are flagged. Their
    interpolation estimates cannot extend the physical resolution of the wave solve.
    """
    def __init__(self, axes_uvs, envelope, carrier, order=5):
        self.axes = tuple(np.asarray(axes_uvs[i], dtype=float) for i in (2, 0, 1))
        self.shape = tuple(len(x) for x in self.axes)
        self.steps = np.array([x[1]-x[0] for x in self.axes])
        if min(self.steps) <= 0 or any(
                not np.allclose(np.diff(x), h, rtol=1.e-9, atol=1.e-11)
                for x, h in zip(self.axes, self.steps)):
            raise ValueError("source axes must be uniformly spaced and increasing")
        self.carrier = np.asarray(carrier, dtype=float)
        self.envelope = np.ascontiguousarray(envelope, dtype=np.complex128)
        if self.envelope.shape != (*self.shape, 3):
            raise ValueError("invalid source polarization field shape or samples")
        self.order = order
        self.pad = 12 if order else 0
        peak = 0.
        for block in np.array_split(self.envelope, max(1,len(self.envelope)//8)):
            if not np.isfinite(block).all():
                raise ValueError("non-finite source polarization")
            peak = max(peak, np.max(abs(block)))
        if peak > 0.:
            self.edge_fraction = [
                float(max(abs(np.take(self.envelope, [0, -1], axis=i)).max(), 0.)/peak)
                for i in range(3)
            ]
        else:
            self.edge_fraction = [0., 0., 0.]

    def _phases(self, wavevector):
        q = (wavevector-self.carrier)[..., [2, 0, 1]]
        phase = q*self.steps
        coverage = np.max(abs(phase), axis=-1)/np.pi
        return phase.reshape(-1, 3), coverage

    def coefficients(self, component):
        part = self.envelope[..., component]
        if self.order:
            part = np.pad(part,self.pad)
            spline_filter(part, order=self.order, mode="constant", output=part)
        return part

    def evaluate(self, wavevector):
        """Evaluate volume Fourier integrals in (V/m)*m³ for each wavevector."""
        finufft = import_finufft()
        phase, coverage = self._phases(np.asarray(wavevector, dtype=float))
        # FINUFFT assumes centred coefficient indices. Restore the physical origin
        # and retain the full, unfolded phase when evaluating the spline transform.
        folded = np.ascontiguousarray(((phase+np.pi) % (2*np.pi)-np.pi).T)
        correction = np.prod(np.sinc(phase/(2*np.pi))**(self.order+1), axis=1)
        if not self.order:
            correction = np.ones(len(phase))
        correction *= np.prod(self.steps)
        pad = self.pad
        shape = tuple(x+2*pad for x in self.shape)
        start = np.array([x[0]/h-pad for x, h in zip(self.axes, self.steps)])
        # Bound FFT workspace to ~200 MB for this task on a 16 GB workstation.
        n_s = min(shape[0], max(8, int(4_000_000/np.prod(shape[1:]))))
        nspl = (shape[0]+n_s-1)//n_s
        breaks = np.linspace(0, shape[0], nspl+1, dtype=int)
        plans = {}
        result = np.zeros((len(phase), 3), dtype=np.complex128)
        for cidx in range(3):
            part = self.coefficients(cidx)
            for low, high in zip(breaks[:-1], breaks[1:]):
                size = (high-low, *shape[1:])
                if size not in plans:
                    # Do not hold more than one oversampled FFT workspace concurrently.
                    plans.clear()
                    plan = finufft.Plan(2, size, eps=2.e-9, isign=-1,
                                        nthreads=1, upsampfac=1.25)
                    plan.setpts(*folded)
                    plans[size] = plan
                    del plan
                center = start+np.array([low, 0, 0])+np.array(size)//2
                output = plans[size].execute(np.ascontiguousarray(part[low:high, :, :]))
                result[:, cidx] += correction*np.exp(-1j*(phase@center))*output
        return result.reshape(np.shape(wavevector)), coverage

    def direct_check(self, wavevectors):
        """Exact discrete transform for debugging an unpadded quadrature."""
        phase, _ = self._phases(np.asarray(wavevectors))
        positions = [x/h for x, h in zip(self.axes, self.steps)]
        weights = [np.exp(-1j*p[:, None]*x[None, :]) for p, x in zip(phase.T, positions)]
        return np.einsum("ns,nu,nv,suvc->nc", *weights, self.envelope,
                         optimize=True) * np.prod(self.steps)


def wave_power(k0, eps, source, normals):
    """dP/dΩ on wave-normal and energy spheres and complex modal amplitude."""
    kv, e, g = mode_fields(k0, eps, normals)
    jac = energy_jacobian(k0, eps, normals)
    p, coverage = source.evaluate(kv)
    amp = 1j*k0/(4*ETA)*np.einsum("...i,...i->...", e.conj(), p)
    power_n = abs(amp)**2*np.sum(kv**2, axis=-1)/(2*np.pi)**2
    return dict(wavevector_rad_m=kv, energy_direction_uvs=g, amplitude=amp,
                power_k_W_sr=power_n, power_W_sr=power_n/jac, jacobian=jac,
                detuning_fraction_Nyquist=coverage, resolved_band=coverage <= COVERAGE_LIMIT)


def energy_power(k0, eps, source, directions):
    normals = invert_energy(k0, eps, directions)
    data = wave_power(k0, eps, source, normals)
    return {key: np.stack((a[..., 0, 0, *([slice(None)]*(a.ndim-normals.ndim))],
                           a[..., 1, 1, *([slice(None)]*(a.ndim-normals.ndim))]), axis=directions.ndim-1)
            for key, a in data.items()}


def global_grid(step=5.):
    elev = np.linspace(-90., 90., int(round(180/step))+1)
    az = np.linspace(0., 360., int(round(360/step))+1)
    theta, phi = np.deg2rad(np.meshgrid(elev, az, indexing="ij"))
    g = np.stack((np.cos(theta)*np.cos(phi), np.cos(theta)*np.sin(phi), np.sin(theta)), axis=-1)
    return az, elev, g


def integration_grid(normal, level=1):
    """Gaussian quadrature in cos(theta) and uniform azimuth with pole refinement."""
    limits = np.array([0., .06, .12, .25, .5, 1., 2., 4., 8., 16., 32., 64., 90.])
    edges = np.cos(np.deg2rad(np.r_[limits, 180-limits[-2::-1]]))
    nodes, weights = leggauss(6+2*level)
    span = (edges[:-1]-edges[1:])/2
    mu = (span[:, None]*nodes+(edges[1:]+span)[:, None]).ravel()
    n_phi = 48*level
    phi = (2*np.pi/n_phi)*np.arange(n_phi)
    proj = np.sqrt(1.-mu**2)
    v = np.stack((proj[:, None]*np.cos(phi), proj[:, None]*np.sin(phi),
                  np.broadcast_to(mu[:, None], (len(mu), n_phi))), axis=-1)
    g = v @ tangent_frame(normal).T
    weight = (2*np.pi/n_phi)*np.broadcast_to((span[:, None]*weights).ravel()[:, None], g.shape[:2])
    return g, weight


def patch(direction, radius_deg=1., n=81):
    axes = np.linspace(-radius_deg, radius_deg, n)
    frame = tangent_frame(direction)
    tangent = np.tan(np.deg2rad(axes))
    p, q = np.meshgrid(tangent, tangent, indexing="xy")
    return axes, unit(direction + p[..., None]*frame[:, 0] + q[..., None]*frame[:, 1])


def widths_and_circles(k0, eps, source, peak, include_fixed_elevation=True):
    basis = tangent_frame(peak)
    small = np.arange(-3., 3.00002, .0025)
    wide = np.arange(-180., 180.01, 1.)
    angles = np.union1d(wide, small)
    angles_rad = np.deg2rad(angles)[None, :, None]
    g = np.cos(angles_rad)*peak + np.sin(angles_rad)*basis[:, :2].T[:, None, :]
    data = energy_power(k0, eps, source, g)
    widths = []
    for curve in data["power_W_sr"].sum(axis=-1):
        center = np.searchsorted(angles, 0.)
        half = curve[center]*.5
        contours = []
        for l, r in ((slice(None, center+1), True), (slice(center, None), False)):
            xx, yy = angles[l], curve[l]
            if r:
                xx, yy = xx[::-1], yy[::-1]
            low = np.flatnonzero(yy < half)
            if len(low) and low[0] > 0:
                j = low[0]
                contours.append(float(np.interp(half, yy[j-1:j+1][::-1], xx[j-1:j+1][::-1])))
        widths.append(float(contours[1]-contours[0]) if len(contours) == 2 else None)
    if include_fixed_elevation:
        az = np.union1d(np.linspace(0.,360.,721),
                        np.mod(np.rad2deg(np.arctan2(peak[1], peak[0]))+small, 360))
        phi = np.deg2rad(az)
        elev = np.arcsin(peak[2])
        azi_g = np.stack((np.cos(elev)*np.cos(phi), np.cos(elev)*np.sin(phi),
                          np.full(len(phi), peak[2])), axis=-1)
        azi = energy_power(k0, eps, source, azi_g)
    else:
        az, azi_g, azi = None, None, None
    return angles, g, data, widths, az, azi_g, azi


def geographic(direction, basis, origin_km):
    enu = enu_basis_wgs84(*ecef_to_geodetic(origin_km)[:2])
    ecef = direction @ basis
    d = ecef @ enu
    return float(np.rad2deg(np.arctan2(d[0], d[1])) % 360.), float(np.rad2deg(np.arcsin(np.clip(d[2], -1, 1))))


def summarize_peak(data, basis, origin):
    power = data["power_W_sr"]
    idx = np.unravel_index(np.argmax(power), power.shape)
    g = data["energy_direction_uvs"][idx]
    az, el = geographic(g, basis, origin)
    return dict(mode=MODES[idx[-1]], peak_W_sr=float(power[idx]),
                direction_uvs=g.tolist(), direction_ecef=(g@basis).tolist(),
                local_azimuth_deg=float(np.rad2deg(np.arctan2(g[1], g[0])) % 360.),
                local_elevation_deg=float(np.rad2deg(np.arcsin(g[2]))),
                polar_angle_from_s_deg=float(np.rad2deg(np.arccos(np.clip(g[2], -1., 1.)))),
                azimuth_enu_deg=az, elevation_enu_deg=el,
                wavevector_uvs_rad_m=data["wavevector_rad_m"][idx].tolist(),
                wavevector_ecef_rad_m=(data["wavevector_rad_m"][idx]@basis).tolist(),
                in_resolved_band=bool(data["resolved_band"][idx]))


def uncompressed_npz_array(path, key):
    """Memory-map large uncompressed NumPy arrays from the generated archive."""
    with zipfile.ZipFile(path) as z:
        item = z.getinfo(key+".npy")
        if item.compress_type != zipfile.ZIP_STORED:
            return None
    with Path(path).open("rb") as fp:
        fp.seek(item.header_offset)
        header = fp.read(30)
        if header[:4] != b"PK\x03\x04":
            raise ValueError("invalid local ZIP header")
        name_size, extra_size = struct.unpack_from("<HH",header,26)
        fp.seek(name_size+extra_size,1)
        version = np.lib.format.read_magic(fp)
        if version == (1,0):
            shape, order, dtype = np.lib.format.read_array_header_1_0(fp)
        elif version == (2,0):
            shape, order, dtype = np.lib.format.read_array_header_2_0(fp)
        else:
            return None
        if dtype.hasobject:
            raise ValueError("object array is not supported")
        return np.memmap(path,dtype,mode="r",offset=fp.tell(),shape=shape,
                         order="F" if order else "C")


def load_source(path, order=5):
    polarization = uncompressed_npz_array(path,"polarization")
    with np.load(path, allow_pickle=False) as f:
        axes = [f[x] for x in ("u", "v", "s")]
        src = SourceSpectrum(axes, f["polarization"] if polarization is None else polarization,
                             f["carrier"], order)
        keys = ("freq_hz", "ne_m3", "b_local_T", "nu_s", "basis", "origin_km")
        meta = {k: f[k] for k in keys}
        if not (float(meta["freq_hz"]) > 0 and float(meta["ne_m3"]) >= 0 and float(meta["nu_s"]) >= 0):
            raise ValueError("invalid local reference frequency, density or collision rate")
        basis = meta["basis"]
        if basis.shape != (3,3) or not np.allclose(basis@basis.T,np.eye(3),atol=1.e-10) or np.linalg.det(basis) < 0:
            raise ValueError("source basis must be a right-handed orthonormal frame")
        for item in ("S_inc_W_m2", "incident_power_W"):
            if item in f:
                meta[item] = float(f[item])
    return src, meta


def solve(path, output, level=2, order=5):
    source, meta = load_source(path, order)
    f = float(meta["freq_hz"])
    eps = tensor(f, meta["ne_m3"], meta["b_local_T"], 0.)
    assert np.max(abs(eps-eps.conj().T)) < 1.e-12
    k0 = 2*np.pi*f/c
    basis, origin = meta["basis"], meta["origin_km"]
    az, elev, direction = global_grid(step=3.)
    globe = energy_power(k0, eps, source, direction)
    integration_normal = unit(source.carrier) if np.linalg.norm(source.carrier) else np.array([0.,0.,1.])
    normals, weights = integration_grid(integration_normal, level)
    q = wave_power(k0, eps, source, normals)
    power = q["power_k_W_sr"]*weights[..., None]
    band = q["resolved_band"]
    forward = q["energy_direction_uvs"][..., 2] >= 0.
    def power_sum(mask):
        return np.sum(np.where(mask, power, 0.), axis=(0, 1)).tolist()
    peak = summarize_peak({**q, "power_W_sr": np.where(band, q["power_W_sr"], 0.)}, basis, origin)
    angles, directions = patch(np.array(peak["direction_uvs"]))
    zoom = energy_power(k0, eps, source, directions)
    r = np.where(zoom["resolved_band"], zoom["power_W_sr"], 0.)
    loc = np.unravel_index(np.argmax(r.sum(axis=-1)), r.shape[:-1])
    peak_direction = directions[loc]
    # Refine on a smaller patch while keeping the broad chart for readable axes.
    fine_axes, fine_dirs = patch(peak_direction, .06, 41)
    fine_zoom = energy_power(k0, eps, source, fine_dirs)
    fine_power = np.sum(np.where(fine_zoom["resolved_band"], fine_zoom["power_W_sr"], 0.), axis=-1)
    ip = np.unravel_index(np.argmax(fine_power), fine_power.shape)
    peak_direction = fine_dirs[ip]
    mode_peak = {key: array[ip].reshape(1,*array[ip].shape) for key, array in fine_zoom.items()}
    mode_peak["power_W_sr"] = np.where(mode_peak["resolved_band"], mode_peak["power_W_sr"], 0.)
    peak = summarize_peak(mode_peak, basis, origin)
    peak["total_W_sr"] = float(fine_power[ip])
    cuts_angle, cuts_dir, cuts, width, az_cut_angle, az_cut_dir, az_cut = widths_and_circles(
        k0, eps, source, peak_direction)
    peak["half_power_widths_deg"] = width
    peak["cut_tangent_uvs"] = tangent_frame(peak_direction)[:, :2].T.tolist()
    fwd, back = np.asarray(power_sum(band & forward)), np.asarray(power_sum(band & ~forward))
    fwdback_db = 10*np.log10(fwd.sum()/back.sum()) if back.sum() > 0. and fwd.sum() > 0. else None
    report = dict(
        source=Path(path).name, mode_order=list(MODES), frequency_Hz=f,
        reference_ne_m3=float(meta["ne_m3"]), reference_b_uvs_T=meta["b_local_T"].tolist(),
        source_collision_s=float(meta["nu_s"]), radiation_projection_collision_s=0.,
        origin_ecef_km=origin.tolist(), basis_uvs_ecef=basis.tolist(),
        source_shape_suv=list(source.shape), source_steps_suv_m=source.steps.tolist(),
        source_edge_max_fraction_suv=source.edge_fraction,
        source_carrier_uvs_rad_m=source.carrier.tolist(), resolved_fraction_Nyquist=COVERAGE_LIMIT,
        quadrature_level=int(level), mean_measure_resolved_fraction=float(
            np.sum(band*weights[..., None])/(8*np.pi)), peak=peak,
        integrated_W=dict(resolved=power_sum(band), model_spline=power_sum(np.ones_like(band)),
                          forward_resolved=fwd.tolist(), backward_resolved=back.tolist(),
                          forward_model_spline=power_sum(forward), backward_model_spline=power_sum(~forward)),
        forward_backward_resolved_only_dB=float(fwdback_db) if fwdback_db is not None else None,
        max_dP_dOmega_outside_band_model_W_sr=np.max(np.where(band, 0., q["power_W_sr"]), axis=(0, 1)).tolist(),
        source_interpolation_order=order,
        coordinate_definition="(u,v,s) right handed; local azimuth from +u toward +v; elevation from uv plane")
    if (with_inc := meta.get("S_inc_W_m2")) is not None:
        if with_inc <= 0.:
            raise ValueError("incident irradiance normalization must be positive")
        report["reference_incident_irradiance_W_m2"] = with_inc
        report["local_peak_equivalent_bistatic_RCS_m2"] = float(4*np.pi*peak["total_W_sr"]/with_inc)
        if report["local_peak_equivalent_bistatic_RCS_m2"] > 0.:
            report["local_peak_equivalent_bistatic_RCS_dBsm"] = float(
                10*np.log10(report["local_peak_equivalent_bistatic_RCS_m2"]))
    if "incident_power_W" in meta:
        report["incident_power_W"] = meta["incident_power_W"]
    arrays = dict(azimuth_deg=az, elevation_deg=elev, global_direction_uvs=direction,
                  peak_offset_deg=angles, peak_direction_uvs=directions,
                  fine_peak_offset_deg=fine_axes, fine_peak_direction_uvs=fine_dirs,
                  quadrature_normal_uvs=normals, quadrature_weight_sr=weights,
                  circle_angle_deg=cuts_angle, circle_direction_uvs=cuts_dir,
                  azcut_angle_deg=az_cut_angle, azcut_direction_uvs=az_cut_dir)
    for group, data in (("global", globe), ("peak", zoom), ("fine", fine_zoom), ("quadrature", q),
                        ("circle", cuts), ("azcut", az_cut)):
        arrays.update({f"{group}_{key}": value for key, value in data.items()})
        if with_inc is not None:
            arrays[f"{group}_equivalent_local_bistatic_RCS_m2"] = (
                4*np.pi/with_inc*data["power_W_sr"])
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output.with_suffix(".npz"), **arrays)
    output.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=True, indent=2)+"\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT/"angular")
    parser.add_argument("--level", type=int, default=2)
    parser.add_argument("--order", type=int, choices=(0, 3, 5), default=5)
    args = parser.parse_args()
    report = solve(args.source, args.output, args.level, args.order)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
