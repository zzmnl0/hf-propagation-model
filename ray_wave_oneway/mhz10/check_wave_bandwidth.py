"""Audit archived source bandwidth and test unresolved tails on selected lines.

The three marginal FFTs use every voxel of the archived demodulated source.
Line resampling re-evaluates the physical contrast on a refined grid after
de-embedding the saved electric field. It does not recover unresolved field
structure and provides conditional line results, rather than a 4pi bound.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import time
from zipfile import ZipFile, ZIP_STORED

import numpy as np
import psutil
from scipy.constants import c
from scipy.fft import fft, fftfreq
from scipy.interpolate import make_interp_spline

from .link import AMP, BODY, SCALES
from .ray_engine import ENVIRONMENT, RayEngine


class ArchivedSource:
    """Read slab or stripe ranges directly from the stored NPZ member."""

    def __init__(self, file):
        with ZipFile(file) as archive:
            self.member = archive.getinfo("polarization.npy")
        if self.member.compress_type != ZIP_STORED:
            raise ValueError("Volume streaming requires a stored polarization member")
        self.stream = file.open("rb")
        self.stream.seek(self.member.header_offset)
        head = self.stream.read(30)
        if head[:4] != b"PK\x03\x04":
            raise ValueError("Malformed volume member")
        name, extra = struct.unpack_from("<HH", head, 26)
        self.stream.seek(name + extra, 1)
        if np.lib.format.read_magic(self.stream) != (1, 0):
            raise ValueError("Unexpected polarization array header")
        self.shape, fortran, self.dtype = np.lib.format.read_array_header_1_0(self.stream)
        self.offset = self.stream.tell()
        if self.dtype != np.dtype("complex128") or fortran or len(self.shape) != 4:
            raise ValueError("Expected an s,u,v,component complex128 source")

    def get(self, start, count):
        self.stream.seek(self.offset + start * self.dtype.itemsize)
        data = np.fromfile(self.stream, dtype=self.dtype, count=count)
        if data.size != count:
            raise ValueError("Archived polarization is truncated")
        return data

    def slabs(self, start, count):
        size = int(np.prod(self.shape[1:]))
        return self.get(start * size, count * size).reshape((count, *self.shape[1:]))

    def stripes(self, start, count):
        ns, nu, nv, nc = self.shape
        out = np.empty((ns, count, nv, nc), dtype=self.dtype)
        for i in range(ns):
            out[i] = self.get((i * nu + start) * nv * nc, count * nv * nc).reshape(count, nv, nc)
        return out


def squared_norm(x):
    return np.sum(np.abs(x) ** 2)


def marginal_power(source):
    ns, nu, nv, _ = source.shape
    powers = [np.zeros(n) for n in (nu, nv, ns)]
    for i in range(0, ns, 6):
        chunk = source.slabs(i, min(6, ns - i))
        powers[0] += np.sum(abs(fft(chunk, axis=1, norm="ortho")) ** 2, axis=(0, 2, 3))
        powers[1] += np.sum(abs(fft(chunk, axis=2, norm="ortho")) ** 2, axis=(0, 1, 3))
    for j in range(0, nu, 10):
        chunk = source.stripes(j, min(10, nu - j))
        powers[2] += np.sum(abs(fft(chunk, axis=0, norm="ortho", overwrite_x=True)) ** 2,
                            axis=(1, 2, 3))
    assert np.ptp([p.sum() for p in powers]) < 2.0e-12 * powers[0].sum()
    return powers


def taper(radius, start, stop):
    """Evaluate the complement of the quintic without cancellation at its cut."""
    remaining = np.clip((stop - abs(radius)) / (stop - start), 0.0, 1.0)
    return remaining ** 3 * (10.0 - remaining * (15.0 - 6.0 * remaining))


def contrast(uvw, engine, meta):
    """Continuous local dielectric difference from the electron momentum law."""
    pos = meta["origin_km"] + uvw @ meta["basis"] / 1000.0
    ne, nu_en, nu_ei, coulomb, b = engine.sample_components(pos)
    h = engine.geodetic(pos)[..., 2]
    f = float(meta["freq_hz"])
    wave = 2.0 * np.pi * f
    p = (h - 300.0) / 30.0
    background = (9.5e6 ** 2 / engine.plasma_coefficient) * np.exp(0.5 * (1.0 - p - np.exp(-p)))
    radius = (uvw - BODY) / SCALES
    extra = (AMP * background * np.exp(-np.sum(radius ** 2, axis=1))
             * taper(radius[:, 0], 2.6, 3.0) * taper(radius[:, 1], 2.6, 3.0)
             * taper(radius[:, 2], 3.5, 4.0))
    change = extra / ne
    # An analytic reciprocal identity retains accuracy where delta_Ne is tiny.
    increment_nu = nu_ei * (change + (1.0 + change) * (
        np.log1p(change * np.exp(-2.0 * coulomb)) - np.log1p(change)) / (2.0 * coulomb))
    g = (b @ meta["basis"].T) * (2.0 * np.pi * 27_992_489_872.333)
    cross = np.zeros((*g.shape[:-1], 3, 3))
    cross[..., 0, 1], cross[..., 0, 2], cross[..., 1, 2] = -g[..., 2], g[..., 1], -g[..., 0]
    cross -= np.swapaxes(cross.copy(), -1, -2)
    ident = np.eye(3)
    m = (nu_en + nu_ei - 1j * wave)[..., None, None] * ident - cross
    inv_off = np.linalg.inv(m)
    inv_on = np.linalg.inv(m + increment_nu[..., None, None] * ident)
    scale = 1j * (2.0 * np.pi) ** 2 * engine.plasma_coefficient / wave
    tensor = scale * (extra[..., None, None] * inv_on
                      - (ne * increment_nu)[..., None, None] * (inv_on @ inv_off))
    return tensor, extra > 0.0


def coordinates(position, axis, values):
    uvw = np.broadcast_to(position, (len(values), 3)).copy()
    uvw[:, axis] = values
    return uvw


def relative_error(x, ref):
    return float(np.sqrt(squared_norm(x - ref) / squared_norm(ref)))


def analyse_line(position, axis, axes, samples, engine, meta, center_field):
    old = axes[axis]
    spacing = old[1] - old[0]
    uvw = coordinates(position, axis, old)
    material, active = contrast(uvw, engine, meta)
    field = np.linalg.solve(material[active], samples[active, :, None])[..., 0]
    old_transform = fft(samples, axis=0) * spacing
    old_integer = np.rint(fftfreq(len(old)) * len(old)).astype(int)
    result = {"axis": "uvs"[axis], "fixed_coords_uvs_m": [None if i == axis else float(value)
              for i, value in enumerate(position)], "native_spacing_m": float(spacing),
              "peak_source_norm": float(np.max(np.linalg.norm(samples, axis=1)))}
    if center_field is not None:
        result["contrast_deembedding_center_field_error"] = relative_error(field, center_field[active])
    fine_results = {}
    # Both interpolants act on E, whereas plasma density and collisions are
    # computed anew at each refined point. Neither directly interpolates the source.
    for factor in ((10, 20) if axis < 2 else (2, 5)):
        step = spacing / factor
        grid = old[0] + step * np.arange(len(old) * factor)
        uvw = coordinates(position, axis, grid)
        mat, use = contrast(uvw, engine, meta)
        q = 2.0 * np.pi * fftfreq(len(grid), step)
        k0 = 2.0 * np.pi * float(meta["freq_hz"]) / c
        coarse_nyquist = np.pi / spacing
        # A slight margin also covers the small magnetoionic shift of radiating modes.
        radiating_limit = (k0 if axis < 2 else 2.0 * k0) * 1.01
        missing = (abs(q) >= coarse_nyquist) & (abs(q) <= radiating_limit)
        alias = abs(q) >= coarse_nyquist
        entries = {}
        for degree in (3, 5):
            smooth = make_interp_spline(old[active], field, k=degree)
            current = np.zeros((grid.size, 3), complex)
            current[use] = (mat[use] @ smooth(grid[use])[..., None])[..., 0]
            fs = fft(current, axis=0) * step
            restricted = fs[old_integer % len(grid)]
            summed = fs.reshape(factor, len(old), 3).sum(axis=0)
            verify_alias = relative_error(summed, fft(current[::factor], axis=0) * spacing)
            assert verify_alias < 1.0e-12
            nrm = np.linalg.norm(fs, axis=1)
            entries[f"spline_k{degree}"] = {
                "tail_power_fraction_above_native_nyquist": float(squared_norm(fs[alias]) / squared_norm(fs)),
                "tail_power_fraction_in_limiting_radiating_band": float(squared_norm(fs[missing]) / squared_norm(fs)),
                "tail_peak_amplitude_fraction_in_limiting_radiating_band": float(np.max(nrm[missing]) / nrm.max()),
                "native_DFT_error_vs_unaliased_band": relative_error(old_transform, restricted),
                "coherent_alias_resampling_error_fraction": relative_error(summed, restricted),
                "native_node_reconstruction_relative_error": relative_error(current[::factor], samples)}
        fine_results[f"{step:g}_m"] = entries
    result["reconstructions"] = fine_results
    return result


def read_line(source, axis, i):
    if axis == 0:
        return source.slabs(i[2], 1)[0, :, i[1], :]
    if axis == 1:
        return source.slabs(i[2], 1)[0, i[0], :, :]
    return source.stripes(i[0], 1)[:, 0, i[1], :]


def angular_audit(angular, meta, axes):
    """Check the stored angular mask and quadrature using archived mode vectors."""
    nominal = json.loads((angular / "fine.json").read_text(encoding="utf-8"))
    peaks = json.loads((angular / "fine_peaks.json").read_text(encoding="utf-8"))
    refinement = json.loads((angular / "fine_quadrature.json").read_text(encoding="utf-8"))
    if not np.array_equal(nominal["source_carrier_uvs_rad_m"], meta["carrier"]):
        raise ValueError("Source and direction data do not use the same carrier")
    nyquist = np.pi / np.array([x[1] - x[0] for x in axes])
    limit = nominal["resolved_fraction_Nyquist"]
    with np.load(angular / "fine.npz") as data:
        vectors = data["quadrature_wavevector_rad_m"]
        energy = data["quadrature_energy_direction_uvs"]
        weights = data["quadrature_weight_sr"]
        intensity = data["quadrature_power_k_W_sr"]
        mask = np.max(abs(vectors - meta["carrier"]) / nyquist, axis=-1) <= limit
        assert np.array_equal(mask, data["quadrature_resolved_band"])
        integration_axes = tuple(range(weights.ndim))
        assert np.isclose(weights.sum(), 4 * np.pi, rtol=0., atol=2.e-13)
        measure = np.sum(mask * weights[..., None], axis=integration_axes) / (4 * np.pi)
        assert np.isclose(np.mean(measure), nominal["mean_measure_resolved_fraction"], rtol=1.e-13)
        weighted = intensity * weights[..., None]
        integrated = np.sum(np.where(mask, weighted, 0.), axis=integration_axes)
        assert np.allclose(integrated, nominal["integrated_W"]["resolved"], atol=0., rtol=1.e-13)
        backward = energy[..., 2] < 0.
        polar = np.rad2deg(np.arccos(np.clip(energy[..., 2], -1., 1.)))
    refined = np.asarray(refinement["3"]["resolved_W"])
    assert np.all(refined > 0.) and not np.any(mask & backward)
    peak_coverage = {mode: float(np.max(abs(np.asarray(peaks[mode]["wavevector_uvs_rad_m"])
                                            - meta["carrier"]) / nyquist))
                     for mode in ("O", "X")}
    assert max(peak_coverage.values()) < limit
    return {
        "carrier_difference_limits_uvs_rad_m": (nyquist * limit).tolist(),
        "relative_Nyquist_at_mode_peaks": peak_coverage,
        "resolved_solid_angle_fraction_OX": measure.tolist(),
        "min_polar_angle_of_excluded_quadrature_nodes_deg":
            [float(np.min(polar[..., mode][~mask[..., mode]])) for mode in (0, 1)],
        "max_polar_angle_of_included_quadrature_nodes_deg":
            [float(np.max(polar[..., mode][mask[..., mode]])) for mode in (0, 1)],
        "resolved_backward_nodes_OX": np.sum(mask & backward, axis=integration_axes).tolist(),
        "integrated_resolved_refined_OX_W": refined.tolist(),
        "relative_change_level2_level3": (abs(refined - integrated) / refined).tolist(),
        "O_peak_W_sr": peaks["O"]["power_W_sr"],
        "X_model_peak_W_sr": peaks["X"]["power_W_sr"],
        "O_peak_ENU_azimuth_elevation_deg":
            [peaks["O"]["azimuth_enu_deg"], peaks["O"]["elevation_enu_deg"]],
        "half_power_widths_deg": nominal["peak"]["half_power_widths_deg"],
        "local_equivalent_bistatic_peak_RCS_dBsm": nominal["local_peak_equivalent_bistatic_RCS_dBsm"],
        "X_to_O_resolved_integrated_power_dB": float(10 * np.log10(refined[1] / refined[0])),
    }


def main():
    start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("volume", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = ArchivedSource(args.volume)
    with np.load(args.volume) as a:
        meta = {key: a[key] for key in ("u", "v", "s", "origin_km", "basis", "freq_hz", "carrier")}
    axes = [meta[name] for name in "uvs"]
    assert source.shape == (len(axes[2]), len(axes[0]), len(axes[1]), 3)
    power = marginal_power(source)
    resolution = {}
    for axis, (name, grid, p) in enumerate(zip("uvs", axes, power)):
        step = grid[1] - grid[0]
        q = 2.0 * np.pi * fftfreq(len(grid), step)
        band = abs(q) / (np.pi / step)
        resolution[name] = {"native_spacing_m": float(step), "native_nyquist_rad_m": float(np.pi / step),
                            "sampled_rms_bandwidth_rad_m": float(np.sqrt(np.sum(p * q ** 2) / p.sum())),
                            "sampled_power_fraction_above":
                                {f"{alpha:g}_nyquist": float(p[band >= alpha].sum() / p.sum())
                                 for alpha in (0.25, 0.5, 0.75, 0.9)}}
    case = json.loads((args.volume.parents[2] / "rays/case.json").read_text(encoding="utf-8"))
    medium = RayEngine(case.get("environment", ENVIRONMENT), bubble=case["bubble"])
    with np.load(args.volume.with_name("fields.npz")) as a:
        center_e = a["on_center_EH"][..., :3]
    lines = [
        (0, (0., 0., 0.)), (0, (0., -800., -200.)), (0, (0., 800., 200.)),
        (1, (0., 0., 0.)), (1, (2000., 0., 0.)), (1, (-1000., 0., -200.)),
        (2, (0., 0., 0.)), (2, (2000., 0., 0.)), (2, (1000., 600., 0.)),
        (2, (-2000., -1000., 0.)), (2, (4000., -1000., 0.))]
    checks = []
    for axis, target in lines:
        index = [int(np.argmin(abs(x - q))) for x, q in zip(axes, target)]
        pos = np.array([x[i] for x, i in zip(axes, index)])
        s0 = center_e[:, index[1], :] if axis == 0 and pos[2] == 0.0 else (
            center_e[index[0], :, :] if axis == 1 and pos[2] == 0.0 else None)
        checks.append(analyse_line(pos, axis, axes, read_line(source, axis, index),
                                   medium, meta, s0))
    source.stream.close()
    report = dict(source_archive=args.volume.as_posix(), stored_shape_suv3=source.shape,
                  frequency_Hz=float(meta["freq_hz"]), carrier_rad_m=meta["carrier"].tolist(),
                  three_marginal_FFTs=resolution, lines=checks)
    angular = args.volume.parents[2] / "angular"
    if all((angular / name).is_file()
           for name in ("fine.npz", "fine.json", "fine_peaks.json", "fine_quadrature.json")):
        report["angular_archive_audit"] = angular_audit(angular, meta, axes)
    memory = psutil.Process().memory_info()
    report.update(elapsed_seconds=time.perf_counter() - start,
                  process_peak_working_set_MiB=getattr(memory, "peak_wset", memory.rss) / 2**20)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, band in resolution.items():
        print(name, band["sampled_power_fraction_above"]["0.9_nyquist"])
    for line in checks:
        fine = list(line["reconstructions"].values())[-1]["spline_k5"]
        print(line["axis"], line["fixed_coords_uvs_m"], fine["tail_power_fraction_in_limiting_radiating_band"],
              fine["coherent_alias_resampling_error_fraction"])


if __name__ == "__main__":
    main()
