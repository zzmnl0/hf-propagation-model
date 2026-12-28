"""Cache IRI-2016 electron density, temperatures and ion density profiles."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from shutil import copytree
import re
import subprocess

import numpy as np


EPOCH = datetime(2020, 6, 1, 12)
ENV_DIR = Path(__file__).resolve().parents[2] / "output2/ray_wave_oneway/mhz10_v1/env"


def _iri_data(installed: Path):
    """Use the task-local official IRI indices with the stock IRI coefficient files."""
    updates = {"apf107.dat": "iri_apf107_current.dat", "ig_rz.dat": "iri_ig_rz_current.dat"}
    if not all((ENV_DIR / name).is_file() for name in updates.values()):
        raise FileNotFoundError("Archive the official IRI daily and monthly indices in the env directory")
    target = ENV_DIR / "iri_data"
    copytree(installed / "data", target, dirs_exist_ok=True)
    daily = (ENV_DIR / updates["apf107.dat"]).read_bytes().splitlines()
    # Legacy IRI Fortran uses fixed buffers of 23,000 days and 806 monthly indices.
    # Reformat the historical range around the experiment without changing the values.
    if daily[0][:9] != b" 58  1  1" or daily[22999][:9] != b" 20 12 20":
        raise ValueError("unexpected date sequence in the official IRI daily data")
    (target / "index" / "apf107.dat").write_bytes(b"\n".join(daily[:23000]) + b"\n")
    monthly = re.split(r"\n\s*\n", (ENV_DIR / updates["ig_rz.dat"]).read_text(encoding="ascii").strip())
    header, dates, ig, rz = monthly
    start_month, start_year, _, _ = map(int, dates.strip(",").split(","))
    keep_month, keep_year = 12, 2021
    count = 3 - start_month + (keep_year - start_year) * 12 + keep_month
    if count > 806:
        raise ValueError("monthly data exceed legacy IRI Fortran capacity")

    def format_indices(series):
        values = [element.strip() for element in series.split(",") if element.strip()][:count]
        if len(values) != count or not all(np.isfinite(float(value)) for value in values):
            raise ValueError("incomplete monthly official IRI index record")
        return "\n".join(",".join(values[i:i + 12]) + "," for i in range(0, count, 12))

    new_header = f"{header}\n{start_month},{start_year},{keep_month},{keep_year},\n"
    (target / "index" / "ig_rz.dat").write_text(new_header + format_indices(ig) + "\n"
                                               + format_indices(rz) + "\n", encoding="ascii")
    return target


def collect(destination: Path, latitude: np.ndarray, longitude: np.ndarray,
            known: Path | None = None,
            segments: tuple[tuple[float, float, float], ...] = ((55., 505., .5),)) -> None:
    origin = find_spec("iri2016")
    if origin is None or origin.origin is None:
        raise RuntimeError("Install the IRI-2016 wrapper and coefficient data first")
    installed = Path(origin.origin).parent
    executable = ENV_DIR / "iri2016_driver.exe"
    if not executable.is_file():
        executable = installed / "iri2016_driver.exe"
    data = _iri_data(installed)
    params = (str(executable), str(EPOCH.year), str(EPOCH.month), str(EPOCH.day),
              str(EPOCH.hour), str(EPOCH.minute), str(EPOCH.second))
    pieces = []
    for i, (bottom, top, step) in enumerate(segments):
        count = round((top - bottom) / step) + 1
        samples = bottom + step * np.arange(count)
        if (not 1 < count <= 1000 or samples[-1] != top
                or (i > 0 and (pieces[-1][-1] not in samples or top <= pieces[-1][-1]))):
            raise ValueError("IRI altitude ranges must meet and contain no more than 1000 samples")
        pieces.append(samples)
    initial_index = [0] + [int(np.searchsorted(part, previous[-1])) + 1
                           for previous, part in zip(pieces[:-1], pieces[1:])]
    heights = np.concatenate([part[first:] for part, first in zip(pieces, initial_index)])
    corners = np.array(np.meshgrid(latitude, longitude, indexing="ij")).reshape(2, -1).T
    fields = np.empty((len(corners), len(heights), 11), dtype=float)
    model_parameters = np.empty((len(corners), 100), dtype=float)
    join_differences = np.zeros((len(corners), len(pieces) - 1))

    def profile(position):
        fields = []
        parameters = []
        join_ions = []
        for samples, first in zip(pieces, initial_index):
            arguments = (*params, *map(str, position), str(samples[0]), str(samples[-1]),
                         str(samples[1] - samples[0]), str(data))
            run = subprocess.run(arguments, capture_output=True, text=True, check=True, timeout=60,
                                 cwd=destination.parent)
            values = np.loadtxt(StringIO(run.stdout), max_rows=len(samples))
            if values.shape != (len(samples), 12) or not np.array_equal(values[:, 0], samples):
                raise ValueError(f"invalid IRI profile at {position} in the {samples[[0, -1]]} km segment")
            result = np.fromstring(run.stdout.splitlines()[-1], sep=" ")
            if (result.shape != (100,) or not np.all(np.isfinite(values))
                    or not np.all(np.isfinite(result)) or not np.all(values[samples == 100., 1] > 0.)
                    or result[50] != 2. or result[51] != 5.):
                raise ValueError(f"incomplete IRI output at {position}")
            if fields:
                outgoing = fields[-1][-1]
                incoming = values[first - 1, 1:]
                np.testing.assert_array_equal(outgoing[:4], incoming[:4],
                                           err_msg=f"IRI shared point at ({position}, {samples[0]} km)")
                relative_ions = float(np.max(np.abs(outgoing[4:] - incoming[4:]))
                                      / max(abs(outgoing[0]), 1.))
                join_ions.append(relative_ions)
            fields.append(values[first:, 1:])
            parameters.append(result)
        return np.concatenate(fields), parameters[0], join_ions

    missing = []
    if known is not None:
        with np.load(known, allow_pickle=False) as cache:
            assert np.array_equal(cache["height_km"], heights)
            c_lat, c_lon, c_fields, c_parameters = (
                cache[key] for key in ("lat_deg", "lon_deg", "fields", "model_parameters"))
        cached_lat = {value: i for i, value in enumerate(c_lat)}
        cached_lon = {value: j for j, value in enumerate(c_lon)}
        for i, (lat, lon) in enumerate(corners):
            if lat in cached_lat and lon in cached_lon:
                identity = cached_lat[lat], cached_lon[lon]
                fields[i], model_parameters[i] = c_fields[identity], c_parameters[identity]
            else:
                missing.append(i)
        del c_fields, c_parameters
    else:
        missing = np.arange(len(corners))
    with ThreadPoolExecutor(max_workers=3) as pool:
        for j, (column, metadata, differences) in enumerate(pool.map(profile, corners[missing])):
            fields[missing[j]], model_parameters[missing[j]] = column, metadata
            join_differences[missing[j]] = differences
            if j % 200 == 0:
                print(f"IRI-2016 {j + 1}/{len(missing)} new profiles", flush=True)
    staging = destination.with_suffix(".writing.npz")
    np.savez_compressed(staging, lat_deg=latitude, lon_deg=longitude, height_km=heights,
                        driver_altitude_segments_km=np.asarray(segments),
                        driver_join_ion_density_max_delta_over_ne=join_differences.max(axis=0),
                        fields=fields.reshape((len(latitude), len(longitude), len(heights), 11)),
                        model_parameters=model_parameters.reshape((len(latitude), len(longitude), 100)))
    staging.replace(destination)
    print(f"Saved {len(corners)} IRI profiles to {destination}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--extended", action="store_true", help="Also sample the wider angular propagation domain")
    args = cli.parse_args()
    ENV_DIR.mkdir(parents=True, exist_ok=True)
    baseline = ENV_DIR / "iri.npz"
    lat = np.arange(-2., 22.1, .5)
    lon = np.arange(-3., 3.1, .5)
    collect(baseline, lat, lon)
    if args.extended:
        collect(ENV_DIR / "iri_extended.npz", np.r_[np.arange(-15., -2.), lat, np.arange(23., 27.)],
                np.r_[np.arange(-15., -3.), lon, np.arange(4., 16.)], known=baseline)
