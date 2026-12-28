"""Generate 0.25 and 0.125 km sensitivity grids from directly sampled IRI-2016."""

from __future__ import annotations

from pathlib import Path
import json

import numpy as np

from .environment import synthesize
from .env_iri import ENV_DIR, collect


def validate(raw_path: Path, fine_grid: Path):
    """Check shared geophysical nodes and the IRI-derived fine-node input."""
    with np.load(raw_path, allow_pickle=False) as raw, np.load(ENV_DIR / "iri.npz", allow_pickle=False) as old_raw:
        fine_h, raw_index, baseline_index = np.intersect1d(raw["height_km"], old_raw["height_km"],
                                                            return_indices=True)
        coarse = old_raw["fields"][:, :, baseline_index, :]
        fine = raw["fields"][:, :, raw_index, :]
        np.testing.assert_array_equal(coarse[..., :4], fine[..., :4])
        np.testing.assert_array_equal(raw["lat_deg"], old_raw["lat_deg"])
        np.testing.assert_array_equal(raw["lon_deg"], old_raw["lon_deg"])
        iri_ion_difference = (np.max(np.abs(coarse[..., 4:] - fine[..., 4:]), axis=-1)
                              / np.maximum(np.abs(coarse[..., 0]), 1.))
        joined_ion_difference = raw["driver_join_ion_density_max_delta_over_ne"]
        maximum_ion_difference = float(iri_ion_difference.max())
        del coarse, fine
        with np.load(fine_grid, allow_pickle=False) as new:
            # Use raw IRI at points present in the fine grid and absent from the older samples.
            available = new["height_km"]
            idx = np.searchsorted(available, np.arange(68., 118.01, .5) + .125)
            idx = idx[available[idx] <= 118.]
            expected = raw["fields"][:, :, np.searchsorted(raw["height_km"], available[idx]), 0]
            np.testing.assert_array_equal(new["ne_de_m3"][:, :, idx], expected)
    with np.load(fine_grid, allow_pickle=False) as new, np.load(ENV_DIR / "grid.npz", allow_pickle=False) as old:
        _, ia, ib = np.intersect1d(old["height_km"], new["height_km"], return_indices=True)
        differences = {}
        scaled_differences = {}
        for field in ("ne_m3", "ne_de_m3", "nu_en_s", "nu_ei_s", "b_ecef_T"):
            left, right = old[field][:, :, ia], new[field][:, :, ib]
            if field in ("nu_en_s", "b_ecef_T"):
                np.testing.assert_allclose(left, right, rtol=5.e-9, atol=2.e-19)
            differences[field] = float(np.max(np.abs(left - right)))
            scaled_differences[field] = float(np.max(np.abs(left - right) / np.maximum(np.abs(left),
                                               1.e-12 if field == "b_ecef_T" else 1.)))
        assert np.all(np.isfinite(new["ne_m3"]))
    files = dict(raw=raw_path.name, grid=fine_grid.name)
    return dict(files=files, raw_common_altitude_nodes=len(fine_h),
                raw_common_electron_density_and_temperatures="exact",
                raw_common_max_ion_difference_over_electron_density=maximum_ion_difference,
                raw_shared_join_max_ion_difference_over_electron_density=joined_ion_difference.tolist(),
                grid_common_altitude_nodes=len(ia), grid_common_max_absolute_differences=differences,
                grid_common_max_scaled_differences=scaled_differences)


def main():
    with np.load(ENV_DIR / "iri.npz", allow_pickle=False) as previous:
        lat, lon = (previous[name] for name in ("lat_deg", "lon_deg"))
    for label, parts in (
        ("025", ((55., 260., .25), (260., 505., 1.))),
        ("0125", ((55., 170., .125), (145., 260., .125), (260., 505., 1.))),
    ):
        raw = ENV_DIR / f"iri_{label}.npz"
        grid = ENV_DIR / f"grid_{label}.npz"
        collect(raw, lat, lon, segments=parts)
        with np.load(raw, allow_pickle=False) as values:
            heights = np.r_[np.arange(-2., 55.), values["height_km"]]
        metadata = synthesize(raw, grid, output_height_km=heights)
        verified = validate(raw, grid)
        metadata["grid_refinement_validation"] = verified
        grid.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(f"Refined grid {label} ready at {grid}", flush=True)


if __name__ == "__main__":
    main()
