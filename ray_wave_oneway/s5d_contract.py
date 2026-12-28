"""Readable physical contracts for the S5d X-mode full-path caches."""
from dataclasses import asdict
import json

import numpy as np

from .full_path_validation import PH_C, PH_G


def _provider_contract(provider):
    name = type(provider).__name__
    if name == "ChapmanGeocentricNeProvider3D":
        return {"type": name, **{k: getattr(provider, k) for k in
                ("earth_radius_km", "foF2_MHz", "hmF2_km", "ymF2_km", "peak_Ne_m3")}}
    if name == "GeocentricParameterizedIonosphere3DProvider":
        return {"type": name, **{k: getattr(provider, k) for k in
                ("tx_lat_deg", "tx_lon_deg", "link_bearing_deg", "earth_radius_km", "geomag", "seed")},
                "components": [{"type": type(c).__name__, "params": c.params,
                                "geomag": c.geomag, "seed": c.seed} for c in provider.components],
                "background": _provider_contract(provider.background)}
    raise ValueError(f"unsupported provider contract: {name}")


def ray_contract(background, case, model, frozen, source, aperture):
    """Return explicit values governing ray tracing and the fixed source/RX."""
    # These two settings are implicit in the v1 schema used by existing S5d
    # rays. Reject changes until a new schema records them explicitly; never
    # treat an unrecorded numerical variation as a matching cached trajectory.
    if (model.near_cutoff_n2 != .02 or tuple(model.spatial_fd_scales) != (.5, 1., 2.)):
        raise ValueError("unsupported v1 ray numerics: near_cutoff_n2 or spatial_fd_scales changed")
    body, rx = frozen["body"], frozen["rx"]
    return {"schema": "s5d-x-ray-v1", "background": background,
            "case": asdict(case), "provider": _provider_contract(model.provider),
            "model": {"branch": model.wave_mode, "frequency_mhz": model.freq_MHz,
                      "coordinate_model": model.coordinate_model, "earth_radius_km": model.earth_radius_km,
                      "collision_s": model.collision_s, "plasma_coefficient_si": PH_C,
                      "gyro_mhz_per_t": PH_G,
                      "B_ecef_T": model.geomagnetic_provider.b_ecef_T.tolist(),
                      "integration_profile": model.integration_profile,
                      "spatial_fd_base_km": model.spatial_fd_base_km,
                      "spatial_fd_stability_rtol": model.spatial_fd_stability_rtol,
                      "spatial_fd_stability_atol_n2_per_km": model.spatial_fd_stability_atol_n2_per_km},
            "source": {"origin_ecef_km": source.origin_ecef_km.tolist(),
                       "basis_ecef": source.basis_ecef.tolist(),
                       "tangent_rad_m": aperture["source_tangent_rad_m"].tolist(),
                       "neighbor_m": 30., "momentum_step_rad_m": 2.e-5},
            "rx": {"center_ecef_km": rx["center_ecef_km"].tolist(),
                   "basis_ecef": rx["basis_ecef"].tolist()},
            "body": {k: np.asarray(v).tolist() for k, v in body.items()},
            "ray_numerics": {"max_step_km": .5, "max_path_km": 1000., "direction": 1}}


def contract_json(contract):
    return json.dumps(contract, sort_keys=True, separators=(",", ":"), allow_nan=False)


def beam_contract(ray_spec, source, rx, source_grid, max_spacing_m):
    def complex_parts(value):
        array = np.asarray(value, dtype=complex)
        return {"real": array.real.tolist(), "imag": array.imag.tolist()}
    return {"schema": "s5d-x-beam-v1", "ray": ray_spec,
            "source_case": asdict(source.case),
            "source_hessian": complex_parts(source.initial_complex_hessian_rad_m2),
            "source_linear": complex_parts(source.initial_linear_rad_m),
            "source_polarization": complex_parts(source.polarization),
            "rx_template_ecef": complex_parts(rx["template_ecef"]),
            "rx_carrier_tangent_rad_m": rx["carrier_tangent_rad_m"].tolist(),
            "rx_radius_m": float(rx["radius_m"]),
            "source_grid": int(source_grid), "max_spacing_m": float(max_spacing_m)}


def window_contract(beam_spec, reference_provider, *, grid, slices, source_grid,
                    strength, span_sigma, extent_factor, with_split):
    return {"schema": "s5d-x-window-v1", "beam": beam_spec,
            "increment_reference_provider": _provider_contract(reference_provider),
            "grid": int(grid), "slices": int(slices), "source_grid": int(source_grid),
            "strength": float(strength), "span_sigma": float(span_sigma),
            "extent_factor": float(extent_factor), "with_split": bool(with_split),
            "sigma_s_m": 200., "parallel_radius_m": 4000., "perpendicular_radius_m": 1200.}


def check_contract(saved_json, expected, *, context):
    if json.loads(str(saved_json)) != json.loads(contract_json(expected)):
        raise ValueError(f"{context}: physical medium/source/RX contract mismatch")


def check_saved_contract(saved, key, expected, *, background, context, allow_legacy_smooth=False):
    """New data always match explicitly; legacy smooth needs an opt-in replay."""
    if ("legacy_smooth_replay" in saved and bool(saved["legacy_smooth_replay"])
            and not (background == "smooth" and allow_legacy_smooth)):
        raise ValueError(f"{context}: derived from unverified legacy smooth data; explicit opt-in required")
    if key not in saved:
        if background == "smooth" and allow_legacy_smooth:
            return
        raise ValueError(f"{context}: no physical contract; legacy smooth replay requires explicit opt-in")
    value = saved[key]
    check_contract(contract_json(value) if isinstance(value, dict) else value, expected, context=context)
