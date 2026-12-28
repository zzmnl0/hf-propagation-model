"""Matched WGS84 IRI-2016/Chapman, NRLMSIS 2.0 and IGRF-14 for the 10 MHz case."""

from __future__ import annotations

import argparse
from datetime import timedelta
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sys

import numpy as np
from scipy.constants import elementary_charge, epsilon_0, hbar, k, m_e
from scipy.interpolate import RegularGridInterpolator

from .env_iri import ENV_DIR, EPOCH


F2_CRITICAL_MHZ = 9.5
F2_PEAK_KM = 300.
F2_SCALE_KM = 30.
PLASMA_COEFFICIENT = elementary_charge ** 2 / (4. * np.pi ** 2 * epsilon_0 * m_e)
NE_PEAK_M3 = (F2_CRITICAL_MHZ * 1.e6) ** 2 / PLASMA_COEFFICIENT
# IRI driver writes O+, H+, He+, O2+, NO+, cluster ions and N+.
ION_SPECIES = ("O+", "H+", "He+", "O2+", "NO+", "cluster+", "N+")
NEUTRAL_SPECIES = ("N2", "O2", "O", "HE", "H")
GFZ_URL = "https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt"


def chapman_density(height_km):
    """Original F2 profile retained exactly outside the patch for the low layers."""
    u = (np.asarray(height_km, dtype=float) - F2_PEAK_KM) / F2_SCALE_KM
    return NE_PEAK_M3 * np.exp(.5 * (1. - u - np.exp(-u)))


def _transition(height_km, lower, upper):
    fraction = np.clip((height_km - lower) / (upper - lower), 0., 1.)
    return fraction ** 3 * (10. - 15. * fraction + 6. * fraction ** 2)


def atmosphere_indices(path: Path = ENV_DIR / "gfz_kp_ap_f107.txt"):
    """Obtain F10.7obs and the storm-time ap history from the archived GFZ rows."""
    records = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line and not line.startswith("#") and line.strip():
                fields = line.split()
                day = EPOCH.date().replace(year=int(fields[0]), month=int(fields[1]), day=int(fields[2]))
                records[day] = (float(fields[25]), float(fields[23]), np.array(fields[15:23], dtype=float),
                                int(fields[27]))
    day = EPOCH.date()
    flux_rows = [records[day + timedelta(days=j)] for j in range(-40, 41)]
    f107_prev, ap_all = records[day - timedelta(days=1)][0], records[day][1]
    f107_centered = float(np.mean([row[0] for row in flux_rows]))

    def bin_ap(hours_ago):
        time = EPOCH - timedelta(hours=hours_ago)
        return float(records[time.date()][2][time.hour // 3])

    ap = [ap_all] + [bin_ap(3 * j) for j in range(4)]
    ap.extend(float(np.mean([bin_ap(3 * j) for j in range(start, start + 8)]))
              for start in (4, 12))
    expected = np.array([f107_prev, f107_centered, *ap])
    if (not np.all(np.isfinite(expected)) or np.any(expected < 0.)
            or any(row[0] < 0. or row[3] != 2 for row in flux_rows)):
        raise ValueError("incomplete or provisional MSIS forcing")
    return dict(f107_observed_previous_day_sfu=f107_prev,
                f107_observed_centered_81day_sfu=f107_centered,
                ap_history=ap, ap_mode="storm-time", source=GFZ_URL)


def neutral_atmosphere(latitude, longitude, altitude, geo_indices):
    deps = ENV_DIR / "deps"
    if deps.is_dir() and str(deps) not in sys.path:
        sys.path.insert(0, str(deps))
    from pymsis import Variable, calculate

    # The integrator can step slightly below the ground event before locating it.
    values = calculate([EPOCH], longitude, latitude, np.maximum(altitude, 0.),
                       f107s=[geo_indices["f107_observed_previous_day_sfu"]],
                       f107as=[geo_indices["f107_observed_centered_81day_sfu"]],
                       aps=[geo_indices["ap_history"]], geomagnetic_activity=-1., version="2.0")
    output = np.asarray(values[0].swapaxes(0, 1), dtype=float)
    neutral = output[..., [Variable[name] for name in NEUTRAL_SPECIES]]
    temperature = output[..., Variable.TEMPERATURE]
    # NRLMSIS returns NaN for a species below its modelled altitude range.
    unavailable = ~np.isfinite(neutral)
    if np.any(unavailable[..., :2]) or not np.all(temperature > 0.):
        raise ValueError("NRLMSIS has insufficient neutral profiles")
    return np.where(unavailable, 0., neutral), temperature, int(np.count_nonzero(unavailable))


def electron_neutral_collision(neutral_m3, electron_temperature_K):
    """Schunk–Nagy electron-neutral transport rates for N2, O2, O, He and H."""
    density_cm3 = np.asarray(neutral_m3) * 1.e-6
    temperature = np.asarray(electron_temperature_K)
    root_t = np.sqrt(temperature)
    cross_factors = np.stack([
        2.33e-11 * (1. - 1.21e-4 * temperature) * temperature,
        1.82e-10 * (1. + .036 * root_t) * root_t,
        8.90e-11 * (1. + 5.70e-4 * temperature) * root_t,
        4.60e-10 * root_t,
        4.50e-9 * (1. - 1.35e-4 * temperature) * root_t,
    ], axis=-1)
    if np.any(cross_factors < 0.):
        raise ValueError("temperature outside the electron-neutral rate parameterization")
    return np.sum(density_cm3 * cross_factors, axis=-1)


def electron_ion_collision(ne_m3, electron_temperature_K, ion_temperature_K):
    """Singly charged IRI ions in a weakly coupled Maxwellian plasma."""
    ne, te, ti = np.broadcast_arrays(ne_m3, electron_temperature_K, ion_temperature_K)
    potential = elementary_charge ** 2 / (4. * np.pi * epsilon_0)
    temperature_energy = k * te
    closest = np.maximum(potential / temperature_energy, hbar / np.sqrt(m_e * temperature_energy))
    inverse_debye2 = elementary_charge ** 2 / (epsilon_0 * k) * ne * (1. / te + 1. / ti)
    logarithm = np.zeros(ne.shape)
    plasma = ne > 0.
    logarithm[plasma] = .5 * np.log1p(1. / (inverse_debye2[plasma] * closest[plasma] ** 2))
    constant = 4. * np.sqrt(2. * np.pi) / 3. * potential ** 2 / np.sqrt(m_e)
    return constant * ne * logarithm / temperature_energy ** 1.5, logarithm


def _patch_profile(iri_fields, height_km, msis_tn_K):
    """Preserve D/E and remove the native F2 contribution before adding Chapman F2."""
    h = height_km[None, None, :]
    iri_ne = np.maximum(iri_fields[..., 0], 0.)
    first_valid = np.any(iri_fields[..., 0] >= 0., axis=-1)
    first_km = np.where(first_valid, np.take(height_km, np.argmax(iri_fields[..., 0] >= 0., axis=-1)), np.nan)
    if not np.all(first_valid) or np.any(first_km < 55.) or np.any(first_km > 85.):
        raise ValueError("unsupported IRI-2016 daytime D-region lower boundary")
    low_ramp = _transition(h, first_km[..., None], first_km[..., None] + 3.)
    ions = np.maximum(iri_fields[..., 4:], 0.)
    molecular = np.sum(ions[..., [ION_SPECIES.index("O2+"), ION_SPECIES.index("NO+"),
                                  ION_SPECIES.index("cluster+")]], axis=-1)
    shoulder = _transition(h, 118., 155.)
    de = low_ramp * ((1. - shoulder) * iri_ne + shoulder * molecular)
    de *= (1. - _transition(h, 220., 250.))
    f2 = np.broadcast_to(chapman_density(height_km), de.shape)
    ne = de + f2
    # At the lower end the air temperature is the thermal equilibrium limit.
    temp_ramp = _transition(h, 55., 70.)
    ti = np.where(iri_fields[..., 2] > 0., iri_fields[..., 2], msis_tn_K)
    te = np.where(iri_fields[..., 3] > 0., iri_fields[..., 3], msis_tn_K)
    te = temp_ramp * te + (1. - temp_ramp) * msis_tn_K
    ti = temp_ramp * ti + (1. - temp_ramp) * msis_tn_K
    sum_ions = np.sum(ions, axis=-1)
    fraction = np.divide(ions, sum_ions[..., None], where=(sum_ions > 0.)[..., None],
                         out=np.zeros_like(ions))
    # IRI ion composition starts at 75–80 km. The lower supported D region is molecular.
    fraction[..., ION_SPECIES.index("NO+")] += sum_ions == 0.
    return ne, de, f2, te, ti, fraction, first_km


def igrf_ecef_T(latitude_deg, longitude_deg, height_km):
    """Direct ppigrf synthesis in small batches and ENU-to-ECEF SI conversion."""
    from ppigrf import igrf
    from ppigrf.ppigrf import shc_fn_igrf14

    axes = np.broadcast_arrays(latitude_deg, longitude_deg, height_km)
    lat, lon, h = (array.ravel() for array in axes)
    result = np.empty((len(lat), 3))
    for start in range(0, len(lat), 4096):
        block = slice(start, start + 4096)
        eb, nb, ub = (value.ravel() for value in igrf(lon[block], lat[block], h[block], EPOCH,
                                                     coeff_fn=shc_fn_igrf14))
        sin_phi, cos_phi = np.sin(np.radians(lat[block])), np.cos(np.radians(lat[block]))
        sin_lon, cos_lon = np.sin(np.radians(lon[block])), np.cos(np.radians(lon[block]))
        horizontal = -nb * sin_phi + ub * cos_phi
        result[block, 0] = (horizontal * cos_lon - eb * sin_lon) * 1.e-9
        result[block, 1] = (horizontal * sin_lon + eb * cos_lon) * 1.e-9
        result[block, 2] = (nb * cos_phi + ub * sin_phi) * 1.e-9
    return result.reshape((*axes[0].shape, 3))


def synthesize(iri_path: Path, destination: Path, low_step_km=.5, *, output_height_km=None):
    """Build the common grid consumed by ray, interface and wave modules."""
    with np.load(iri_path, allow_pickle=False) as iri:
        latitude, longitude, source_h = (iri[key] for key in ("lat_deg", "lon_deg", "height_km"))
        output_h = (np.unique(np.r_[np.arange(-2., 55.), np.arange(55., 150., low_step_km),
                                    np.arange(150., 506.)])
                    if output_height_km is None else np.asarray(output_height_km, dtype=float))
        low = np.searchsorted(source_h, output_h)
        if np.any(low >= len(source_h)) or not np.array_equal(source_h[low], np.maximum(output_h, source_h[0])):
            raise ValueError("propagation grid requests a height not directly sampled by IRI")
        raw = iri["fields"][:, :, low, :]
        raw[..., output_h < source_h[0], :] = -1.
        iri_inputs = iri["model_parameters"][..., [40, 45, 50, 51]]
        driver_ranges = (iri["driver_altitude_segments_km"].tolist()
                         if "driver_altitude_segments_km" in iri else [[55., 505., .5]])
    indices = atmosphere_indices()
    neutral, neutral_t, unsupported_neutrals = neutral_atmosphere(latitude, longitude, output_h, indices)
    ne, de, f2, te, ti, fractions, first_h = _patch_profile(raw, output_h, neutral_t)
    nu_en = electron_neutral_collision(neutral, te)
    nu_ei, coulomb_log = electron_ion_collision(ne, te, ti)
    b = igrf_ecef_T(latitude[:, None, None], longitude[None, :, None], output_h[None, None, :])
    assert np.all(ne >= 0.) and np.all(nu_en > 0.) and np.all(nu_ei >= 0.)
    assert np.allclose(fractions.sum(axis=-1), 1., rtol=0., atol=5.e-15)
    assert np.max(np.abs(ne[..., output_h >= 250.] - f2[..., output_h >= 250.])) == 0.
    assert np.all(b.shape == (*ne.shape, 3)) and np.all(np.isfinite(b))
    receivers = np.array([[.25, .25, 70.75], [4.25, -.25, 110.25], [7.25, .25, 230.25],
                          [11.75, -.25, 115.75], [20.25, .75, 430.75]])
    direct_b = igrf_ecef_T(*receivers.T)
    sampled_b = RegularGridInterpolator((latitude, longitude, output_h), b)(receivers)
    err_nT = np.linalg.norm(sampled_b - direct_b, axis=-1) * 1.e9
    b_scale = np.linalg.norm(b, axis=-1) * 1.e6
    assert np.max(err_nT) < 15., err_nT

    staging = destination.with_suffix(".writing.npz")
    np.savez_compressed(staging, lat_deg=latitude, lon_deg=longitude, height_km=output_h,
                        ne_m3=ne, ne_de_m3=de, ne_chapman_m3=f2, b_ecef_T=b,
                        nu_s=nu_en + nu_ei, nu_en_s=nu_en, nu_ei_s=nu_ei, coulomb_log=coulomb_log,
                        te_K=te, ti_K=ti, tn_K=neutral_t,
                        neutral_density_m3=neutral, ion_fraction=fractions)
    staging.replace(destination)

    packages = {}
    for package in ("iri2016", "ppigrf", "pymsis", "numpy", "scipy"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            pass
    meta = dict(
        utc=EPOCH.isoformat() + "Z", coordinates="WGS84 geodetic axes, ECEF magnetic vectors",
        de_density="IRI-2016 (IRI-1990 D region flag) plus derived molecular-ion upper E shoulder",
        de_upper_mix_km=[118., 155.], de_fade_km=[220., 250.],
        lower_ramp_from_iri_validity_km=3., first_iri_ne_km=[float(first_h.min()), float(first_h.max())],
        fof2_MHz=F2_CRITICAL_MHZ, hmf2_km=F2_PEAK_KM, f2_scale_km=F2_SCALE_KM,
        peak_ne_m3=NE_PEAK_M3, plasma_coefficient_Hz2_m3=PLASMA_COEFFICIENT,
        magnetic_model="IGRF-14", magnetic_units="T", magnetic_range_uT=[float(b_scale.min()), float(b_scale.max())],
        direct_igrf_check_llh=receivers.tolist(), trilinear_igrf_error_nT=err_nT.tolist(),
        iri_oarr_fields=["41 F10.7", "46 81-day F10.7", "51 ap 3-hour", "52 Ap daily"],
        iri_oarr_raw_ranges={str(i): [float(iri_inputs[..., j].min()), float(iri_inputs[..., j].max())]
                             for j, i in enumerate((41, 46, 51, 52))},
        neutral_model="NRLMSIS 2.0", neutral_species=NEUTRAL_SPECIES, ion_species=ION_SPECIES,
        below_ground_msis="0 km extension for event interpolation, electron density negligible",
        unsupported_msis_neutral_species_points_as_zero=unsupported_neutrals,
        indices=indices, grid_shape=list(ne.shape),
        files=dict(raw_iri=iri_path.name, forcing_gfz="gfz_kp_ap_f107.txt", propagation_grid=destination.name,
                   iri_daily_f107_ap="iri_apf107_current.dat", iri_monthly_ig_rz="iri_ig_rz_current.dat"),
        iri_indices_source="https://irimodel.org/indices/",
        iri_driver_altitude_segments_km=driver_ranges,
        packages=packages,
    )
    destination.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--extended", action="store_true")
    cli.add_argument("--coarse", action="store_true", help="Sample the original profiles at 1 km in D/E")
    args = cli.parse_args()
    stem = "extended" if args.extended else ""
    iri_path = ENV_DIR / (f"iri_{stem}.npz" if stem else "iri.npz")
    grid_name = "grid" + (f"_{stem}" if stem else "") + ("_coarse" if args.coarse else "")
    summary = synthesize(iri_path, ENV_DIR / (grid_name + ".npz"), 1. if args.coarse else .5)
    print(json.dumps(summary, indent=2), flush=True)
