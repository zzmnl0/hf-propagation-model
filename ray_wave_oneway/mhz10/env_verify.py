"""Validate the environment grid and export profiles for plotting."""

from __future__ import annotations

import json

import numpy as np
from scipy.constants import elementary_charge, k
from scipy.interpolate import PchipInterpolator

from .environment import (NE_PEAK_M3, PLASMA_COEFFICIENT, chapman_density,
                          electron_ion_collision, electron_neutral_collision, igrf_ecef_T)
from .env_iri import ENV_DIR


def main():
    medium = np.load(ENV_DIR / "grid.npz", allow_pickle=False)
    iri = np.load(ENV_DIR / "iri.npz", allow_pickle=False)
    h, lat, lon = (medium[name] for name in ("height_km", "lat_deg", "lon_deg"))
    ne, de, f2 = (medium[name] for name in ("ne_m3", "ne_de_m3", "ne_chapman_m3"))
    nu, nu_en, nu_ei = (medium[name] for name in ("nu_s", "nu_en_s", "nu_ei_s"))
    te, ti = (medium[name] for name in ("te_K", "ti_K"))
    b = medium["b_ecef_T"]
    raw, oarr, raw_h = (iri[name] for name in ("fields", "model_parameters", "height_km"))
    assert np.all(oarr[..., 50] == 2.) and np.all(oarr[..., 51] == 5.)
    assert all(np.all(np.diff(axis) > 0.) for axis in (lat, lon, h))
    assert all(np.all(np.isfinite(field)) for field in (ne, de, f2, nu, nu_en, nu_ei, te, ti, b))
    assert np.all(ne[..., h <= 65.] == 0.) and np.all(de[..., h >= 250.] == 0.)
    base_band = (h >= 68.) & (h <= 118.)
    np.testing.assert_array_equal(de[..., base_band], raw[..., np.searchsorted(raw_h, h[base_band]), 0])
    np.testing.assert_allclose(np.sqrt(PLASMA_COEFFICIENT * NE_PEAK_M3), 9.5e6, rtol=2.e-15)
    np.testing.assert_array_equal(nu_en + nu_ei, nu)
    assert np.all(nu_ei[..., h <= 65.] == 0.)
    np.testing.assert_array_equal(electron_neutral_collision(medium["neutral_density_m3"], te), nu_en)
    ln = medium["coulomb_log"]
    # The standard eV expression gives this rounded coefficient in SI density units.
    nu_ei_eV = 2.9063e-12 * ne * ln / (k * te / elementary_charge) ** 1.5
    np.testing.assert_allclose(nu_ei, nu_ei_eV, rtol=2.e-5, atol=1.e-16)
    source_column = (int(np.searchsorted(lat, 0.)), int(np.searchsorted(lon, 0.)))
    perturbed_density = 1.05 * ne[source_column]
    expected_nu_ei, _ = electron_ion_collision(perturbed_density, te[source_column], ti[source_column])
    ion_mask = ne[source_column] > 0.
    coulomb_original = ln[source_column][ion_mask]
    scaling = 1.05 * np.log1p(np.expm1(2. * coulomb_original) / 1.05) / (2. * coulomb_original)
    np.testing.assert_allclose(expected_nu_ei[ion_mask], nu_ei[source_column][ion_mask] * scaling,
                               rtol=2.e-14)

    profile_h = (65., 68., 75., 80., 90., 100., 110., 150., 180., 220., 230., 250., 300., 505.)
    index = np.searchsorted(h, profile_h)
    names = ("altitude_km", "latitude_deg", "longitude_deg", "ne_m3", "ne_de_m3", "ne_f2_m3",
             "nu_en_s", "nu_ei_s", "neutrals_temperature_K", "te_K", "ti_K",
             "b_ecef_x_T", "b_ecef_y_T", "b_ecef_z_T")
    tn = medium["tn_K"]
    profiles = np.concatenate([
        np.column_stack((h[index], np.full(len(index), lat[i]), np.full(len(index), lon[j]),
                         ne[i, j, index], de[i, j, index], f2[i, j, index],
                         nu_en[i, j, index], nu_ei[i, j, index], tn[i, j, index],
                         te[i, j, index], ti[i, j, index], b[i, j, index]))
        for i in np.searchsorted(lat, [0., 5., 10., 15.]) for j in [source_column[1]]
    ], axis=0)
    np.savetxt(ENV_DIR / "profiles.csv", profiles, delimiter=",", header=",".join(names), comments="")
    off_nodes = np.array([[.17, .21, 70.79], [4.15, -.21, 110.29], [7.37, .21, 230.25],
                          [11.81, -.18, 115.84], [20.25, .83, 430.75]])

    def local_cubic(pos):
        ordered = tuple(np.arange(np.searchsorted(axis, query) - 2,
                                  np.searchsorted(axis, query) + 2)
                        for axis, query in zip((lat, lon, h), pos))
        box = b[np.ix_(*ordered)]
        for axis, indices, query in zip((lat, lon, h), ordered, pos):
            box = PchipInterpolator(axis[indices], box, axis=0)(query)
        return box

    interpolated_b = np.array([local_cubic(p) for p in off_nodes])
    direct_b = igrf_ecef_T(*off_nodes.T)
    b_delta_nT = np.linalg.norm(interpolated_b - direct_b, axis=1) * 1.e9
    assert np.max(b_delta_nT) < .5, b_delta_nT
    w = 2 * np.pi * 10.e6
    omega_p2_over_w2 = PLASMA_COEFFICIENT * ne[source_column] / 1.e14
    n0 = np.sqrt(1. - omega_p2_over_w2)
    n = np.sqrt(1. - omega_p2_over_w2 / (1. + 1.j * nu[source_column] / w))
    metrics = dict(
        status="PASS", d_to_e_original_iri_unchanged_km=[68., 118.],
        chapman_peak_ne_m3=float(chapman_density(300.)),
        ecef_b_sample_delta_nT=b_delta_nT.tolist(),
        sample_b_xyz_uT=(b[source_column][h == 0.][0] * 1.e6).tolist(),
        nu_over_omega_peak_where_ne_ge_1e7=float(np.max(nu[ne >= 1.e7]) / w),
        n_real_collision_diagnostic_max_abs_delta_at_tx=float(np.max(np.abs(n.real - n0))),
        n_real_collision_diagnostic_uses="isotropic local reference with collisional and lossless roots",
    )
    (ENV_DIR / "env_verification.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
