"""Physical motion and independent two-dimensional transform checks for S4t."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.ecef_dynamic_ground import OUT, _point  # noqa: E402
from ray_wave_oneway.ecef_dynamic_transform import direct_transform, products, transform  # noqa: E402
from ray_wave_oneway.ecef_wideband_ground import run_frequency, run_local_maxwell  # noqa: E402


def _z(value):
    return complex(*value)


def _relative(a, b):
    return float(abs(a-b)/max(abs(b), 1.e-300))


def main():
    with np.load(OUT/"series_32_32.npz", allow_pickle=False) as file:
        f, t = file["frequency_hz"].copy(), file["slow_time_s"].copy()
        bg, delta = file["H_bg"].copy(), file["DeltaH"].copy()
        tau = float(file["reference_delay_s"])
    assert np.array_equal(t, -20.+1.25*np.arange(32))
    assert np.max(abs(bg-bg[:, :1])) < 1.e-12
    with np.load(OUT/"joint_32_32_rectangular_rectangular.npz", allow_pickle=False) as d:
        mask = abs(d["doppler_hz"]) > 1.e-14
        assert np.max(abs(d["h_bg"][:, mask])) < 1.e-12
        assert np.max(abs(d["h_total"]-d["h_bg"]-d["h_delta"])) < 1.e-12
    for fw in ("rectangular", "hann"):
        for tw in ("rectangular", "hann"):
            result = products(f, t, bg, delta, tau, frequency_window=fw, time_window=tw)
            assert max(result[k] for k in ("parseval_error", "power_identity_error",
                                            "field_closure_error", "direct_dft_error")) < 1.e-10

    # Both signs use the real slow-time origin; the complex peak tests phase.
    sign_errors = []
    for delay_sign in (-1., 1.):
        for doppler_sign in (-1., 1.):
            true_delay, true_doppler = delay_sign*3./16_000., doppler_sign*4./40.
            signal = np.exp(1j*(.37+2.*np.pi*((f[:, None]-8_000_000.)*true_delay-
                                             true_doppler*t[None, :])))
            delay_axis, doppler_axis, field, _, _ = transform(f, t, signal, "rectangular", "rectangular", 0.)
            peak = np.unravel_index(np.argmax(abs(field)), field.shape)
            direct = direct_transform(f, t, signal, delay_axis, doppler_axis, "rectangular", "rectangular")
            assert abs(delay_axis[peak[0]]-true_delay) < 1.e-12
            assert abs(doppler_axis[peak[1]]-true_doppler) < 1.e-12
            sign_errors.append(max(abs(field[peak]-np.exp(.37j)),
                                   np.linalg.norm(field-direct)/np.linalg.norm(direct)))
    assert max(sign_errors) < 1.e-10

    reference = _point(8_000_000, 0., 51, 5)
    static_actual = run_frequency(8., grid=51, slices=5, write_result=False)
    static_local = run_local_maxwell(8., grid=51, slices=5, write_result=False)
    t0_error = max(_relative(_z(reference["actual"][key]), _z(static_actual[key]))
                   for key in ("H_bg", "DeltaH", "H_total"))
    t0_error = max(t0_error, _relative(_z(reference["local"]["DeltaH_local"]),
                                      _z(static_local["DeltaH_local"])))
    assert t0_error < 1.e-12

    stationary = [_point(8_000_000, u, 51, 5, scenario="stationary", velocity_m_s=0.)
                  for u in (-20., 0., 20.)]
    static_error = max(_relative(_z(p["actual"]["DeltaH"]), _z(reference["actual"]["DeltaH"]))
                       for p in stationary)
    assert static_error < 1.e-12
    for u in (-10., 10.):
        zero = _point(8_000_000, u, 51, 5, scenario="zero", strength=0.)
        assert zero["actual"]["window_max_abs_S_minus_S0"] == 0.
        assert _z(zero["actual"]["DeltaH"]) == 0.
        assert _z(zero["local"]["DeltaH_local"]) == 0.
    zprod = products(f, t, bg, np.zeros_like(delta), tau)
    assert np.all(zprod["h_delta"] == 0.) and np.all(zprod["P_delta"] == 0.)
    assert np.all(zprod["P_cross"] == 0.) and np.array_equal(zprod["h_bg"], zprod["h_total"])

    factor = 2.*np.exp(.7j)
    scaled = _point(8_000_000, 10., 51, 5, scenario="scaled", source_factor=factor)
    nominal = _point(8_000_000, 10., 51, 5)
    physical_scaling = max(_relative(_z(scaled["actual"][key]), factor*_z(nominal["actual"][key]))
                           for key in ("H_bg", "DeltaH", "H_total"))
    physical_scaling = max(physical_scaling,
                           _relative(_z(scaled["local"]["DeltaH_local"]),
                                     factor*_z(nominal["local"]["DeltaH_local"])))
    assert physical_scaling < 1.e-10
    base, transformed = (products(f, t, bg, delta, tau),
                         products(f, t, factor*bg, factor*delta, tau, source_power_W=4.))
    product_scaling = max(float(np.linalg.norm(transformed[k]-factor*base[k])/
                                max(np.linalg.norm(factor*base[k]), 1.e-300))
                          for k in ("h_bg", "h_delta", "h_total"))
    product_scaling = max(product_scaling, max(float(np.linalg.norm(transformed[k]-4.*base[k])/
                                                   max(np.linalg.norm(4.*base[k]), 1.e-300))
                                               for k in ("P_bg", "P_delta", "P_total", "P_cross")))
    assert product_scaling < 1.e-10

    reverse_errors = []
    for hz in (7_996_000, 8_000_000):
        for u in (-20., -10., 10., 20.):
            reverse = _point(hz, u, 51, 5, scenario="reverse", velocity_m_s=-60.)
            forward = _point(hz, -u, 51, 5)
            reverse_errors.append(_relative(_z(reverse["actual"]["DeltaH"]),
                                             _z(forward["actual"]["DeltaH"])))
            reverse_errors.append(_relative(_z(reverse["local"]["DeltaH_local"]),
                                             _z(forward["local"]["DeltaH_local"])))
    assert max(reverse_errors) < 1.e-10
    evidence = {"synthetic_sign_phase_and_dft_max_error": float(max(sign_errors)),
                "t0_same_grid_error": t0_error, "zero_velocity_error": static_error,
                "zero_screen_and_joint_product": "PASS",
                "physical_source_scale_relative": physical_scaling,
                "joint_source_scale_relative": product_scaling,
                "reverse_same_physical_positions_relative": max(reverse_errors)}
    (OUT/"verification_summary.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps(evidence, indent=2))
    print("PASS: S4t physical motion and joint DFT controls")


if __name__ == "__main__":
    main()
