"""Controls for the ground-to-RX S4y moving-body and spectral products."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.s4y_dynamic import OUT, FULL_OUT, point, _z  # noqa: E402
from ray_wave_oneway.ecef_dynamic_transform import direct_transform, products, transform  # noqa: E402


def relative(a, b):
    return float(abs(a-b)/max(abs(b), 1.e-300))


def main():
    static = json.loads((FULL_OUT/"case_smooth_g31_s40_src51.json").read_text(encoding="utf-8"))
    nominal = point("actual", 8_000_000, 0., grid=31, slices=40)
    match = max(relative(_z(nominal[key]), _z(static[other])) for key, other in
                (("H_bg", "H_bg"), ("DeltaH", "delta_H"), ("H_total", "H_total")))
    assert match < 1.e-12
    zero = point("actual", 8_000_000, 10., grid=31, slices=40, strength=0., cache=False)
    assert zero["max_abs_S_minus_S0"] < 1.e-12 and abs(_z(zero["DeltaH"])) < 1.e-12
    stationary = point("actual", 8_000_000, 10., grid=31, slices=40, velocity_m_s=0., cache=False)
    stationary_error = relative(_z(stationary["DeltaH"]), _z(nominal["DeltaH"]))
    assert stationary_error < 1.e-12
    forward = point("actual", 8_000_000, -10., grid=31, slices=40, cache=False)
    reverse = point("actual", 8_000_000, 10., grid=31, slices=40, velocity_m_s=-60., cache=False)
    reverse_error = relative(_z(reverse["DeltaH"]), _z(forward["DeltaH"]))
    assert reverse_error < 1.e-12
    factor = 2.*np.exp(.7j)
    scaled = point("actual", 8_000_000, -10., grid=31, slices=40,
                   source_factor=factor, cache=False)
    scale_error = max(relative(_z(scaled[k]), factor*_z(forward[k]))
                      for k in ("H_bg", "DeltaH", "H_total"))
    assert scale_error < 1.e-10
    pilot = json.loads((OUT/"pilot.json").read_text(encoding="utf-8"))
    assert pilot["heldout_pass"]
    summary = {"static_fullpath_t0_relative": match,
        "zero_body_max_abs_S_minus_S0": zero["max_abs_S_minus_S0"],
        "zero_body_DeltaH_abs": abs(_z(zero["DeltaH"])), "zero_velocity_relative": stationary_error,
        "reversed_velocity_same_position_relative": reverse_error,
        "source_factor_relative": scale_error,
        "independent_fullpath_holdout_pass": pilot["heldout_pass"]}
    series_path = OUT/"series_32_32.npz"
    if series_path.exists():
        with np.load(series_path, allow_pickle=False) as s:
            f, t, bg, delta = (s[key].copy() for key in ("frequency_hz", "slow_time_s", "H_bg", "DeltaH"))
            tau = float(s["reference_delay_s"])
            assert np.max(abs(bg-bg[:, :1])) < 1.e-12
        errors = []
        for sign_delay in (-1., 1.):
            for sign_doppler in (-1., 1.):
                expected_delay = tau+sign_delay*3./16_000.
                expected_doppler = sign_doppler*4./40.
                signal = np.exp(1j*(.37+2.*np.pi*((f[:, None]-8_000_000.)*expected_delay
                                                  -expected_doppler*t[None, :])))
                delay, doppler, spectrum, _, _ = transform(f, t, signal, "rectangular", "rectangular", tau)
                k = np.unravel_index(np.argmax(abs(spectrum)), spectrum.shape)
                direct = direct_transform(f, t, signal, delay, doppler, "rectangular", "rectangular")
                assert abs(delay[k[0]]-expected_delay) < 1.e-12
                assert abs(doppler[k[1]]-expected_doppler) < 1.e-12
                errors.append(max(abs(spectrum[k]-np.exp(.37j)),
                                  np.linalg.norm(spectrum-direct)/np.linalg.norm(direct)))
        joint = products(f, t, bg, delta, tau, frequency_window="hann", time_window="hann")
        assert max(errors) < 1.e-10
        assert max(joint[k] for k in ("parseval_error", "field_closure_error", "power_identity_error",
                                     "direct_dft_error")) < 1.e-10
        summary["synthetic_sign_phase_dft_max_error"] = float(max(errors))
        summary["joint_checks"] = {k: joint[k] for k in ("parseval_error", "field_closure_error",
                                            "power_identity_error", "direct_dft_error")}
    else:
        summary["joint_checks"] = "NOT_RUN: full 32x32 series not yet available"
    (OUT/"verification_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print("PASS: S4y full-path motion and available transform controls", flush=True)


if __name__ == "__main__":
    main()
