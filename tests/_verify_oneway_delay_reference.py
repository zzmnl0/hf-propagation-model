"""Long-path reference-delay controls for one-way observables."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.observables import phase_delay_s, power_delay


OUT = (Path(__file__).resolve().parents[1] / "output2" / "ray_wave_oneway" /
       "s4" / "reflection" / "delay_reference.json")


def main():
    metrics = {}

    def check(name, actual, expected, tolerance):
        error = abs(float(actual) - float(expected))
        metrics[name] = {"actual": float(actual), "expected": float(expected),
                         "absolute_error": error, "tolerance": float(tolerance),
                         "pass": bool(np.isfinite(error) and error <= tolerance)}

    center = 10e6
    for reference in (1e-3, 5e-3):
        for residual in (-1e-6, 0., 1e-6):
            delay = reference + residual
            for half_step in (1000., 2000.):
                plus = np.exp(2j * np.pi * (center + half_step) * delay)
                minus = np.exp(2j * np.pi * (center - half_step) * delay)
                raw = phase_delay_s(plus, minus, half_step)
                old = float(np.angle(plus * np.conj(minus)) / (4 * np.pi * half_step))
                assert raw == old
                assert abs(raw - delay) > .0005
                recovered = phase_delay_s(plus, minus, half_step, reference_delay_s=reference)
                name = f"delay_ref_{reference:g}_residual_{residual:g}_step_{half_step:g}"
                check(name, recovered, delay, 1e-13)
    metrics["default_phase_delay_legacy_exact"] = {"pass": True}

    reference = 5e-3
    step = 1000.
    half_window = 1 / (4 * step)
    for residual in (-.996 * half_window, .996 * half_window,
                     -1.004 * half_window, 1.004 * half_window):
        delay = reference + residual
        plus = np.exp(2j * np.pi * (center + step) * delay)
        minus = np.exp(2j * np.pi * (center - step) * delay)
        actual = phase_delay_s(plus, minus, step, reference_delay_s=reference)
        wrapped = (residual + half_window) % (2 * half_window) - half_window
        check(f"unambiguous_residual_{residual:g}", actual, reference + wrapped, 1e-13)

    physical_delay = reference + 2e-6
    cubic = 2 * np.pi * 4e-13
    errors = []
    for half_step in (1000., 500.):
        def response(frequency):
            return np.exp(1j * (2 * np.pi * frequency * physical_delay
                                + cubic * (frequency - center)**3))
        actual = phase_delay_s(response(center + half_step), response(center - half_step),
                               half_step, reference_delay_s=reference)
        expected = physical_delay + cubic * half_step**2 / (2 * np.pi)
        check(f"dispersive_step_{half_step:g}", actual, expected, 1e-13)
        errors.append(abs(actual - physical_delay))
    check("finite_difference_error_ratio", errors[0] / errors[1], 4., 1e-6)

    frequencies = center + np.arange(64) * 1000.
    bin_width = 1 / (len(frequencies) * (frequencies[1] - frequencies[0]))
    delay = reference + 3 * bin_width
    response = np.exp(2j * np.pi * frequencies * delay)
    axis, power = power_delay(frequencies, response, reference_delay_s=reference)
    raw_axis, raw_power = power_delay(frequencies, response)
    expected_axis = np.fft.fftshift(np.fft.fftfreq(len(frequencies), d=1000.))
    expected_power = np.abs(np.fft.fftshift(np.fft.fft(response, norm="ortho"))
                            / np.sqrt(len(frequencies)))**2
    assert np.array_equal(raw_axis, expected_axis)
    assert np.array_equal(raw_power, expected_power)
    metrics["default_power_delay_legacy_exact"] = {"pass": True}
    check("power_delay_recovered_peak_s", axis[np.argmax(power)], delay, 1e-14)
    check("power_delay_raw_aliased_peak_s", raw_axis[np.argmax(raw_power)], 3 * bin_width, 1e-14)
    check("power_delay_normalization", np.sum(power), 1., 1e-12)
    check("power_delay_reference_bin_offset_s", axis[0] - raw_axis[0], reference, 1e-14)

    bad_calls = [
        lambda: phase_delay_s(np.nan + 0j, 1., step),
        lambda: phase_delay_s(1., np.inf + 0j, step),
        lambda: phase_delay_s(1., 1., np.nan),
        lambda: phase_delay_s(1., 1., np.inf),
        lambda: phase_delay_s(1., 1., step, reference_delay_s=np.nan),
        lambda: phase_delay_s(1., 1., step, reference_delay_s=np.inf),
        lambda: phase_delay_s(1., 1., step, reference_delay_s=1. + 0j),
        lambda: power_delay(frequencies, response, reference_delay_s=np.nan),
        lambda: power_delay(frequencies, response, reference_delay_s=np.inf),
        lambda: power_delay(frequencies, response, reference_delay_s=1. + 0j),
    ]
    for call in bad_calls:
        try:
            call()
        except ValueError:
            continue
        raise AssertionError("non-finite input was accepted")
    metrics["reject_nonfinite_inputs"] = {"pass": True, "cases": len(bad_calls)}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    failed = [name for name, value in metrics.items() if not value["pass"]]
    for name, value in metrics.items():
        print(f"{'PASS' if value['pass'] else 'FAIL'} {name}: {value}")
    print(f"{len(metrics) - len(failed)}/{len(metrics)} checks passed")
    if failed:
        raise AssertionError(f"failed checks: {failed}")


if __name__ == "__main__":
    main()
