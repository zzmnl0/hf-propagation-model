"""Signed slow-time Doppler checks for the one-way observables."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.observables import doppler_hz, power_doppler


OUT = (Path(__file__).resolve().parents[1] / "output2" / "ray_wave_oneway" / "s4" /
       "slow_time_doppler" / "observable_unit_metrics.json")


def main():
    metrics = {}

    def check(name, value, expected, tolerance):
        error = float(abs(value - expected))
        metrics[name] = {"value": float(value), "expected": float(expected),
                         "error": error, "tolerance": float(tolerance),
                         "pass": bool(np.isfinite(error) and error <= tolerance)}

    times = np.arange(100, dtype=float) * .5
    for tone in (.2, -.2):
        response = 2.5 * np.exp(-2j * np.pi * tone * times)
        axis, power = power_doppler(times, response)
        check(f"tone_{tone:g}_signed_peak_hz", axis[np.argmax(power)], tone, 1e-15)
        check(f"tone_{tone:g}_peak_power", np.max(power), 2.5**2, 1e-12)
        check(f"tone_{tone:g}_phase_doppler", np.max(abs(doppler_hz(response, times) - tone)), 0., 1e-13)
        check(f"tone_{tone:g}_mean_power", np.sum(power), np.mean(abs(response)**2), 1e-12)

    static_times = np.linspace(0., 2., 11)
    static = np.full(static_times.size, 2 * np.exp(.73j))
    static_axis, static_power = power_doppler(static_times, static)
    static_frequency = doppler_hz(static, static_times)
    assert np.all(static_frequency == 0.)
    assert static_axis[np.argmax(static_power)] == 0.
    metrics["static_exact_zero_hz"] = {"pass": True}
    check("static_total_power", np.sum(static_power), 4., 1e-12)
    check("static_zero_bin_power", np.max(static_power), 4., 1e-12)

    rng = np.random.default_rng(134)
    random_response = rng.standard_normal(times.size) + 1j * rng.standard_normal(times.size)
    axis, power = power_doppler(times, random_response)
    check("discrete_parseval", np.sum(power), np.mean(abs(random_response)**2), 1e-12)
    _, rephased_power = power_doppler(times, random_response * np.exp(.42j))
    check("constant_phase_invariance", np.max(abs(power - rephased_power)), 0., 1e-14)
    assert np.all(power >= 0.) and np.count_nonzero(axis == 0.) == 1
    metrics["spectrum_nonnegative_and_unique_zero"] = {"pass": True}

    offset_times = 1e6 + np.arange(100, dtype=float) * .1
    offset_response = np.exp(-2j * np.pi * .2 * (offset_times - offset_times[0]))
    offset_axis, offset_power = power_doppler(offset_times, offset_response)
    check("large_origin_uniform_grid_peak", offset_axis[np.argmax(offset_power)], .2, 3e-10)

    irregular_times = np.array([0., .13, .31, .52, .83])
    irregular_tone = np.exp(-2j * np.pi * .2 * irregular_times)
    check("nonuniform_phase_derivative", np.max(abs(doppler_hz(irregular_tone, irregular_times) - .2)), 0., 1e-14)
    invalid_calls = [
        lambda: power_doppler(irregular_times, irregular_tone),
        lambda: power_doppler(np.array([0., 1e-9, 2e-9, 3.2e-9, 4.2e-9]), np.ones(5)),
        lambda: power_doppler(np.array([0., 1., 1., 2.]), np.ones(4)),
        lambda: power_doppler(np.array([0., np.nan, 2.]), np.ones(3)),
        lambda: power_doppler(np.arange(3.), np.array([1., np.inf, 1.])),
        lambda: doppler_hz(np.array([1., 0., 1.]), np.arange(3.)),
    ]
    for call in invalid_calls:
        try:
            call()
        except ValueError:
            continue
        raise AssertionError("invalid Doppler input was accepted")
    metrics["invalid_input_rejection"] = {"pass": True, "cases": len(invalid_calls)}

    _, zero_power = power_doppler(times, np.zeros(times.size, dtype=complex))
    assert np.all(zero_power == 0.)
    metrics["zero_field_power"] = {"pass": True}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    failures = [name for name, value in metrics.items() if not value["pass"]]
    for name, value in metrics.items():
        print(f"{'PASS' if value['pass'] else 'FAIL'} {name}: {value}")
    print(f"{len(metrics) - len(failures)}/{len(metrics)} checks passed")
    if failures:
        raise AssertionError(f"failed checks: {failures}")


if __name__ == "__main__":
    main()
