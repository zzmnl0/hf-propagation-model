"""Five-versus-three actual-AH-anchor sensitivity of S4s 32-bin pulses.

The two held-out frequencies are included in the five-anchor fit here.  This
is a sampling-sensitivity diagnostic, not a new independent validation or an
upper bound on physical error.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parents[1] / "output2/ray_wave_oneway/s4/s4s_wideband"


def _record(prefix, hz):
    return json.loads((OUT / f"{prefix}_{hz}.json").read_text(encoding="utf-8"))


def _z(record, key):
    return complex(*record[key])


def main():
    f0 = 8_000_000.0
    hz = np.array([7_992_000, 7_996_000, 8_000_000, 8_004_000, 8_008_000])
    actual = [_record("f", value) for value in hz]
    local = [_record("local_v2", value) for value in hz]
    with np.load(OUT / "response_32.npz", allow_pickle=False) as data:
        frequency, local_grid = data["frequency_hz"].copy(), data["DeltaH_local"].copy()
        tau = float(data["reference_delay_s"])
    x = (hz - f0) / 8_000.0
    x_grid = (frequency - f0) / 8_000.0
    demod = np.exp(-2j * np.pi * (hz - f0) * tau)
    carrier = np.exp(2j * np.pi * (frequency - f0) * tau)
    bg_samples = np.array([_z(record, "H_bg") for record in actual]) * demod
    ratio_samples = np.array([_z(a, "DeltaH") / _z(b, "DeltaH_local")
                              for a, b in zip(actual, local)]) * demod
    bg = np.polynomial.polynomial.polyval(
        x_grid, np.polynomial.polynomial.polyfit(x, bg_samples, 4)) * carrier
    delta = local_grid * np.polynomial.polynomial.polyval(
        x_grid, np.polynomial.polynomial.polyfit(x, ratio_samples, 4)) * carrier

    print("five true AH points versus three-anchor products; 32-bin relative L2")
    for window in ("rectangular", "hann"):
        with np.load(OUT / f"pdp_32_{window}.npz", allow_pickle=False) as data:
            d = {key: data[key].copy() for key in data.files}
        kernel = np.exp(-2j * np.pi * np.outer(d["delay_s"], frequency - f0)) / len(frequency)
        five = {"h_bg": kernel @ (d["window"] * bg),
                "h_delta": kernel @ (d["window"] * delta),
                "h_total": kernel @ (d["window"] * (bg + delta))}
        errors = {key: float(np.linalg.norm(five[key] - d[key]) / np.linalg.norm(d[key]))
                  for key in five}
        print(f"{window}: {errors}")


if __name__ == "__main__":
    main()
