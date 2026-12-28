"""Independent checks on the fixed-source ECEF AH wideband result assets.

Run the ecef-ah-ground-wideband case first.  The direct discrete Fourier
summation below intentionally does not call the product generator or FFT.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parents[1] / "output2/ray_wave_oneway/s4/s4s_wideband"
ACTUAL_HZ = (7_992_000, 7_996_000, 7_999_900, 8_000_000,
             8_000_100, 8_004_000, 8_008_000)
F0_HZ = 8_000_000.0
RX_CONTRACT = "s4s-fixed-rx-tilted-carrier-v2"


def _record(hz):
    return json.loads((OUT / f"f_{hz}.json").read_text(encoding="utf-8"))


def _complex(record, key):
    return complex(*record[key])


def main():
    records = {hz: _record(hz) for hz in ACTUAL_HZ}
    for hz, record in records.items():
        assert record["receiver_carrier_contract"] == RX_CONTRACT, hz
        bg, delta, total = (_complex(record, key) for key in ("H_bg", "DeltaH", "H_total"))
        assert abs(total - bg - delta) < 1e-12 * max(abs(total), 1e-30), hz

    low, high = records[7_999_900], records[8_000_100]
    phase = np.angle(_complex(high, "H_bg") / _complex(low, "H_bg"))
    reference = records[8_000_000]["reference_delay_s"]
    branch = round((2 * np.pi * 200 * reference - phase) / (2 * np.pi))
    tau = (phase + 2 * np.pi * branch) / (2 * np.pi * 200)
    assert abs(tau - reference) < 1e-6

    responses = {}
    max_dft = max_parseval = max_power = max_closure = 0.0
    for n in (16, 32):
        with np.load(OUT / f"response_{n}.npz", allow_pickle=False) as data:
            responses[n] = {key: data[key].copy() for key in data.files}
        r = responses[n]
        frequency = r["frequency_hz"]
        assert np.allclose(frequency, F0_HZ + (16_000 / n) * np.arange(-n // 2, n // 2),
                           rtol=0, atol=1e-9)
        assert abs(float(r["reference_delay_s"]) - tau) < 1e-12
        closure = np.max(np.abs(r["H_total"] - r["H_bg"] - r["DeltaH"]))
        max_closure = max(max_closure, float(closure / np.max(np.abs(r["H_total"]))))
        for window_name in ("rectangular", "hann"):
            with np.load(OUT / f"pdp_{n}_{window_name}.npz", allow_pickle=False) as data:
                p = {key: data[key].copy() for key in data.files}
            expected_window = (np.ones(n) if window_name == "rectangular" else
                               .5 - .5 * np.cos(2 * np.pi * np.arange(n) / n))
            assert np.allclose(p["window"], expected_window, rtol=0, atol=1e-14)
            expected_delay = tau + np.arange(-n // 2, n // 2) / 16_000.0
            assert np.allclose(p["delay_s"], expected_delay, rtol=0, atol=1e-14)
            kernel = np.exp(-2j * np.pi * np.outer(expected_delay, frequency - F0_HZ)) / n
            for frequency_key, pulse_key in (("H_bg", "h_bg"), ("DeltaH", "h_delta"),
                                             ("H_total", "h_total")):
                direct = kernel @ (expected_window * r[frequency_key])
                error = np.linalg.norm(direct - p[pulse_key]) / max(np.linalg.norm(direct), 1e-300)
                max_dft = max(max_dft, float(error))
            expected_energy = np.mean(np.abs(expected_window * r["H_total"])**2)
            parseval = abs(np.sum(np.abs(p["h_total"])**2) - expected_energy) / expected_energy
            max_parseval = max(max_parseval, float(parseval))
            cross = 2 * np.real(p["h_bg"] * p["h_delta"].conj())
            power_error = np.max(np.abs(p["P_total"] - p["P_bg"] - p["P_delta"] - cross))
            power_error /= max(np.max(p["P_total"]), 1e-300)
            max_power = max(max_power, float(power_error))

    for key in ("frequency_hz", "H_bg", "H_total", "DeltaH"):
        assert np.allclose(responses[16][key], responses[32][key][::2], rtol=1e-12, atol=1e-14), key

    # The two quarter-band AH solutions are not used to fit the three anchor
    # corrections; check their complex responses against the delivered series.
    held_out = {}
    fine = responses[32]
    for hz in (7_996_000, 8_004_000):
        idx = int(np.flatnonzero(np.isclose(fine["frequency_hz"], hz, rtol=0, atol=1e-9))[0])
        for key in ("H_bg", "DeltaH"):
            truth = _complex(records[hz], key)
            error = abs(fine[key][idx] - truth) / max(abs(truth), 1e-300)
            held_out[f"{hz}_{key}"] = float(error)
            assert error < .05, (hz, key, error)

    assert max_dft < 1e-10
    assert max_parseval < 1e-10
    assert max_power < 1e-10
    assert max_closure < 1e-10
    print(f"near-frequency H_bg delay: {tau * 1000:.9f} ms")
    print(f"direct DFT maximum relative error: {max_dft:.6g}")
    print(f"Parseval / power identity / frequency closure: {max_parseval:.6g} / "
          f"{max_power:.6g} / {max_closure:.6g}")
    print(f"independent AH held-out complex errors: {held_out}")
    print("PASS: fixed-source ECEF AH wideband assets")


if __name__ == "__main__":
    main()
