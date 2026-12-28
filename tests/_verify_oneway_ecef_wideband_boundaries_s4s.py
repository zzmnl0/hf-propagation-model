"""Exercise real S4s scattering and product entry points at boundary cases."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.ecef_wideband_ground import (  # noqa: E402
    OUT, run_frequency, run_local_maxwell, run_products,
)

ACTUAL = (7_992_000, 7_996_000, 7_999_900, 8_000_000,
          8_000_100, 8_004_000, 8_008_000)
LOCAL = tuple(8_000_000 + 500*i for i in range(-16, 17))


def _complex(value):
    return complex(*value)


def _pair(value):
    return [float(value.real), float(value.imag)]


def _inputs(directory, *, source=1.+0j, scatter=1., actual_zero=None):
    directory.mkdir(parents=True, exist_ok=True)
    for hz in ACTUAL:
        data = json.loads((OUT/f"f_{hz}.json").read_text(encoding="utf-8"))
        bg = source*_complex(data["H_bg"])
        delta = source*scatter*_complex(data["DeltaH"])
        data["H_bg"], data["DeltaH"], data["H_total"] = _pair(bg), _pair(delta), _pair(bg+delta)
        data["source_net_port_power_W"] *= abs(source)**2
        data["source_spectral_non_O_power_W"] *= abs(source)**2
        if actual_zero is not None and hz == 7_996_000:
            data = actual_zero
        (directory/f"f_{hz}.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    for hz in LOCAL:
        data = json.loads((OUT/f"local_v2_{hz}.json").read_text(encoding="utf-8"))
        data["DeltaH_local"] = _pair(source*scatter*_complex(data["DeltaH_local"]))
        (directory/f"local_v2_{hz}.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def main():
    destination = OUT/"boundary_checks"
    hz = 7_996_000
    reference = json.loads((OUT/f"f_{hz}.json").read_text(encoding="utf-8"))
    zero_actual = run_frequency(hz/1.e6, strength=0., write_result=False)
    zero_local = run_local_maxwell(hz/1.e6, strength=0., write_result=False)
    assert zero_actual["window_max_abs_S_minus_S0"] < 1.e-12
    assert abs(_complex(zero_actual["DeltaH"])) < 1.e-12
    assert abs(_complex(zero_local["DeltaH_local"])) < 1.e-12

    zero_dir = destination/"zero"
    _inputs(zero_dir, scatter=0., actual_zero=zero_actual)
    zero = run_products(input_dir=zero_dir)
    assert zero["delta_interpolation_method"] == "zero"
    assert all(zero["delta_low_power_absolute_check"])
    for n in (16, 32):
        with np.load(zero_dir/f"response_{n}.npz") as d:
            assert np.all(d["DeltaH"] == 0.)
            assert np.array_equal(d["H_total"], d["H_bg"])
        for name in ("rectangular", "hann"):
            with np.load(zero_dir/f"pdp_{n}_{name}.npz") as d:
                for key in ("h_delta", "P_delta", "P_cross"):
                    assert np.all(d[key] == 0.), key
                assert np.array_equal(d["h_total"], d["h_bg"])

    weak_dir = destination/"near_zero"
    _inputs(weak_dir, scatter=1.e-8)
    weak = run_products(input_dir=weak_dir)
    assert weak["delta_interpolation_method"] == "direct_low_power"
    assert all(weak["delta_low_power_absolute_check"])
    assert max(weak["delta_source_normalized_absolute_error"]) <= 5.e-6
    with np.load(weak_dir/"response_32.npz") as d:
        assert 0. < np.max(abs(d["DeltaH"])) < 1.e-8

    low_nonzero_dir = destination/"low_nonzero"
    _inputs(low_nonzero_dir, scatter=.02)
    low_nonzero = run_products(input_dir=low_nonzero_dir)
    assert low_nonzero["delta_interpolation_method"] == "direct_low_power"
    assert all(low_nonzero["delta_low_power_absolute_check"])
    assert max(low_nonzero["delta_source_normalized_absolute_error"]) <= 5.e-6
    with np.load(low_nonzero_dir/"response_32.npz") as d:
        assert np.min(abs(d["DeltaH"])) > 5.e-6

    factor = 2.*np.exp(.7j)  # Fourfold source power and a common phase shift.
    physical_scale = run_frequency(hz/1.e6, source_factor=factor, write_result=False)
    physical_errors = {key: abs(_complex(physical_scale[key])-factor*_complex(reference[key])) /
                       max(abs(factor*_complex(reference[key])), 1.e-300)
                       for key in ("H_bg", "DeltaH", "H_total")}
    assert max(physical_errors.values()) < 1.e-10
    assert np.isclose(physical_scale["source_net_port_power_W"],
                      4.*reference["source_net_port_power_W"], rtol=1.e-12)

    scaled_dir = destination/"source_scaled"
    _inputs(scaled_dir, source=factor)
    scaled = run_products(input_dir=scaled_dir)
    assert scaled["delta_interpolation_method"] == "local_ratio"
    max_scale_error = 0.
    for n in (16, 32):
        with np.load(OUT/f"response_{n}.npz") as base, np.load(scaled_dir/f"response_{n}.npz") as got:
            for key in ("H_bg", "DeltaH", "H_total"):
                error = np.linalg.norm(got[key]-factor*base[key])/np.linalg.norm(factor*base[key])
                max_scale_error = max(max_scale_error, float(error))
        for name in ("rectangular", "hann"):
            with np.load(OUT/f"pdp_{n}_{name}.npz") as base, np.load(scaled_dir/f"pdp_{n}_{name}.npz") as got:
                for key in ("h_bg", "h_delta", "h_total"):
                    error = np.linalg.norm(got[key]-factor*base[key])/np.linalg.norm(factor*base[key])
                    max_scale_error = max(max_scale_error, float(error))
                for key in ("P_bg", "P_delta", "P_total", "P_cross"):
                    error = np.linalg.norm(got[key]-4.*base[key])/max(np.linalg.norm(4.*base[key]), 1.e-300)
                    max_scale_error = max(max_scale_error, float(error))
    assert max_scale_error < 1.e-10
    result = {"zero_actual_max_S_minus_S0": zero_actual["window_max_abs_S_minus_S0"],
              "zero_actual_abs_DeltaH": abs(_complex(zero_actual["DeltaH"])),
              "zero_local_abs_DeltaH": abs(_complex(zero_local["DeltaH_local"])),
              "near_zero_abs_errors_1W": weak["delta_source_normalized_absolute_error"],
              "low_nonzero_abs_errors_1W": low_nonzero["delta_source_normalized_absolute_error"],
              "physical_source_scale_relative_errors": physical_errors,
              "product_source_scale_max_relative_error": max_scale_error}
    (destination/"boundary_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print("PASS: zero, low-power and common source scaling")


if __name__ == "__main__":
    main()
