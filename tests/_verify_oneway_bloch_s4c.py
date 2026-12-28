"""Focused Bloch-carrier checks for the isolated one-way Maxwell window."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _verify_oneway_hybrid_s2 import (
    BASIS, ENTRY, F0, PERIODS, THICKNESS, TIME_S, make_models,
)
from ray_wave_oneway.local_wave import MediumSnapshot
from ray_wave_oneway.periodic import _periodic_k_matrix, solve_periodic_slab
from ray_wave_oneway.propagation import (
    make_field_template, prepare_windows, project_field_template, reconstruct_fields,
)


OUT = Path(__file__).resolve().parents[1] / "output2" / "ray_wave_oneway" / "s4" / "bloch"


def main():
    metrics = {}
    try:
        carrier = np.array([0.07, 0.015])
        size = 3
        modes = np.arange(-1, 2)
        indices = np.array([(u, v) for u in modes for v in modes])
        for axis in range(2):
            grid = np.arange(size) * PERIODS[axis] / size
            operator = _periodic_k_matrix(size, PERIODS[axis], carrier[axis])
            for mode in modes:
                wave_number = carrier[axis] + 2 * np.pi * mode / PERIODS[axis]
                wave = np.exp(1j * wave_number * grid)
                np.testing.assert_allclose(operator @ wave, wave_number * wave, atol=2e-15, rtol=2e-14)
        metrics["bloch_derivative_continuous_plane_waves"] = True

        models = make_models(F0)
        medium = MediumSnapshot.from_ah_model(models["O"], ENTRY, TIME_S)

        def window(k=None):
            return prepare_windows(models["O"], medium, ENTRY, BASIS, THICKNESS,
                                   PERIODS, indices, TIME_S, carrier_kuv_rad_m=k)

        old_default = window()
        zero = window(np.zeros(2))
        np.testing.assert_array_equal(old_default["tangent_k_rad_m"], zero["tangent_k_rad_m"])
        np.testing.assert_array_equal(_periodic_k_matrix(size, PERIODS[0]),
                                      _periodic_k_matrix(size, PERIODS[0], 0.0))
        np.testing.assert_allclose(old_default["slabs"][0].S, zero["slabs"][0].S, atol=0, rtol=0)
        metrics["zero_carrier_preserves_default"] = True

        w = window(carrier)
        np.testing.assert_allclose(w["tangent_k_rad_m"], carrier + 2 * np.pi * indices / PERIODS,
                                   rtol=0, atol=0)
        periodic = solve_periodic_slab(w, medium, np.full((size, size), medium.Ne_m3))
        np.testing.assert_allclose(periodic.S, periodic.S0, rtol=1e-12, atol=1e-12)
        count = len(indices)
        expected = np.zeros_like(periodic.S)
        for i, slab in enumerate(w["slabs"]):
            block = [2 * i, 2 * i + 1, 2 * count + 2 * i, 2 * count + 2 * i + 1]
            expected[np.ix_(block, block)] = slab.S
        error = float(np.max(np.abs(periodic.S - expected)))
        np.testing.assert_allclose(periodic.S, expected, rtol=1e-9, atol=1e-9)
        metrics["uniform_nonzero_carrier_max_slab_error"] = error

        rng = np.random.default_rng(71)
        coefficients = rng.normal(size=(count, 2)) + 1j * rng.normal(size=(count, 2))
        coefficients /= np.linalg.norm(coefficients)
        _, _, flux = reconstruct_fields(w, coefficients, "source", 7)
        np.testing.assert_allclose(flux, 1.0, atol=2e-12, rtol=2e-12)
        template = make_field_template(w, coefficients, "source")
        _, norm = project_field_template(w, template, "source")
        np.testing.assert_allclose(norm, 1.0, atol=2e-12, rtol=2e-12)
        mismatch = dict(w, carrier_kuv_rad_m=carrier + [0.001, 0.0])
        try:
            project_field_template(mismatch, template, "source")
        except ValueError:
            pass
        else:
            raise AssertionError("templates with different physical carriers must not be matched")
        metrics["physical_field_flux_and_template"] = True
        status, detail = "PASS", None
    except Exception as exc:
        status, detail = "FAIL", repr(exc)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "validation.json").write_text(json.dumps({"status": status, "detail": detail, "metrics": metrics},
                                                     indent=2), encoding="utf-8")
    print(f"Bloch {status}" + (f": {detail}" if detail else ""))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
