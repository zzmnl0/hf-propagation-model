"""Targeted checks for S5a coherent power, normal entry and full-path products."""
from pathlib import Path
import csv
import json
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ray_wave_oneway.s5a_suite import FULL_OUT, coherent_budget


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1.e-10, atol=1.e-12)


def verify_csv(output, cases):
    with (output / "observables.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        assert {"H_total_sqrtW_real", "H_total_sqrtW_imag"}.issubset(reader.fieldnames)
        assert not {"H_total_real", "H_total_imag"}.intersection(reader.fieldnames)
        rows = list(reader)
    assert {row["background"] for row in rows} == set(cases)
    for row in rows:
        expected = cases[row["background"]]["H_total"]
        assert float(row["H_total_sqrtW_real"]) == expected[0]
        assert float(row["H_total_sqrtW_imag"]) == expected[1]


def verify_coherent_budget():
    baseline = coherent_budget(1.+0j, .5+.5j, 1.)
    close([baseline["power_bg_W"], baseline["power_delta_W"], baseline["power_cross_W"],
           baseline["power_total_W"]], [1., .5, 1., 2.5])
    close(baseline["L_total_dB"], -10*np.log10(2.5))
    close(baseline["loss_closure_residual_dB"], 0.)
    assert baseline["L_sc_eff_dB"] < 0.
    zero = coherent_budget(1.+0j, 0j, 1.)
    close(zero["L_sc_eff_dB"], 0.)
    assert coherent_budget(1.+0j, -.25+0j, 1.)["L_sc_eff_dB"] > 0.
    phase = coherent_budget(1.+0j, .5j, 1.)
    close(phase["power_cross_W"], 0.)
    scale = .3+.4j
    scaled = coherent_budget(scale, scale*(.5+.5j), abs(scale)**2)
    for key in ("L_bg_dB", "L_total_dB", "L_sc_eff_dB", "power_change_percent"):
        close(scaled[key], baseline[key])
    for args in ((1+0j, 0j, 0.), (0j, 1+0j, 1.), (1+0j, -1+0j, 1.),
                 (complex(float("nan"), 0), 0j, 1.)):
        try:
            coherent_budget(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid input accepted: {args}")


def verify_entry():
    parent = ROOT / "output2/ray_wave_oneway/s5"
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="s5a_test_", dir=parent) as tmp:
        output = Path(tmp) / "single"
        base = [sys.executable, "-B", "-m", "ray_wave_oneway", "--case", "fullpath-oneway"]
        command = base + ["--background", "tid05", "--reuse-results", "--output-dir", str(output)]
        run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True)
        assert "S5A_SUITE_COMPLETE" in run.stdout
        data = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        assert data["format"] == "ah3d-oneway-fixed-rx-v1"
        assert data["run_mode"] == "reused_S4y_native_case" and list(data["cases"]) == ["tid05"]
        case = data["cases"]["tid05"]
        assert case["result_calculation"] == "reused_S4y_native_case"
        assert case["effective_loss_direction_status"] == "unresolved_by_finite_sampling_estimate"
        np.testing.assert_allclose(case["geometric_path_km"], 589.536, rtol=0, atol=.0005)
        close(case["group_delay_ms"], 2.154931521075065)
        assert (output / "observables.csv").is_file() and (output / "results.md").is_file()
        verify_csv(output, data["cases"])
        invalid = subprocess.run(base + ["--background", "invalid", "--output-dir", str(Path(tmp) / "bad")],
                                 cwd=ROOT, capture_output=True, text=True)
        assert invalid.returncode != 0 and not (Path(tmp) / "bad").exists()
        protected = subprocess.run(base + ["--background", "smooth", "--reuse-results", "--output-dir", str(FULL_OUT)],
                                   cwd=ROOT, capture_output=True, text=True)
        assert protected.returncode != 0 and "must be separate" in protected.stderr


def verify_fresh_products():
    output = ROOT / "output2/ray_wave_oneway/s5/s5a_fullpath"
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["format"] == "ah3d-oneway-fixed-rx-v1"
    assert summary["run_mode"] == "fresh_local_window_and_fixed_RX"
    assert list(summary["cases"]) == ["smooth", "tid01", "tid05"]
    verify_csv(output, summary["cases"])
    original = json.loads((FULL_OUT / "summary.json").read_text(encoding="utf-8"))
    for name, case in summary["cases"].items():
        reference = original["cases"][name]
        assert case["result_calculation"] == "fresh_local_window_and_fixed_RX"
        assert case["mode"] == "O principal branch"
        for output_key, reference_key in (("H_bg_sqrtW", "H_bg"), ("delta_H_sqrtW", "delta_H"),
                                          ("H_total", "H_total")):
            close(case[output_key], reference[reference_key])
        h, d = complex(*case["H_bg_sqrtW"]), complex(*case["delta_H_sqrtW"])
        close(case["power_total_W"], abs(h+d)**2)
        close(case["power_bg_W"] + case["power_delta_W"] + case["power_cross_W"], case["power_total_W"])
        assert abs(case["loss_closure_residual_dB"]) < 1.e-10
        assert Path(case["native_json"]).parent == output and Path(case["native_npz"]).is_file()
    assert summary["cases"]["tid05"]["effective_loss_direction_status"] == "unresolved_by_finite_sampling_estimate"


if __name__ == "__main__":
    verify_coherent_budget()
    verify_entry()
    if "--fresh" in sys.argv[1:]:
        verify_fresh_products()
    print("PASS S5a coherent loss, scaling, invalid inputs, isolated single-background reuse"
          + (", fresh three-background products" if "--fresh" in sys.argv[1:] else ""))
