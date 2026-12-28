"""Exercise the delivered two-background X path, window, and cache contract."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ray_wave_oneway import s5c_modes
from ray_wave_oneway.s5d_contract import ray_contract, check_saved_contract


def main(base):
    for background in ("tid05", "bubble05"):
        directory = Path(base) / background
        read = lambda name: json.loads((directory / name).read_text(encoding="utf-8"))
        summary, source = read("summary.json"), read("x_source.json")
        assert summary["case"] == background and summary["branch"] == summary["receive_branch"] == "X"
        assert source["smooth_source_compatibility"]["pass"]
        assert len(summary["rays"]["rays"]) == 9
        assert summary["medium_consistency"]["pass"]
        assert all(x["pass"] for x in summary["acceptance_checks"].values())
        assert max(summary["operator_verification"].values()) < 1.e-12
        assert summary["pharlap"]["mode"] == "X" and summary["pharlap"]["ph_label"] == 1
        assert summary["pharlap"]["metrics"]["path_max_m"] < 5.
        assert summary["pharlap"]["input_consistency"]["full_grid_max_abs_over_peak"] == 0.
        budget = summary["coherent_budget"]
        np.testing.assert_allclose(budget["power_total_W"],
            budget["power_bg_W"] + budget["power_delta_W"] + budget["power_cross_W"], rtol=1.e-12)
        case, model, frozen, source_obj, aperture, _ = s5c_modes.x_context(background=background)
        expected = ray_contract(background, case, model, frozen, source_obj, aperture)
        for i in range(9):
            with np.load(directory / f"rays_projected_x_{background}_part{i}.npz", allow_pickle=False) as ray:
                check_saved_contract(ray, "medium_contract_json", expected, background=background,
                                     context=f"{background} ray {i}")
                assert str(ray["background"]) == background and str(ray["branch"]) == "X"
                assert np.all(np.diff(ray["path_km"]) > 0.)
                assert abs(float((ray["endpoint_ecef_km"] - ray["rx_center"]) @
                                 frozen["rx"]["basis_ecef"][:, 0])) < 1.e-7
        # Change only the interior irregularity: launch and receiver remain fixed.
        actual_context = s5c_modes.x_context
        def changed(*args, **kwargs):
            result = actual_context(*args, **kwargs)
            params = result[1].provider.components[0].params
            if background == "tid05":
                params["phase_rad_list"] = [params["phase_rad_list"][0] + .5]
            else:
                params["delta_max"] += .01
            return result
        with patch.object(s5c_modes, "x_context", side_effect=changed):
            for action in (lambda: s5c_modes.assemble_rays(directory, background),
                           lambda: s5c_modes.load_beam(directory, background=background)):
                try:
                    action()
                except ValueError as exc:
                    assert "contract mismatch" in str(exc)
                else:
                    raise AssertionError(f"{background}: modified medium reused old cache")
        case, model, frozen, source_obj, aperture, _ = actual_context(background=background)
        model.near_cutoff_n2 *= 1.1
        try:
            ray_contract(background, case, model, frozen, source_obj, aperture)
        except ValueError as exc:
            assert "unsupported v1 ray numerics" in str(exc)
        else:
            raise AssertionError(f"{background}: unrecorded numerical variation accepted")
        print(f"S5D {background} PASS: full X paths, fixed RX, contracts, PH and budget")
    print("S5D_CHECKS PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=s5c_modes.BACKGROUND_OUT)
    main(parser.parse_args().base)
