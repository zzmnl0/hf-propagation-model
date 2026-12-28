"""Focused S4u provider, fixed-body and four-response checks."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.ecef_ground_scatter_screen import _context, _sample_ne, _screen
from ray_wave_oneway.ecef_tid_ground import OUT, _models
from ray_wave_oneway.ecef_wideband_ground import fixed_contract


def main():
    case, smooth, tid, _ = _models(.01)
    ref = fixed_contract()
    beam, arrays, body = ref["beam"], ref["arrays"], ref["body"]
    old_context = _context(beam, arrays)
    c0 = _context(beam, arrays, case=case, model=smooth)
    c1 = _context(beam, arrays, case=case, model=tid)
    kw = dict(fixed_body=body, perturbation_reference_provider=smooth.provider,
              capture_density=True)
    zero = _screen(beam, arrays, c1, 9, 3, strength=0., **kw)
    a = _screen(beam, arrays, c0, 9, 3, strength=.05, **kw)
    b = _screen(beam, arrays, c1, 9, 3, strength=.05, **kw)
    old = _screen(beam, arrays, old_context, 9, 3, strength=.05, fixed_body=body)
    points = a["density_points_ecef_km"]
    assert np.array_equal(points, b["density_points_ecef_km"]), "comparison points differ"
    da = a["density_total_m3"]-a["density_background_m3"]
    db = b["density_total_m3"]-b["density_background_m3"]
    error = np.max(abs(da-db))/max(np.max(abs(da)), 1.)
    assert error < 1.e-12, f"absolute body differs: {error}"
    assert np.max(abs(a["density_background_m3"]-b["density_background_m3"])) > 1., "TID missing"
    assert np.max(abs(zero["S"]-zero["S0"])) < 1.e-14, "zero-body S/S0"
    assert np.max(abs(old["S"]-a["S"])) < 1.e-12, "Chapman default compatibility"
    assert np.max(abs(_sample_ne(case, None, points)-_sample_ne(case, smooth.provider, points))) < 1.e-4
    with np.load(OUT/"results.npz", allow_pickle=False) as d:
        assert abs(complex(d["H01"]-d["H00"]-d["delta_H_smooth"])) < 1.e-15
        assert abs(complex(d["H11"]-d["H10"]-d["delta_H_tid"])) < 1.e-15
        for key in ("power_smooth_W", "power_tid_W"):
            p = d[key]
            assert abs(p[0]+p[1]+p[2]-p[3]) < 1.e-14, f"{key} coherent closure"
        q = d["body_plane_coordinates_m"]
        expected = .05*d["body_plane_ne_smooth_m3"]*np.exp(
            -(q[..., 0]/4000.)**2-(q[..., 1]/1200.)**2)
        assert np.allclose(d["body_plane_delta_ne_m3"], expected, rtol=1.e-14, atol=0.)
    summary = json.loads((OUT/"summary.json").read_text(encoding="utf-8"))
    assert summary["smooth"]["source_window_cone_valid"] and summary["tid"]["source_window_cone_valid"]
    print(f"S4u provider/frozen body/zero/legacy/coherent checks PASS; density mismatch {error:.3e}")


if __name__ == "__main__":
    main()
