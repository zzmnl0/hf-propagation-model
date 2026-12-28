"""Compare homogeneous per-mode window against the full Maxwell Galerkin slab."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ray_wave_oneway.ground_localized_full_b import (  # noqa: E402
    GroundPeriodicCase, LocalizedCase, _evaluate, _gaussian_reference,
)


def main():
    case, config = GroundPeriodicCase(), LocalizedCase()
    rx, direct_h, _ = _gaussian_reference(case)
    result = _evaluate(case, config, 60000., 5, 11, rx, direct_h, {},
                       strength=0., store_matrices=True)
    analytic, galerkin = result["S_bg"], result["S_total"]
    relative = np.linalg.norm(analytic-galerkin)/np.linalg.norm(galerkin)
    maximum = np.max(abs(analytic-galerkin))
    signal = abs(result["H_delta"])
    print(f"uniform scattering matrix relative: {relative:.3e}")
    print(f"uniform scattering matrix maximum: {maximum:.3e}")
    print(f"closed-chain delta response: {signal:.3e}")
    return 0 if relative < 1.e-10 and maximum < 1.e-10 and signal < 1.e-10 else 1


if __name__ == "__main__":
    raise SystemExit(main())
