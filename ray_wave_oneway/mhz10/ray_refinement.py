"""Check the frozen 10 MHz geometry against independently sampled finer grids."""
import argparse
import json
from pathlib import Path

import numpy as np

from .ray_case import _crossing_length, _difference
from .ray_engine import ENVIRONMENT, OUTPUT, PLANET, RayEngine, summary


RAYS = OUTPUT/"rays"
QA = RAYS/"qa"


def run(environment, integrator):
    case = json.loads((RAYS/"case.json").read_text(encoding="utf-8"))
    clear = RayEngine(environment)
    model = RayEngine(environment, bubble=case["bubble"])
    frozen_engine = RayEngine(ENVIRONMENT)
    if not all(np.array_equal(a, b) for a, b in zip(clear.axes[:2], frozen_engine.axes[:2])):
        raise ValueError("compare the fine and frozen experiments on the same horizontal grid")
    h = clear.axes[2]
    fine_spacing = float(np.median(np.diff(h[(h >= 55.) & (h <= 260.)])))
    report = dict(
        environment=str(environment),
        axis_sizes=[len(a) for a in clear.axes],
        step_in_55_to_260km=fine_spacing,
        paired_launch=[case["elevation_deg"], case["azimuth_deg"]],
        rx_geodetic_deg_km=case["rx_geodetic_deg_km"],
        bubble=case["bubble"],
        integrator=integrator,
    )
    far = []
    for tag, engine in [("case1", clear), ("bubble_only", model)]:
        with np.load(RAYS/f"{tag}.npz", allow_pickle=False) as data:
            frozen = dict(data)
        ray = engine.trace_launch(
            case["frequency_MHz"], case["elevation_deg"], case["azimuth_deg"],
            real_collision=True, max_step_km=float(frozen["max_step_km"]), integrator=integrator)
        if ray["termination"] != "ground":
            raise RuntimeError(f"{environment} changed {tag} ray topology to {ray['termination']}")
        geo = ray["geodetic_deg_km"]
        rx = case["rx_geodetic_deg_km"]
        az, _, distance = PLANET.inv(rx[1], rx[0], geo[-1, 1], geo[-1, 0])
        r = ray["trajectory_ecef_km"]
        ne1, _, _ = clear.sample(r)
        ne2, _, _ = engine.sample(r)
        depletion = 1.-np.divide(ne2, ne1, out=np.ones_like(ne1), where=ne1>0.)
        report[tag] = dict(
            result=summary(ray),
            difference_from_frozen=_difference(ray, frozen),
            miss_rx_m=float(distance), miss_east_m=float(distance*np.sin(np.deg2rad(az))),
            miss_north_m=float(distance*np.cos(np.deg2rad(az))),
            peak_depletion_pct=float(100.*np.max(depletion)),
            length_above_2p5_pct_km=_crossing_length(ray["path_km"], depletion, 0.025),
        )
        far.append(ray)
    report["bubble_minus_clear"] = _difference(far[1], far[0])
    n0 = case["case1"]["result"]
    nb = case["bubble_only"]["result"]
    lat0, lon0, _ = far[0]["geodetic_deg_km"][-1]
    latb, lonb, _ = far[1]["geodetic_deg_km"][-1]
    _, _, separation = PLANET.inv(lon0, lat0, lonb, latb)
    report["paired_change_from_frozen"] = {
        "true_ground_ray_separation_m": float(separation-case["bubble_only"]["miss_rx_m"]),
        "range_delta_m": 1000.*((report["bubble_only"]["result"]["surface_km"]-report["case1"]["result"]["surface_km"])
                               -(nb["surface_km"]-n0["surface_km"])),
        "group_time_delta_ns": report["bubble_minus_clear"]["group_time_ns"]-1.e6*(nb["group_time_ms"]-n0["group_time_ms"]),
        "absorption_delta_dB": report["bubble_minus_clear"]["absorption_dB"]
                              -(nb["collisional_absorption_dB"]-n0["collisional_absorption_dB"]),
    }
    QA.mkdir(exist_ok=True, parents=True)
    tag = environment.stem.split("_")[-1]
    path = QA/f"refined{tag}.json"
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    tmp.replace(path)
    print(f"{path.name}: {report['paired_change_from_frozen']}", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, nargs="+", required=True)
    parser.add_argument("--integrator", choices=["scipy", "native"], default="scipy")
    args = parser.parse_args()
    for grid in args.grid:
        run(grid, args.integrator)
