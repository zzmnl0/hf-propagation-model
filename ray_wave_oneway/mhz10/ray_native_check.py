"""Compare native and SciPy DOP853 on the frozen 10 MHz geometry."""
import json
from time import perf_counter

import numpy as np

from .ray_case import _difference
from .ray_engine import OUTPUT, RayEngine, summary
from .ray_selfcheck import run as analytic_checks
from .ray_verify import _frame


RAYS = OUTPUT/"rays"
QA = RAYS/"qa"
STEP = 0.03125


def _timed(function, *args, **kwargs):
    t0 = perf_counter()
    result = function(*args, **kwargs)
    return result, perf_counter()-t0


def run():
    QA.mkdir(exist_ok=True, parents=True)
    analytic = analytic_checks(QA/"native_analytic", integrator="native")
    case = json.loads((RAYS/"case.json").read_text(encoding="utf-8"))
    clear = RayEngine()
    bubble = RayEngine(bubble=case["bubble"])
    report = dict(analytic=analytic, geometry={}, bundle={})
    opts = dict(real_collision=True, max_step_km=STEP)
    for label, engine in [("case1", clear), ("bubble_only", bubble)]:
        reference, scipy_s = _timed(engine.trace_launch, 10., 25., **opts)
        native, native_s = _timed(engine.trace_launch, 10., 25., **opts, integrator="native")
        assert reference["termination"] == native["termination"] == "ground"
        diff = _difference(native, reference)
        assert diff["end_to_end_m"] < 0.013
        assert abs(diff["group_time_ns"]) < 0.05
        assert abs(diff["phase_action_rad"]) < 0.002
        assert abs(diff["absorption_dB"]) < 2.e-7
        rec = dict(scipy_s=scipy_s, native_s=native_s, speedup=scipy_s/native_s,
                   scipy=summary(reference), native=summary(native), difference=diff)
        report["geometry"][label] = rec
        print(label, rec["speedup"], rec["difference"], flush=True)

    previous = np.load(RAYS/"bubble_only.npz", allow_pickle=False)
    index = np.argmin(np.abs(previous["geodetic_deg_km"][:, 2]-230.)+
                      1000.*(np.arange(len(previous["path_km"]))>len(previous["path_km"])/2))
    origin = previous["trajectory_ecef_km"][index]
    normal = previous["wavevector_ecef_rad_km"][index]
    initial = _frame(previous["group_velocity_ecef_km_s"][index])
    final = _frame(previous["group_velocity_ecef_km_s"][-1])
    plane = np.array(case["rx_ecef_km"]), final[2], 1
    params = (10., origin, normal, initial, final, plane)
    (src, ref), scipy_t = _timed(bubble.bundle, *params, **opts, terminal_only=True)
    (dst, new), native_t = _timed(bubble.bundle, *params, **opts, terminal_only=True, integrator="native")
    matrix_error = float(np.linalg.norm(new-ref)/np.linalg.norm(ref))
    assert matrix_error < 1.e-4
    report["bundle"] = dict(
        scipy_s=scipy_t, native_s=native_t, speedup=scipy_t/native_t,
        scipy_matrix=ref.tolist(), native_matrix=new.tolist(), matrix_relative_difference=matrix_error,
        center_ray_difference=_difference(dst, src),
    )
    print("same-settings bundle", report["bundle"]["speedup"], matrix_error, flush=True)
    (QA/"native_dop853.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    run()
