"""Opt-in compiled integration using the same DOP853 tableau and tolerances."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.integrate import DOP853

from .ray_engine import _Medium, _load_binary


class _Options(ct.Structure):
    _fields_ = [
        ("frequency", ct.c_double), ("max_step", ct.c_double), ("max_path", ct.c_double),
        ("rtol", ct.c_double), ("top", ct.c_double),
        ("point", ct.c_double * 3), ("direction", ct.c_double * 3),
        ("mode_x", ct.c_int), ("collisional", ct.c_int), ("ground", ct.c_int),
        ("plane", ct.c_int), ("terminal_only", ct.c_int),
    ]


@lru_cache(maxsize=1)
def _kernel():
    source = Path(__file__).with_name("ray_stepper.cpp")
    native = _load_binary(source, source.with_name("ray_kernel.cpp"))
    ptr, i32, f64 = ct.c_void_p, ct.c_int, ct.c_double
    native.ray_step_run.argtypes = [ct.POINTER(_Medium), ct.POINTER(_Options), ptr, ptr, ptr]
    native.ray_step_run.restype = ptr
    native.ray_step_result.argtypes = [ptr, ct.POINTER(i32), ct.POINTER(i32), ct.POINTER(f64), ct.POINTER(i32)]
    native.ray_step_result.restype = ct.POINTER(f64)
    native.ray_step_free.argtypes = [ptr]
    native.ray_step_free.restype = None
    if DOP853.n_stages != 12 or DOP853.error_estimator_order != 7:
        raise RuntimeError("unexpected SciPy DOP853 tableau dimensions or order")
    table = np.concatenate([DOP853.A.ravel(), DOP853.B, DOP853.E3, DOP853.E5])
    return native, table


def integrate(medium, frequency, branch, collisional, ground, plane, point, direction,
              terminal_only, max_step, max_path, top, rtol, atol, initial):
    native, table = _kernel()
    vector = ct.c_double * 3
    settings = _Options(frequency, max_step, max_path, rtol, top,
                        vector(*point), vector(*direction), branch, collisional, ground, plane, terminal_only)
    handle = native.ray_step_run(ct.byref(medium), ct.byref(settings), table.ctypes.data,
                                 atol.ctypes.data, initial.ctypes.data)
    if not handle:
        raise MemoryError("compiled DOP853 could not allocate the trajectory")
    try:
        n, status, peak, accepted = ct.c_int(), ct.c_int(), ct.c_double(), ct.c_int()
        ptr = native.ray_step_result(handle, ct.byref(n), ct.byref(status), ct.byref(peak), ct.byref(accepted))
        samples = np.ctypeslib.as_array(ptr, shape=(n.value*10,)).reshape(-1, 10).copy()
    finally:
        native.ray_step_free(handle)
    termination = ("max_path", "plane", "ground", "top_exit", "domain_exit", "dispersion_exit",
                   "solver_failed")[status.value]
    detail = "ray left the supported magnetoionic region" if termination == "dispersion_exit" else None
    return samples[:, 0].copy(), samples[:, 1:].copy(), termination, peak.value, detail
