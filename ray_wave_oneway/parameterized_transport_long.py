"""Isolated 1 km continuation of the parameterized S4m one-way case.

This entry builds its own 8/16-layer full-wave reference and never changes
the frozen 300 m S4l or S4m artifacts.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np

from . import parameterized_transport as transport
from .parameterized_incident import _model, _providers
from .parameterized_receiver import _comparison, _incident, _run_level
from .parameterized_transport_config import ParameterizedTransportCase


LONG_OUT = Path(__file__).resolve().parents[1]/"output2/ray_wave_oneway/s4/parameterized_transport/long_1km"
LONG_REFERENCE = LONG_OUT/"reference"


def long_case():
    return replace(ParameterizedTransportCase(), extension_m=1000.,
                   bundle_max_step_km=.1, plane_samples=21,
                   transport_level=("small_n9_m25_w4_e16", (500., 600.), 9, 25, 4, 16))


def build_reference(*, branches=("O",)):
    case = long_case()
    LONG_REFERENCE.mkdir(parents=True, exist_ok=True)
    summary = {"format": "S4m_1km_fullwave_reference_v1", "case": asdict(case),
               "numerics": transport.numerical_settings(), "branches": {}}
    summary_path = LONG_REFERENCE/"summary.json"
    if summary_path.exists():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        if (previous.get("case") != json.loads(json.dumps(asdict(case)))
                or previous.get("numerics") != transport.numerical_settings()):
            raise ValueError("existing 1 km reference summary has different settings")
        summary["branches"] = previous["branches"]
    background, total, *_ = _providers(case)
    for branch in branches:
        model = _model(case, background, branch)
        ray, basis, _, carrier, _ = _incident(case, model, branch)
        records = {}
        for ext_layers in (8, 16):
            level = (f"small_n9_m25_w4_e{ext_layers}", (500., 600.), 9, 25, 4, ext_layers)
            name = level[0]
            record_path = LONG_REFERENCE/f"{branch.lower()}_{name}.json"
            data_path = LONG_REFERENCE/f"{branch.lower()}_{name}.npz"
            identity = {"case": asdict(case), "branch": branch, "level": level,
                        "numerics": transport.numerical_settings()}
            if record_path.exists() and data_path.exists():
                existing = json.loads(record_path.read_text(encoding="utf-8"))
                if existing["identity"] != json.loads(json.dumps(identity)):
                    raise ValueError("existing 1 km reference has different physical inputs")
                record = existing["result"]
            else:
                print(f"S4m 1km {branch}: building full-wave reference with {ext_layers} extension layers", flush=True)
                record, arrays, _ = _run_level(case, model, background, total, branch,
                                                ray, basis, carrier, level)
                np.savez_compressed(data_path, **arrays)
                record_path.write_text(json.dumps({"identity": identity, "result": record}, indent=2),
                                       encoding="utf-8")
            records[name] = record
        comparisons = _comparison(records["small_n9_m25_w4_e8"], records["small_n9_m25_w4_e16"])
        summary["branches"][branch] = {"levels": records, "extension_8_vs_16": comparisons,
                                       "pass": all(item["pass"] for item in comparisons.values())}
        summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        print(f"S4m 1km {branch}: full-wave extension-layer control "
              f"{'PASS' if summary['branches'][branch]['pass'] else 'FAIL'}", flush=True)
    return all(summary["branches"][branch]["pass"] for branch in branches)


def _configure(branches):
    path = LONG_REFERENCE/"summary.json"
    if not path.exists():
        raise ValueError("build the 1 km 8/16-layer reference before AH transport")
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary["case"] != json.loads(json.dumps(asdict(long_case()))):
        raise ValueError("1 km reference settings differ from the transport case")
    if summary.get("numerics") != transport.numerical_settings():
        raise ValueError("1 km reference numerical settings differ from the transport case")
    if any(branch not in summary["branches"] or not summary["branches"][branch]["pass"]
           for branch in branches):
        raise ValueError("1 km full-wave layer control did not pass for the requested branch")
    for branch in branches:
        path = LONG_REFERENCE/f"{branch.lower()}_{long_case().transport_level[0]}.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        expected = {"case": asdict(long_case()), "branch": branch,
                    "level": long_case().transport_level, "numerics": transport.numerical_settings()}
        if record["identity"] != json.loads(json.dumps(expected)):
            raise ValueError("1 km fine reference cache has different physical or numerical settings")
    transport.OUT = LONG_OUT
    transport.REFERENCE_OUT = LONG_REFERENCE


def run(*, branches=("O",), refine=False):
    _configure(branches)
    if refine:
        return transport.run_transport_refinement(long_case(), branches=branches)
    return transport.run_parameterized_transport(long_case(), branches=branches,
                                                  expected_branches=("O",),
                                                  entry_case="parameterized-transport-1km")
