"""S5b: a fixed, field-aligned bubble background for full-path O-mode runs.

The bubble axis is fixed in the Provider's curved link coordinates and is
aligned with the ECEF magnetic field at its centre, not along every field line.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
from types import MethodType

import numpy as np

from models.geomagnetic_field_3d import GYRO_MHZ_PER_T
from models.ne_provider_geocentric import GeocentricParameterizedIonosphere3DProvider
from models.ray_tracer_ah_3d_ecef import project_dispersion_ah3d_ecef
from utils import ecef_to_geocentric

from .ah_adapter import trace_to_plane
from .ecef_ground_source_link import controlled_model
from .full_path_validation import PH_C, PH_G
from .s4y_fullpath import OUT as S4Y_OUT, _case_model, frozen_fullpath_contract

OUT = Path(__file__).resolve().parents[1] / "output2/ray_wave_oneway/s5/s5b_backgrounds"


def bubble_model(delta_max=0.05):
    """Construct one frozen bubble, centered on the accepted smooth-ray apex."""
    case, smooth, _ = _case_model("smooth")
    with np.load(S4Y_OUT / "rays_projected_o_smooth_part0.npz", allow_pickle=False) as saved:
        trajectory = saved["trajectory_ecef_km"]
        center = trajectory[np.argmax(np.linalg.norm(trajectory, axis=1))].copy()
    common = dict(tx_lat_deg=case.tx_lat_deg, tx_lon_deg=case.tx_lon_deg,
                  link_bearing_deg=case.bearing_deg, earth_radius_km=case.earth_radius_km)
    coordinates = GeocentricParameterizedIonosphere3DProvider(smooth.provider, **common)

    def link(p):
        return coordinates.derive_link_coordinates(*ecef_to_geocentric(p, case.earth_radius_km))

    # Finite-difference Jacobian is essential: link x/y are surface-arc
    # coordinates, not an ENU basis at the elevated bubble centre.
    h = 0.001  # km (1 m)
    jac = np.column_stack([(link(center + h * np.eye(3)[i]) -
                            link(center - h * np.eye(3)[i])) / (2. * h)
                           for i in range(3)])
    _, b_ecef = smooth._magnetic_field(center, t=case.medium_time_s)
    b_link = jac @ np.asarray(b_ecef, dtype=float)
    b_link /= np.linalg.norm(b_link)
    geomag = {"dip_deg": float(np.degrees(np.arcsin(-b_link[2]))),
              "decl_deg": float(case.bearing_deg + np.degrees(np.arctan2(b_link[1], b_link[0]))),
              "link_bearing_deg": float(case.bearing_deg)}
    center_link = link(center)
    params = {"enable": True, "delta_max": float(delta_max),
              "x0_km": float(center_link[0]), "y0_km": float(center_link[1]),
              "z0_km": float(center_link[2]), "sigma_perp_km": 50.,
              "sigma_para_km": 150., "bottomside_height_km": 200.,
              "bottomside_transition_km": 20.}
    provider = GeocentricParameterizedIonosphere3DProvider(
        smooth.provider, **common, bubble_params=params, geomag=geomag)
    _, model = controlled_model(provider=provider)
    model.plasma_coefficient = PH_C
    original_field = model._magnetic_field

    def matched_field(self, point, t=0.):
        gyro, direction = original_field(point, t=t)
        return gyro * (PH_G / GYRO_MHZ_PER_T), direction

    model._magnetic_field = MethodType(matched_field, model)
    meta = {"center_ecef_km": center.tolist(), "center_link_km": center_link.tolist(),
            "axis_link": b_link.tolist(), "jacobian_link_per_ecef": jac.tolist(),
            "axis_convention": "center-local ECEF magnetic field mapped by Jacobian; fixed link-frame axis",
            "bubble": params, "geomag": geomag, "plasma_coefficient_si": PH_C,
            "gyro_mhz_per_t": PH_G, "earth_radius_km": case.earth_radius_km}
    return case, model, smooth, meta


def trace_part(index, delta_max=0.05, output_dir=OUT):
    """Reintegrate an accepted physical source state through the new medium."""
    if not 0 <= index < 9:
        raise ValueError("ray index must be in [0, 8]")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    case, model, smooth, meta = bubble_model(delta_max=delta_max)
    frozen = frozen_fullpath_contract()
    with np.load(S4Y_OUT / f"rays_projected_o_smooth_part{index}.npz", allow_pickle=False) as src:
        position = src["launch_position"].copy()
        source_k = src["launch_k"].copy()
        rx_center = src["rx_center"].copy()
    if not np.allclose(rx_center, frozen["rx"]["center_ecef_km"], rtol=0., atol=1e-11):
        raise ValueError("source and fixed receiver contract mismatch")
    # At the ground source the 200 km bottomside gate makes bubble Ne equal
    # to smooth Ne at floating-point precision; verify before reusing source.
    nb = model.provider.get_Ne_ecef(position, case.earth_radius_km, t=case.medium_time_s)
    ns = smooth.provider.get_Ne_ecef(position, case.earth_radius_km, t=case.medium_time_s)
    if not np.isclose(nb, ns, rtol=1e-12, atol=1e-9):
        raise ValueError("bubble changed the frozen physical source medium")
    state, correction, ok = project_dispersion_ah3d_ecef(
        np.r_[position, source_k, 0.], model, t=case.medium_time_s)
    if not ok or np.linalg.norm(state[3:6] - source_k) > 1e-8:
        raise ValueError("bubble changed the fixed projected source wavevector")
    ray = trace_to_plane(model, state[:3], state[3:6], rx_center,
        frozen["rx"]["basis_ecef"][:, 0], max_path_km=1000., direction=1,
        max_step_km=.5, medium_time_s=case.medium_time_s)
    if ray["termination_status"] != "receiver_plane_crossed":
        raise RuntimeError(f"bubble ray {index} terminated: {ray['termination_status']}")
    keys = ("path_km", "trajectory_ecef_km", "wavevector_ecef_rad_km", "group_time_s",
            "action_rad", "max_normalized_dispersion_residual", "endpoint_ecef_km")
    tag = "bubble" if delta_max == 0.05 else "bubble_zero"
    part = output_dir / f"rays_projected_o_{tag}_part{index}.npz"
    np.savez_compressed(part, **{key: ray[key] for key in keys},
                        launch_position=position, launch_k=state[3:6],
                        rx_center=rx_center, max_step_km=.5,
                        bubble_metadata_json=json.dumps(meta, sort_keys=True))
    print("S5B_RAY_COMPLETE", index, "path_km", float(ray["path_km"][-1]),
          "projection_correction", correction, flush=True)


def check_density(output_dir=OUT):
    """Compare scalar Provider and vector sampling on ground, path, and 3-D points."""
    from .ecef_tid05_corrected import _batch_ne

    case, model, smooth, meta = bubble_model()
    _, zero, _, _ = bubble_model(delta_max=0.)
    with np.load(S4Y_OUT / "rays_projected_o_smooth_part0.npz", allow_pickle=False) as f:
        trajectory = f["trajectory_ecef_km"].copy()
        source = f["launch_position"].copy()
        receiver = f["rx_center"].copy()
    body = frozen_fullpath_contract()["body"]["center_ecef_km"]
    center = np.asarray(meta["center_ecef_km"])
    rng = np.random.default_rng(431)
    points = np.vstack((trajectory[::12], [source, source+[1.e-6, 0., 0.], receiver, body, center],
                        center+rng.uniform(-150., 150., (400, 3)),
                        np.asarray(body)+rng.uniform(-2., 2., (100, 3))))
    scalar = np.array([model.provider.get_Ne_ecef(p, case.earth_radius_km, t=case.medium_time_s)
                       for p in points])
    vector = _batch_ne(case, model.provider, points)
    base = np.array([smooth.provider.get_Ne_ecef(p, case.earth_radius_km, t=case.medium_time_s)
                     for p in points])
    zero_scalar = np.array([zero.provider.get_Ne_ecef(p, case.earth_radius_km, t=case.medium_time_s)
                            for p in points])
    peak = float(np.max(base))
    error = float(np.max(np.abs(vector-scalar))/peak)
    zero_error = float(np.max(np.abs(zero_scalar-base))/peak)
    axis_error = float(np.linalg.norm(model.provider.components[0]._b_hat - meta["axis_link"]))
    result = {"sample_count": len(points), "sample_sets": ["full smooth trajectory", "source and receiver",
              "near source tangent degeneracy", "local scattering window", "3-D bubble and bottomside"],
              "peak_sampled_smooth_Ne_m3": peak, "batch_scalar_max_abs_over_peak": error,
              "zero_scalar_max_abs_over_peak": zero_error, "axis_difference": axis_error,
              "pass": bool(error <= 1e-10 and zero_error <= 1e-10 and axis_error <= 1e-10)}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "density_checks.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print("S5B_DENSITY", json.dumps(result), flush=True)
    if not result["pass"]:
        raise AssertionError("S5b density verification failed")
    return result


def assemble_rays(allow_fresh_legacy_parts=False, output_dir=OUT):
    """Assemble independently integrated parts for the existing beam interface."""
    from .ecef_tid05_corrected import _batch_ne

    output_dir = Path(output_dir)
    case, model, smooth, meta = bubble_model()
    manifest = output_dir / "bubble_model.json"
    if not manifest.exists() or json.loads(manifest.read_text(encoding="utf-8")) != meta:
        raise ValueError("the saved run manifest does not match the current bubble model")
    with np.load(S4Y_OUT / "rays_smooth.npz", allow_pickle=False) as f:
        arrays = {k: f[k].copy() for k in f.files}
    names = ("path_km", "trajectory_ecef_km", "wavevector_ecef_rad_km", "group_time_s",
             "action_rad", "max_normalized_dispersion_residual")
    rows = []
    for i in range(9):
        part = output_dir / f"rays_projected_o_bubble_part{i}.npz"
        log = (output_dir / f"ray_{i}.log").read_text(encoding="utf-8")
        with np.load(part, allow_pickle=False) as f, np.load(
                S4Y_OUT / f"rays_projected_o_smooth_part{i}.npz", allow_pickle=False) as reference:
            if (f"S5B_RAY_COMPLETE {i} " not in log or
                    not np.allclose(f["launch_position"], reference["launch_position"], rtol=0, atol=1e-11) or
                    not np.allclose(f["launch_k"], reference["launch_k"], rtol=0, atol=1e-8) or
                    not np.allclose(f["rx_center"], reference["rx_center"], rtol=0, atol=1e-11) or
                    float(f["max_step_km"]) != .5):
                raise ValueError(f"ray {i} does not match the fixed source and receiver contract")
            if "bubble_metadata_json" in f:
                if json.loads(str(f["bubble_metadata_json"])) != meta:
                    raise ValueError(f"ray {i} has a different bubble model")
                metadata_source = "per-part model metadata"
            else:
                # Parts 0-5 were freshly launched before the metadata field was
                # added in this session. They are accepted only by explicit
                # one-off request and the original run manifest/log ordering.
                log_path = output_dir / f"ray_{i}.log"
                if (not allow_fresh_legacy_parts or i > 5 or
                        min(log_path.stat().st_mtime_ns, part.stat().st_mtime_ns) < manifest.stat().st_mtime_ns):
                    raise ValueError(f"ray {i} lacks per-part metadata and is not eligible for reuse")
                metadata_source = "same-session manifest and fresh completion log (early part)"
            for key in names:
                arrays[f"ray_{i}_{key}"] = f[key].copy()
            points = f["trajectory_ecef_km"]
            base = _batch_ne(case, smooth.provider, points)
            actual = _batch_ne(case, model.provider, points)
            peak = float(np.max(base))
            max_change = float(np.max(np.abs(base-actual))/peak)
            if max_change < 1e-6:
                raise ValueError(f"ray {i} did not encounter the bubble background")
            rows.append({"index": i, "provenance": "fresh full-path integration", "metadata_source": metadata_source,
                         "points": len(points),
                         "path_km": float(f["path_km"][-1]), "peak_normalized_density_change": max_change,
                         "max_normalized_dispersion_residual": float(f["max_normalized_dispersion_residual"])})
    np.savez_compressed(output_dir / "rays_bubble.npz", **arrays)
    with np.load(output_dir / "rays_projected_o_bubble_zero_part0.npz", allow_pickle=False) as zero, np.load(
            S4Y_OUT / "rays_projected_o_smooth_part0.npz", allow_pickle=False) as smooth_ray:
        zp, sp = zero["path_km"], smooth_ray["path_km"]
        common = zp[zp <= sp[-1]]
        xyz0 = np.column_stack([np.interp(common, zp, zero["trajectory_ecef_km"][:, j]) for j in range(3)])
        xyz1 = np.column_stack([np.interp(common, sp, smooth_ray["trajectory_ecef_km"][:, j]) for j in range(3)])
        zero_compare = {"max_position_difference_km": float(np.max(np.linalg.norm(xyz0-xyz1, axis=1))),
                        "endpoint_difference_km": float(np.linalg.norm(zero["endpoint_ecef_km"]-smooth_ray["endpoint_ecef_km"])),
                        "path_length_difference_km": float(zp[-1]-sp[-1]),
                        "group_time_difference_s": float(zero["group_time_s"][-1]-smooth_ray["group_time_s"][-1])}
    result = {"rays": rows, "zero_depletion_vs_smooth": zero_compare,
              "zero_control_provenance": "fresh full-path integration"}
    (output_dir / "rays_summary.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print("S5B_ASSEMBLED", len(rows), "zero_control", zero_compare, flush=True)
    return result


def case_model(name, frequency_mhz):
    if name != "bubble" or frequency_mhz != 8.:
        raise ValueError("S5b supports the fixed bubble scenario at 8 MHz")
    case, model, _, meta = bubble_model()
    return case, model, meta


def build_beam(source_grid=51, beam_tag="", max_spacing_m=200., output_dir=OUT):
    from .s4y_fullpath import build_full_path
    return build_full_path("bubble", source_grid=source_grid, beam_tag=beam_tag,
                           max_spacing_m=max_spacing_m, data_dir=output_dir, model_factory=case_model)


def run_window(grid=101, slices=480, source_grid=51, beam_tag="", strength=.05,
               span_sigma=6., with_split=False, output_dir=OUT):
    from .s4y_fullpath import run_case
    return run_case("bubble", grid=grid, slices=slices, source_grid=source_grid,
                    beam_tag=beam_tag, strength=strength, span_sigma=span_sigma,
                    with_split=with_split, data_dir=output_dir,
                    output_dir=output_dir, model_factory=case_model)


def run_controls(workers=2, output_dir=OUT):
    """Run the existing S4y numerical budget controls for the bubble case."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs = {
        "transverse": [["--window", "--grid", "51", "--slices", "480"]],
        "longitudinal": [["--window", "--grid", "101", "--slices", "240"]],
        "longitudinal_fine": [["--window", "--grid", "51", "--slices", "960"]],
        "split": [["--window", "--grid", "51", "--slices", "480", "--with-split"]],
        "span": [["--window", "--grid", "51", "--slices", "640", "--span-sigma", "8"]],
        "source": [["--source-control"]],
        "zero_scatter": [["--window", "--grid", "101", "--slices", "2", "--strength", "0"]],
        "beam_fine": [["--beam", "--max-spacing-m", "100", "--beam-tag", "_fine"],
                      ["--window", "--beam-tag", "_fine"]],
    }
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def execute(item):
        name, commands = item
        with (output_dir / f"control_{name}.log").open("w", encoding="utf-8") as log:
            for arguments in commands:
                proc = subprocess.run([sys.executable, "-u", "-m", "ray_wave_oneway.s5b_background"] + arguments +
                                      ["--output-dir", str(output_dir)],
                                      stdout=log, stderr=subprocess.STDOUT, env=env, check=False)
                if proc.returncode:
                    raise RuntimeError(f"control {name} exited {proc.returncode}; see control_{name}.log")
        return name

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(execute, item) for item in jobs.items()]
        for future in as_completed(futures):
            print("S5B_CONTROL_COMPLETE", future.result(), flush=True)


def launch_rays(workers=3, output_dir=OUT):
    """Run full-path ray parts in isolated processes and retain individual logs."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _, _, _, meta = bubble_model()
    manifest = output_dir / "bubble_model.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != meta:
        raise ValueError("existing bubble output has a different physical model")
    manifest.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def run_one(i):
        part = output_dir / f"rays_projected_o_bubble_part{i}.npz"
        if part.exists():
            with np.load(part, allow_pickle=False) as saved:
                with np.load(S4Y_OUT / f"rays_projected_o_smooth_part{i}.npz", allow_pickle=False) as src:
                    matches = ("bubble_metadata_json" in saved and
                        json.loads(str(saved["bubble_metadata_json"])) == meta and
                        np.allclose(saved["launch_position"], src["launch_position"], rtol=0, atol=1e-11) and
                        np.allclose(saved["launch_k"], src["launch_k"], rtol=0, atol=1e-8) and
                        np.allclose(saved["rx_center"], src["rx_center"], rtol=0, atol=1e-11))
                if (not matches or float(saved["max_step_km"]) != .5 or len(saved["path_km"]) < 2
                        or not np.all(np.isfinite(saved["trajectory_ecef_km"]))):
                    raise ValueError(f"saved ray does not match S5b model/source/receiver/step: {part}")
            return i, "reused"
        with (output_dir / f"ray_{i}.log").open("w", encoding="utf-8") as log:
            process = subprocess.run([sys.executable, "-u", "-m", "ray_wave_oneway.s5b_background", "--ray", str(i),
                                      "--output-dir", str(output_dir)],
                                     stdout=log, stderr=subprocess.STDOUT, env=env, check=False)
        if process.returncode:
            raise RuntimeError(f"ray {i} failed with exit code {process.returncode}; see ray_{i}.log")
        return i, "fresh"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_one, i) for i in range(9)]
        for future in as_completed(futures):
            i, provenance = future.result()
            print("S5B_RAY_STATUS", i, provenance, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ray", type=int)
    group.add_argument("--all", action="store_true")
    group.add_argument("--check-density", action="store_true")
    group.add_argument("--assemble", action="store_true")
    group.add_argument("--beam", action="store_true")
    group.add_argument("--window", action="store_true")
    group.add_argument("--source-control", action="store_true")
    group.add_argument("--controls", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--zero", action="store_true", help="trace the zero-depletion control")
    parser.add_argument("--grid", type=int, default=101)
    parser.add_argument("--slices", type=int, default=480)
    parser.add_argument("--source-grid", type=int, default=51)
    parser.add_argument("--beam-tag", default="")
    parser.add_argument("--max-spacing-m", type=float, default=200.)
    parser.add_argument("--strength", type=float, default=.05)
    parser.add_argument("--span-sigma", type=float, default=6.)
    parser.add_argument("--with-split", action="store_true")
    parser.add_argument("--allow-fresh-legacy-parts", action="store_true",
                        help="only for the initial S5b session's logged parts 0-5")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args(argv)
    if args.all:
        launch_rays(args.workers, args.output_dir)
    elif args.check_density:
        check_density(args.output_dir)
    elif args.assemble:
        assemble_rays(args.allow_fresh_legacy_parts, args.output_dir)
    elif args.beam:
        build_beam(args.source_grid, args.beam_tag, args.max_spacing_m, args.output_dir)
    elif args.window:
        run_window(args.grid, args.slices, args.source_grid, args.beam_tag, args.strength,
                   args.span_sigma, args.with_split, args.output_dir)
    elif args.source_control:
        from .s4y_fullpath import compare_source_sampling
        compare_source_sampling("bubble", data_dir=args.output_dir, model_factory=case_model)
    elif args.controls:
        run_controls(args.workers, args.output_dir)
    else:
        trace_part(args.ray, delta_max=0. if args.zero else .05, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
