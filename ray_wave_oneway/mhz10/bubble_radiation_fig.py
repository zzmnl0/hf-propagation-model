"""Diagnostic views of the frozen reference's radiation, in physical angular units."""
import argparse
import csv
import json
from pathlib import Path
import time

from contourpy import contour_generator
import numpy as np
from scipy.optimize import brentq, minimize_scalar

from . import art
from .angular import geographic, unit
from .bubble_radiation import FourierSource, MODES, ROOT, Radiation, guides, optimize_peak, refined_peaks, viewing
from .link import fetch


def angular_chart(az, el, basis):
    q = viewing(az, el)
    return q[..., [1, 2, 0]] @ basis


def project(direction, basis):
    x, y, z = np.moveaxis(np.asarray(direction) @ basis.T, -1, 0)
    return np.column_stack((np.rad2deg(np.arctan2(x, z)),
                            np.rad2deg(np.arcsin(np.clip(y, -1, 1)))))


def reference_tangent(ref, base):
    u_ref = base[1] if abs(base[0] @ ref) > .99 else base[0]
    u = unit(u_ref - ref * (u_ref @ ref))
    return np.stack((u, np.cross(ref, u), ref))


def db(power, zero=1.):
    return 10 * np.log10(np.maximum(power / zero, np.finfo(float).tiny))


def measure_width(angles, intensity):
    k = np.flatnonzero(np.isclose(angles, 0.))[0]
    limit = intensity[k] / 2
    sides = []
    for side, support in ((-1., np.arange(k, -1, -1)), (1., np.arange(k, len(angles)))):
        ids = support[np.flatnonzero(intensity[support] < limit)]
        if not len(ids):
            return None
        j = ids[0]
        i = j - int(side)
        t = (limit - intensity[j]) / (intensity[i] - intensity[j])
        sides.append(angles[j] + (angles[i] - angles[j]) * t)
    return float(np.diff(sides)[0])


def json_list(a):
    return a.tolist() if isinstance(a, np.ndarray) else a.item()


def table(path, header, matrix):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(matrix)


def run_angle_scan(models, out, comparison=None, fixed_pol=None):
    start = time.monotonic()
    highest = models[5]
    basis = highest["freeze_basis"]
    coarse = Radiation(highest, FourierSource(highest, 500.))
    # Two spatial refinements use the same underlying AH3D ray-bundle solution.
    fit = Radiation(highest, FourierSource(highest, 250.))
    # Feed global-grid maxima into the same search as the phase-matching candidates.
    az = np.linspace(-180., 180., 73)
    el = np.linspace(-90., 90., 37)
    az2, el2 = np.meshgrid(az, el)
    globe_dir = angular_chart(az2, el2, basis)
    globe, globe_bound, _ = coarse.evaluate(globe_dir, return_details=True)
    print("sphere scan", time.monotonic() - start, flush=True)
    assert np.all(np.isfinite(globe)) and np.min(globe) >= 0.
    candidates = guides(highest, coarse.eps)
    for objective in (*[globe[..., m] for m in range(2)], globe.sum(axis=-1)):
        at = np.unravel_index(objective.argmax(), objective.shape)
        candidates.append(dict(direction=globe_dir[at]))
    seek = Radiation(highest, FourierSource(highest,500.,mode_order=12))
    near = refined_peaks(seek, candidates)
    probes = np.array([x[2] for x in near])
    power = fit.evaluate(probes)
    p_peak, peak = optimize_peak(fit, probes[power.sum(axis=1).argmax()])
    x_strength, x_peak = optimize_peak(fit, probes[power[:,1].argmax()], mode=1)
    near.append((x_strength,1,x_peak))
    assert np.isfinite(p_peak) and p_peak > 0.
    print("peak scan", time.monotonic() - start, p_peak, project(peak, basis)[0], flush=True)
    full_mode_source = Radiation(highest, FourierSource(highest,250.,mode_order=int(highest["mode_degree"])))
    print("peak with all retained PE modes",full_mode_source.evaluate(peak[None])[0],flush=True)
    radii = np.array([.20, .30, .50])
    phis = np.linspace(0, 360, 361)
    phi, theta = np.meshgrid(phis, radii)
    ring = viewing(phi, 90. - theta)
    ring_ref = fit.evaluate(ring @ basis)
    print("reference-axis rings",time.monotonic()-start,np.ptp(db(ring_ref.sum(-1)),axis=1),flush=True)
    guide_v = np.array([q["direction"] for q in candidates])
    guide_power = fit.evaluate(guide_v)
    peak_cut = np.unique(np.round(np.r_[np.arange(-.6, .60001, .004),
                                      np.arange(-180., 180.001, 2.)], 9))
    spacing = np.deg2rad(peak_cut)[:, None, None]
    def local_maps(direction):
        tangent = reference_tangent(direction, basis)
        sub = np.cos(spacing) * direction + np.sin(spacing) * tangent[:2]
        intensity = fit.evaluate(sub)
        widths = [measure_width(peak_cut, curve) for curve in intensity.sum(axis=-1).T]
        limits = [min(30., max(.08, 2.1 * width)) if width is not None else .4 for width in widths]
        hu, hv = [np.linspace(-radius, radius, 61) for radius in limits]
        up, vp = np.meshgrid(np.tan(np.deg2rad(hu)), np.tan(np.deg2rad(hv)))
        directions = unit(direction + up[..., None] * tangent[0] + vp[..., None] * tangent[1])
        grid = fit.evaluate(directions)
        return tangent, sub, intensity, widths, hu, hv, directions, grid

    tangent, cut_dirs, cuts, widths, hu, hv, local_dirs, peak_grid = local_maps(peak)
    strongest_grid = np.unravel_index(peak_grid.sum(-1).argmax(), peak_grid.shape[:2])
    if peak_grid[strongest_grid].sum() > p_peak * (1. + 1.e-5):
        p_peak, peak = optimize_peak(fit, local_dirs[strongest_grid])
        tangent, cut_dirs, cuts, widths, hu, hv, local_dirs, peak_grid = local_maps(peak)
    p_mode = fit.evaluate(peak[None])[0]
    np.testing.assert_allclose(p_peak, p_mode.sum(), rtol=1.e-8)
    ring_peak = fit.evaluate(ring @ tangent)
    np.testing.assert_allclose(ring_peak[:, 0], ring_peak[:, -1], rtol=1.e-7, atol=p_peak * 1.e-12)
    np.testing.assert_allclose(ring_ref[:, 0], ring_ref[:, -1], rtol=1.e-7, atol=p_peak * 1.e-12)
    print("circles and spherical cross-sections", time.monotonic() - start, flush=True)
    np.savez_compressed(
        out / "sampling_stage.npz", map_az=az, map_el=el, globe=globe, globe_bound=globe_bound,
        hu=hu, hv=hv, peak_grid=peak_grid, peak=p_peak, peak_candidates=probes, peak_power=p_mode,
        peak_dir=peak, peak_coords=project(peak, basis)[0], peak_u_v_widths=np.array(widths, dtype=float),
        path_dir=project(guide_v,basis), path_power=guide_power, cut_angle=peak_cut, cuts=cuts,
        scan_radii=radii, scan_phi=phis, ring_peak=ring_peak, ring_ref=ring_ref,
        rcs_scale=4 * np.pi / fit.s_inc,
    )
    print("frozen-medium grids complete", time.monotonic() - start, flush=True)
    near_directions = np.vstack([peak[None], probes, cut_dirs[::7].reshape(-1, 3), ring[0, ::20] @ tangent,
                                 guide_v, basis, -basis])
    oblique = viewing(np.arange(0., 360., 5.), np.repeat(-30., 72)) @ basis
    rings_exact = (ring[:, ::45] @ basis).reshape(-1, 3)
    exact_dirs = np.vstack((peak[None], rings_exact, -basis[2][None], basis[:2]))
    check_directions = np.vstack([near_directions, oblique, exact_dirs])
    p0, _, _ = coarse.evaluate(check_directions, return_details=True)
    p1 = fit.evaluate(check_directions)
    small_degree = Radiation(models[3], FourierSource(models[3], 250.))
    p3 = small_degree.evaluate(check_directions)
    tight = Radiation(highest, FourierSource(highest, 125., 7))
    p2, triangle2, rates = tight.evaluate(check_directions, return_details=True)
    p_exact_modes = full_mode_source.evaluate(exact_dirs)
    full_check = np.full_like(p2,np.nan)
    full_check[-len(exact_dirs):] = p_exact_modes
    long_fade = Radiation(highest, FourierSource(highest, 250., fade_m=65000.))
    p_pad = long_fade.evaluate(check_directions)
    p_cmp = None
    if comparison is not None:
        short = Radiation(comparison, FourierSource(comparison, 250.))
        p_cmp = short.evaluate(check_directions)
    p_center = None
    if fixed_pol is not None:
        centered = Radiation(fixed_pol, FourierSource(fixed_pol, 250.))
        p_center = centered.evaluate(check_directions)
    print("convergence scan", time.monotonic() - start, flush=True)
    trace = project(check_directions, basis)
    rear = check_directions @ basis[2] < -0.5
    apply_tail = np.linalg.norm(check_directions + basis[2], axis=-1) < 1.e-6
    strong = p2.sum(-1) > 1.e-4 * p_peak
    maxdb = lambda p: float(db(p[rear].sum(-1).max(), p_peak))
    span_db = lambda p: float(np.max(abs(db(p.sum(-1)[strong] / p2.sum(-1)[strong]))))
    geo = geographic(peak, np.eye(3), highest["origin_km"])
    pos_scale = 4 * np.pi / fit.s_inc
    summary = dict(
        assumptions="Paired full-potential forward PE. Local O-mode polarization. Source (epsilon_B-epsilon_A)E_B radiates into lossless frozen A medium.",
        paired_pe_source=str(highest.get("pe_source","")),
        frequency_hz=10.e6, ne_reference_m3=highest["ne_m3"], B_reference_ecef_T=highest["b_ecef_T"],
        reference_s_km=highest["axis_path_km"], reference_ecef_km=highest["origin_km"],
        incident_center_W_m2=fit.s_inc, min_volume_jacobian=highest["minimum_volume_jacobian"],
        source_range_km=highest["s_m"][[0, -1]] * .001, taper_used_km=highest["fade_m"] * .001,
        fitted_material_factors_by_degree={i:{k:models[i][k] for k in (
            "factor_gaussian_rms","factor_actual_rms","factor_gaussian_l1","factor_actual_l1")} for i in (3,5)},
        transverse_modes=dict(map_total_degree=24,full_total_degree=int(highest["mode_degree"]),
                              initial_peak_search_degree=12,
                              tail_rms=highest["modal_tail_24_rms"],
                              test_direction_count=len(exact_dirs),
                              difference_W_sr_at_peak=p_exact_modes[0]-p1[-len(exact_dirs)],
                              max_ring_modal_difference_dB=np.max(abs(db(
                                  p_exact_modes[1:-3].sum(axis=-1) /
                                  p1[-len(exact_dirs)+1:-3].sum(axis=-1)))),
                              max_ring_modal_difference_by_mode_dB=np.max(abs(db(
                                  p_exact_modes[1:-3] /
                                  p1[-len(exact_dirs)+1:-3])),axis=0),
                              checked_antipodal_W_sr=p_exact_modes[-3]),
        peak_W_sr=p_peak, peak_mode_W_sr=p_mode, peak_equivalent_m2=pos_scale * p_peak,
        peak_direction_ECEF=peak, peak_direction_UVS=peak @ basis.T,
        peak_geographic_azimuth_elevation_deg=geo, charts_peak_az_el_deg=project(peak, basis)[0],
        peak_normal_half_power_widths_deg=widths,
        lobe_candidates=[
            dict(mode=MODES[m], power_W_sr=fit.evaluate(v[None])[0, m],
                 angle_deg=project(v, basis)[0], direction_ecef=v)
            for _, m, v in near
        ],
        relative_ring_cut_peak_dB=np.ptp(db(ring_peak.sum(-1)), axis=1),
        relative_ring_cut_axis_dB=np.ptp(db(ring_ref.sum(-1)), axis=1),
        scanned_strong_directions=int(strong.sum()),
        largest_intensity_change_dB_over_minus40dB_directions=dict(
            panels_500m=span_db(p0), panels_250m=span_db(p1),
            material_factor_degree_three=span_db(p3), wide_endpoint_fade=span_db(p_pad)),
        numerical_rear_samples=int(rear.sum()),
        rear_sample_peak_dB_125m=maxdb(p2), rear_sample_power_triangle_upper_dB=maxdb(triangle2),
        rear_sample_peak_dB_250m=maxdb(p1), rear_sample_peak_dB_500m=maxdb(p0),
        rear_sample_peak_dB_wide_taper=maxdb(p_pad),
        antipodal_axis_W_sr=p2[apply_tail],
        antipodal_phase_rate_range_rad_m=rates[apply_tail],
        angular_sample_counts=dict(global_map=int(az2.size), centered_ring=int(len(phis)), zoom_mesh_cells=hu.size*hv.size),
        comparison=dict(strong_difference_dB=span_db(p_cmp), rear_sample_peak_dB=maxdb(p_cmp))
        if p_cmp is not None else None,
        fixed_polarization_comparison=dict(strong_difference_dB=span_db(p_center),
                                          rear_sample_peak_dB=maxdb(p_center),
                                          source_weighted_rms=highest["center_polarization_source_rms"])
        if p_center is not None else None,
        adiabatic_reconstruction_fallback=dict(
            quadrature_nodes=highest["gaussian_momentum_fallback_nodes"],
            max_beam_relative_amplitude=highest["gaussian_momentum_fallback_relative_amplitude"],
            source_l1_fraction=highest["gaussian_momentum_fallback_source_l1_fraction"],
        ),
        final_zoom_grid_peak_ratio=peak_grid.sum(-1).max()/p_peak,
    )
    output = dict(
        map_az=az, map_el=el, globe=globe, globe_bound=globe_bound, hu=hu, hv=hv, peak_grid=peak_grid,
        peak=p_peak, peak_power=p_mode, peak_dir=peak, peak_coords=project(peak, basis)[0],
        peak_u_v_widths=np.array(widths, dtype=float), path_dir=project(guide_v, basis), path_power=guide_power,
        cut_angle=peak_cut, cuts=cuts, scan_radii=radii, scan_phi=phis, ring_peak=ring_peak, ring_ref=ring_ref,
        check_az_el=trace, check_power_125m=p2, check_power_250m=p1, check_power_500m=p0,
        check_power_factor3=p3, check_power_fade65km=p_pad, check_power_allmodes=full_check,
        check_upper_estimate=triangle2, check_carrier_rate=rates, check_ecef=check_directions,
        rcs_scale=pos_scale, rear_125m=summary["rear_sample_peak_dB_125m"],
    )
    if p_cmp is not None:
        output["check_power_comparison"] = p_cmp
    if p_center is not None:
        output["check_power_fixed_polarization"] = p_center
    np.savez_compressed(out / "angles.npz", **output)
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, default=json_list, indent=2) + "\n", encoding="utf-8")
    return summary


def refine_report(model, out):
    d = fetch(out / "angles.npz")
    summary_path = out / "summary.json"
    info = json.loads(summary_path.read_text(encoding="utf-8"))
    if "k_Hz" in info:
        info["frequency_hz"] = info.pop("k_Hz")
    basis = model["freeze_basis"]
    tight = Radiation(model, FourierSource(model, 125., 7))
    directions = d["check_ecef"]
    power, upper, rate = (d[k] for k in ("check_power_125m","check_upper_estimate","check_carrier_rate"))
    assert np.min(upper - power) >= -float(d["peak"]) * 1.e-12
    d["check_upper_estimate"] = upper
    d["check_carrier_rate"] = rate
    rear = directions @ basis[2] < -.5
    info["rear_sample_integral_upper_dB_125m"] = float(
        db(upper[rear].sum(axis=-1).max(), d["peak"]))
    info["antipodal_integral_upper_dB_125m"] = float(
        db(upper[np.linalg.norm(directions + basis[2], axis=1).argmin()].sum(), d["peak"]))
    # Use the additional twofold refinement at the reported peak and far directions.
    edge = np.flatnonzero(rear)
    pole = np.linalg.norm(directions + basis[2], axis=1).argmin()
    rear_best = edge[power[edge].sum(axis=-1).argmax()]
    test = np.vstack([d["peak_dir"], basis, -basis, directions[rear_best][None]])
    finer = Radiation(model, FourierSource(model, 62.5, 7))
    exact, exact_upper, intervals = finer.evaluate(test, return_details=True)
    info["peak_refinement_62m_W_sr"] = exact[0]
    info["refinement_62m_peak_relative_power_difference"] = (
        exact[0].sum() / float(d["peak"]) - 1.)
    info["refinement_62m_antipodal_W_sr"] = exact[-2]
    info["refinement_62m_antipodal_integral_upper_dB"] = float(db(exact_upper[-2].sum(), d["peak"]))
    info["refinement_62m_largest_rear_sample_W_sr"] = exact[-1]
    info["refinement_62m_antipodal_phase_rate_rad_m"] = intervals[-2]
    info["refinement_62m_antipodal_nonstationary"] = bool(
        np.all((intervals[-2, :, 0] > 0.) | (intervals[-2, :, -1] < 0.)))
    np.testing.assert_allclose(test[-2], directions[pole], rtol=0., atol=1.e-6)
    del finer
    u, v = (np.deg2rad(d[k]) for k in ("hu", "hv"))
    uq, vq = np.meshgrid(u, v)
    density = ((1. + np.tan(uq)**2) * (1. + np.tan(vq)**2) /
               (1 + np.tan(uq)**2 + np.tan(vq)**2)**1.5)
    cap = np.trapezoid(np.trapezoid(d["peak_grid"] * density[..., None], u, axis=1), v, axis=0)
    info["peak_local_map_capture_W_by_mode"] = cap
    info["peak_local_map_u_v_bounds_deg"] = [[d["hu"][0], d["hu"][-1]], [d["hv"][0], d["hv"][-1]]]
    info["peak_local_map_area_sr"] = np.trapezoid(np.trapezoid(density, u, axis=1), v)
    tangent = reference_tangent(d["peak_dir"], basis)
    widths = []
    refined_widths = []
    axis = d["cut_angle"]
    for j, t in enumerate(tangent[:2]):
        shift = np.deg2rad(axis)
        values = d["cuts"][:, j].sum(axis=-1) - d["peak"] / 2
        cluster = []
        for side in (-1., 1.):
            order = np.flatnonzero(axis * side >= 0)
            if side < 0:
                order = order[::-1]
            crossings = np.flatnonzero(values[order] < 0)
            if not len(crossings):
                break
            i = crossings[0]
            def get(a):
                direction = np.cos(a) * d["peak_dir"] + np.sin(a) * t
                return tight.evaluate(direction[None]).sum() - d["peak"] / 2
            lower, upper = sorted(shift[order[i - 1:i + 1]])
            if get(lower) * get(upper) > 0.:
                lower, upper = sorted(shift[order[max(0, i-2):min(len(order), i+2)][[0, -1]]])
            if get(lower) * get(upper) > 0.:
                break
            cluster.append(brentq(get, lower, upper, xtol=5.e-9))
        refined = len(cluster) == 2
        widths.append(float(np.rad2deg(cluster[1] - cluster[0])) if refined else
                      measure_width(axis, d["cuts"][:, j].sum(-1)))
        refined_widths.append(refined)
    info["peak_normal_half_power_widths_deg"] = widths
    info["peak_normal_half_power_width_fine_bracket"] = refined_widths
    d["peak_u_v_widths"] = np.array(widths, dtype=float)
    ring_stats = {}
    for name, frame in (("reference_s", basis), ("peak", tangent)):
        raw = d["ring_ref" if name == "reference_s" else "ring_peak"].sum(-1)
        extrema = []
        for j, theta in enumerate(d["scan_radii"]):
            record = {}
            for key, sign in (("peak", -1.), ("lowest", 1.)):
                ix = np.argmin(sign * raw[j])
                p_seed = d["scan_phi"][ix]
                def value(angle):
                    direction = viewing(angle, 90. - theta) @ frame
                    return db(tight.evaluate(direction[None]).sum() * d["rcs_scale"])
                optimized = minimize_scalar(lambda a: sign * value(a),
                                            bounds=(p_seed - 1., p_seed + 1.), method="bounded",
                                            options={"xatol": .002})
                record[key + "_phi_deg"] = float(optimized.x % 360)
                record[key + "_dBsm"] = float(optimized.fun * sign)
            record["peak_valley_dB"] = record["peak_dBsm"] - record["lowest_dBsm"]
            extrema.append(record)
        ring_stats[name] = extrema
    info["refined_ring_extrema_at_0p2_0p3_0p5_deg"] = ring_stats
    np.savez_compressed(out / "angles.npz", **d)
    summary_path.write_text(json.dumps(info, ensure_ascii=False, default=json_list, indent=2) + "\n",
                            encoding="utf-8")


def plot_globe(d):
    vmin, peak = -60., float(d["peak"])
    fig = art.plt.figure(figsize=(11.3, 5.45))
    a = fig.add_axes([.071, .248, .407, .61])
    im = a.pcolormesh(d["map_az"], d["map_el"], db(d["globe"].sum(-1), peak),
                      shading="nearest", cmap="viridis", vmin=vmin, vmax=0, rasterized=True)
    relative = db(d["path_power"].sum(-1), peak)
    keep = relative >= vmin
    angles = d["path_dir"][keep]
    a.scatter(angles[:, 0], angles[:, 1], s=14, marker="o", linewidths=.5, edgecolors="white",
              color="#4bc47d", zorder=3, label="自适应方向样本")
    a.scatter(*d["peak_coords"], color=art.GOLD, s=92, marker="*", edgecolors="white", linewidths=.65,
              zorder=4, label="角扫描峰值")
    a.set(xlim=(-180., 180.), ylim=(-90., 90.), xticks=np.arange(-180, 181, 60),
          yticks=np.arange(-90, 91, 30), xlabel="绕 +v 的经向角 (°)", ylabel="向 +v 的纬向角 (°)")
    a.annotate("−s", xy=(-178, 0), xytext=(-155, 14), color="white",
               arrowprops=dict(arrowstyle="-", color="white"))
    a.annotate("+s", xy=(0, 0), xytext=(16, -28), color="white",
               arrowprops=dict(arrowstyle="-", color="white"))
    far = np.flatnonzero(keep & (abs(d["path_dir"][:, 0]) > 25.))
    if len(far):
        j = far[relative[far].argmax()]
        qa, qe = d["path_dir"][j]
        a.annotate(f"另一组采样   {relative[j]:.1f} dB".replace("-", "−"),
                   xy=(qa, qe), xytext=(qa + 24., qe - 15.), color="white", fontsize=9.2,
                   arrowprops=dict(arrowstyle="-", color="white", shrinkA=4., shrinkB=4.))
    a.legend(loc="upper right", labelcolor="white")
    art.panel(a, "a", "冻结参考介质中的全天球扫描")
    b = fig.add_axes([.611, .248, .61 * 5.45 / 11.3, .61], projection="3d", computed_zorder=False)
    x, y = np.meshgrid(d["hu"], d["hv"])
    p = np.clip(db(d["peak_grid"].sum(-1), peak), -28, 0)
    b.plot_surface(x, y, p, cmap="viridis", vmin=vmin, vmax=0, rcount=61, ccount=61,
                   linewidth=0., rasterized=True, zorder=3)
    for segment in contour_generator(x=x, y=y, z=p).lines(-3.0103):
        b.plot(*segment.T, np.full(len(segment), -2.93), color=art.RED, lw=1.3, zorder=4)
    b.tick_params(axis="x", pad=5)
    b.tick_params(axis="y", pad=5)
    b.set_xlabel("u′ (°)", labelpad=11)
    b.set_ylabel("v′ (°)", labelpad=11)
    b.set_zlabel("相对峰值 (dB)", labelpad=8)
    b.set(zlim=(-28, 1.), zticks=[-24, -12, 0],
          xticks=np.round(np.linspace(d["hu"][0]*.8,d["hu"][-1]*.8,3),2),
          yticks=np.round(np.linspace(d["hv"][0]*.8,d["hv"][-1]*.8,3),2))
    for axis in (b.xaxis, b.yaxis, b.zaxis):
        axis.pane.fill = False
    b.set_box_aspect((1, .86, .58))
    b.view_init(elev=27, azim=-133)
    art.panel(b, "b", "搜索峰值附近的三维角谱")
    bar = fig.add_axes([.098, .119, .353, .026])
    cb = fig.colorbar(im, cax=bar, orientation="horizontal")
    cb.set_label("相对角扫描峰值的功率密度 (dB)")
    fig.text(.537, .054, "红线为 −3 dB 角轮廓。u′、v′ 为峰向切平面的角坐标。", fontsize=9.2, color=art.MUTED)
    art.export(fig, "bubble_radiation_sphere", axes=[a, b], row_groups=[["a", "b"]])


def plot_profiles(d):
    peak = float(d["peak"])
    fig, (a, b) = art.plt.subplots(1, 2, figsize=(11.3, 4.7))
    fig.subplots_adjust(left=.081, right=.972, bottom=.219, top=.887, wspace=.25)
    style = (art.BLUE, art.TEAL, art.RED)
    p = db(d["cuts"].sum(-1), peak)
    use = abs(d["cut_angle"]) <= .55
    below = max(-48, 5 * np.floor((p[use].min() - 2.) / 5))
    for i, (col, axis) in enumerate(zip(style[:2], ("u′", "v′"))):
        value = d["peak_u_v_widths"][i]
        a.plot(d["cut_angle"][use], p[use, i], color=col, lw=1.75,
               label=f"{axis} 全宽 {value:.3f}°" if np.isfinite(value) else f"{axis} 剖面")
    a.axhline(-3.0103, color=art.MUTED, ls="--", lw=.95)
    a.set(xlim=(-.55, .55), ylim=(below, 2), xlabel="相对峰向的偏角 (°)",
          ylabel="相对角扫描峰值的功率密度 (dB)")
    a.legend(loc="lower center", ncol=2, fontsize=9)
    art.axes_style(a)
    art.panel(a, "a", "主瓣两条正交方向剖面")
    rcs = db(d["ring_ref"].sum(-1) * d["rcs_scale"])
    upper = 5 * np.ceil((rcs.max() + 6) / 5)
    floor = max(upper - 70, 5 * np.floor((rcs.min() - 3) / 5))
    for i, col in enumerate(style):
        b.plot(d["scan_phi"], np.maximum(rcs[i], floor), color=col, lw=1.65,
               label=f"θ = {d['scan_radii'][i]:.2f}°")
    b.set(xlim=(0, 360), ylim=(floor, upper), xticks=[0, 90, 180, 270, 360],
          xlabel="绕泡心 +s 轴的方位角 φ (°)", ylabel="等效双站散射截面 (dBsm)")
    b.legend(loc="upper left", ncol=3, fontsize=9)
    art.axes_style(b)
    art.panel(b, "b", "固定离轴角的 360° 等效截面")
    message = "每条曲线按同一入射能流归一。侧后向的复积分和数值界见数据表。"
    fig.text(.082, .059, message, fontsize=9.3, color=art.MUTED)
    art.export(fig, "bubble_radiation_profiles")


def save_csv(d):
    a, e = np.meshgrid(d["map_az"], d["map_el"])
    globe = d["globe"].reshape(-1, 2)
    table(art.DATA / "bubble_radiation_sphere.csv",
          ["frozen_az_deg", "frozen_el_deg", "O_W_sr", "X_W_sr", "O_dBsm", "X_dBsm",
           "O_integral_upper_W_sr", "X_integral_upper_W_sr"],
          np.column_stack((a.ravel(), e.ravel(), globe,
                           np.where(globe > 0., db(globe * d["rcs_scale"]), np.nan),
                           d["globe_bound"].reshape(-1, 2))))
    phi, theta = np.meshgrid(d["scan_phi"], d["scan_radii"])
    rows = []
    for axis, key in (("peak", "ring_peak"), ("reference_s", "ring_ref")):
        w = d[key].reshape(-1, 2)
        rows.extend([(axis, *v) for v in np.column_stack(
            (theta.ravel(), phi.ravel(), w, db(w * d["rcs_scale"]), db(w.sum(-1) * d["rcs_scale"])))])
    table(art.DATA / "bubble_radiation_rings.csv",
          ["axis", "theta_deg", "phi_deg", "O_W_sr", "X_W_sr", "O_dBsm", "X_dBsm", "sum_dBsm"], rows)
    fields = ("check_power_125m", "check_power_250m", "check_power_500m", "check_power_factor3",
              "check_power_fade65km", "check_power_comparison", "check_power_fixed_polarization",
              "check_power_allmodes", "check_upper_estimate")
    fields = [k for k in fields if k in d]
    table(art.DATA / "bubble_radiation_check.csv",
          ["frozen_az_deg", "frozen_el_deg", "phase_rate_O_min_rad_m", "phase_rate_O_max_rad_m",
           "phase_rate_X_min_rad_m", "phase_rate_X_max_rad_m", *(
               k.removeprefix("check_") + f"_{m}_W_sr" for k in fields for m in MODES)],
          np.column_stack((d["check_az_el"], d["check_carrier_rate"].reshape(-1, 4),
                           *(d[k] for k in fields))))
    save_adaptive(d)


def save_adaptive(d):
    power = d["path_power"]
    total = power.sum(axis=-1)
    table(art.DATA / "bubble_radiation_adaptive.csv",
          ["frozen_az_deg", "frozen_el_deg", "O_W_sr", "X_W_sr", "total_W_sr", "relative_peak_dB",
           "O_relative_peak_dB", "X_relative_peak_dB"],
          np.column_stack((d["path_dir"], power, total, db(total,d["peak"]), db(power,d["peak"]))))


def render(path):
    qa = path.parent / "figure_checks"
    qa.mkdir(exist_ok=True)
    art.QA = qa
    d = fetch(path)
    plot_globe(d)
    plot_profiles(d)
    save_csv(d)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "radiation/angles.npz")
    render(parser.parse_args().results)
