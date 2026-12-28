"""Render full-path parameterized one-way AH/Maxwell cases for a stage briefing.

Reads full-path S4y products without changing them or retracing rays.  The Ne panel
is a fresh sample of the same parameterized provider in a fixed TX--RX plane.
Run from any directory: python viz/plot_oneway_stage_briefing.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ray_wave_oneway.ecef_tid_ground import _models
from ray_wave_oneway.ecef_tid05_corrected import _batch_ne
from ray_wave_oneway.ecef_ground_scatter_screen import _sample_ne

S4 = ROOT / "output2" / "ray_wave_oneway" / "s4"
OUT = ROOT / "output2" / "ray_wave_oneway" / "briefing_fullpath_20261109"
STYLES = (
    {"name": "平滑", "short": "0%", "color": "#0072B2", "marker": "o", "line": "-"},
    {"name": "TID 1%", "short": "1%", "color": "#009E73", "marker": "s", "line": "--"},
    {"name": "TID 5%", "short": "5%", "color": "#D55E00", "marker": "^", "line": "-."},
)


PARAMETER_ROWS = (
    ("反射顶高", "km", "reflection_apex_km", ".3f", 1.0),
    ("至固定 RX 面几何路长", "km", "geometric_length_including_low_layers_km", ".3f", 1.0),
    ("至固定 RX 面总群时延", "ms", "group_delay_including_low_layers_ms", ".6f", 1.0),
    ("固定 RX 面交点偏移", "km", "rx_plane_offset_km", ".3f", 1.0),
    ("RX 面交点东向分量", "km", "rx_plane_east_km", ".3f", 1.0),
    ("RX 面交点北向分量", "km", "rx_plane_north_km", ".3f", 1.0),
    ("相位来波方位角", "°", "arrival_azimuth_deg", ".3f", 1.0),
    ("相位来波仰角", "°", "arrival_elevation_deg", ".3f", 1.0),
)
RESPONSE_ROWS = (
    ("背景端口功率", "W", "power_bg_W", ".6e", 1.0),
    ("背景端口功率", "dBW", "power_bg_dBW", ".3f", 1.0),
    ("散射差分复幅模值", "W$^{1/2}$", "delta_H_abs_sqrt_W", ".6e", 1.0),
    ("散射差分场功率", "W", "power_delta_W", ".6e", 1.0),
    ("相干交叉项", "W", "power_cross_W", "+.6e", 1.0),
    ("相干总端口功率", "W", "power_total_W", ".6e", 1.0),
    ("相干总端口功率", "dBW", "power_total_dBW", ".3f", 1.0),
    ("差分 / 背景复幅模值比", "%", "r_abs", ".6f", 100.0),
    ("差分 / 背景复幅相位差", "°", "r_phase_deg", ".3f", 1.0),
    ("总端口功率调制", "%", "power_change_relative", "+.6f", 100.0),
    ("功率调制组合估计", "百分点", "relative_power_error_abs_estimate", ".6f", 100.0),
    ("差分复幅组合相对估计", "%", "delta_H_error_relative", ".6f", 100.0),
)


PHARLAP_ROWS = (
    ("完整路径三维位置 RMS", "m", "path_rms_m", ".6g", 1.0),
    ("完整路径三维位置最大差", "m", "path_max_m", ".6g", 1.0),
    ("反射顶高差", "m", "apex_height_error_m", "+.6g", 1.0),
    ("固定 RX 平面交点差", "m", "rx_plane_position_difference_m", ".6g", 1.0),
    ("完整几何路长差", "m", "rx_plane_geometric_length_difference_m", "+.6g", 1.0),
    ("完整路径群时延差", "ns", "rx_plane_group_delay_difference_us", "+.6g", 1000.0),
    ("相位来波方位差", "mdeg", "arrival_phase_az_difference_deg", "+.6g", 1000.0),
    ("相位来波仰角差", "mdeg", "arrival_phase_el_difference_deg", "+.6g", 1000.0),
)

FULL_PATH_ROWS = (
    ("地面至地面三维路径 RMS", "m", "path_rms_m", ".6g", 1.0),
    ("地面至地面三维路径最大差", "m", "path_max_m", ".6g", 1.0),
    ("球面落点差", "m", "ground_position_difference_m", ".6g", 1.0),
    ("地面至地面群时延差", "ns", "group_delay_difference_us", "+.6g", 1000.0),
    ("地面到达方位差", "mdeg", "arrival_phase_az_difference_deg", "+.6g", 1000.0),
    ("地面到达仰角差", "mdeg", "arrival_phase_el_difference_deg", "+.6g", 1000.0),
)

LOW_LAYER_ROWS = (
    ("固定 RX 面交点差", "mm", "rx_plane_position_difference_m", ".6g", 1000.0),
    ("实际球面落点差", "mm", "ground_sphere_position_difference_m", ".6g", 1000.0),
    ("固定 RX 面群时延差", "ps", "rx_plane_group_delay_difference_ps", "+.6g", 1.0),
    ("共同 RX 位置射线作用量相位差", "mrad", "rx_plane_eikonal_direct_difference_rad", "+.6g", 1000.0),
    ("RX 到达方位差", "μdeg", "arrival_phase_az_difference_deg", "+.6g", 1e6),
    ("RX 到达仰角差", "μdeg", "arrival_phase_el_difference_deg", "+.6g", 1e6),
    ("相／群方向接续的 RX 交点差", "mm", "rx_plane_phase_vs_group_extension_m", ".6g", 1000.0),
    ("RX 面交点的球面高度", "m", "full_rx_plane_height_m", ".6g", 1.0),
    ("球面落地较 RX 面新增群时延", "ns", "ground_after_rx_delay_ns", "+.6g", 1.0),
)


def _read_product(directory):
    with (directory / "summary.json").open(encoding="utf-8") as f:
        summary = json.load(f)
    with np.load(directory / "results.npz", allow_pickle=False) as npz:
        arrays = {k: np.array(npz[k]) for k in npz.files}
    return summary, arrays


def _surface(points, origin, along, side, radius):
    points = np.asarray(points)
    norm = np.linalg.norm(points, axis=-1)
    s = radius * np.arctan2(points @ along, points @ origin)
    h = norm - radius
    cross = radius * np.arcsin(np.clip((points @ side) / norm, -1.0, 1.0))
    return s, h, cross


def _complex_pair(z):
    return [float(np.real(z)), float(np.imag(z))]


def load_cases():
    directory = S4 / "s4y_fullpath"
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    cases, geometry = [], None
    for style, key, amplitude in zip(STYLES, ("smooth", "tid01", "tid05"), (0, 1, 5)):
        record = summary["cases"][key]
        result_file = directory / record["results_file"]
        with np.load(result_file, allow_pickle=False) as file:
            data = {name: file[name].copy() for name in file.files}
        tx, rx = data["source_origin_ecef_km"], data["rx_center_ecef_km"]
        radius = 6371.0
        origin = tx / np.linalg.norm(tx)
        along = rx - (rx @ origin) * origin
        along /= np.linalg.norm(along)
        side = np.cross(along, origin)
        this_geometry = {"tx": tx, "rx": rx, "radius": radius, "origin": origin,
                         "along": along, "side": side, "body": data["body_center_ecef_km"],
                         "body_basis": data["body_basis_ecef"]}
        if geometry is None:
            geometry = this_geometry
        for name in ("tx", "rx", "body", "body_basis"):
            np.testing.assert_array_equal(geometry[name], this_geometry[name])
        path, intersection = data["path_ecef_km"], data["rx_intersection_ecef_km"]
        np.testing.assert_allclose(path[0], tx, rtol=0, atol=1e-10)
        np.testing.assert_allclose(path[-1], intersection, rtol=0, atol=1e-9)
        rx_up = rx / np.linalg.norm(rx)
        assert abs((intersection - rx) @ rx_up) < 1e-8
        east = np.cross(np.array([0., 0., 1.]), rx_up)
        east /= np.linalg.norm(east)
        north = np.cross(rx_up, east)
        offset = intersection - rx
        h_bg, delta, h_total = (complex(*record[name]) for name in ("H_bg", "delta_H", "H_total"))
        np.testing.assert_allclose(h_total, h_bg + delta, rtol=1e-12, atol=1e-15)
        powers = np.array([abs(h_bg)**2, abs(delta)**2,
                           2 * np.real(np.conj(h_bg) * delta), abs(h_total)**2])
        np.testing.assert_allclose(
            powers, [record["power_components_W"][name] for name in ("bg", "delta", "cross", "total")],
            rtol=2e-12, atol=1e-17)
        for name, value in (("H_bg", h_bg), ("delta_H", delta), ("H_total", h_total)):
            np.testing.assert_allclose(value, data[name], rtol=1e-12, atol=1e-15)
        estimate = record["error_estimate"]
        e_bg, e_delta = (float(estimate[name]) for name in ("background_estimate_abs", "delta_estimate_abs"))
        assert np.all(np.isfinite([e_bg, e_delta])) and abs(h_bg) > e_bg >= 0 and e_delta >= 0
        ratio = delta / h_bg
        e_ratio = (e_delta + abs(ratio) * e_bg) / (abs(h_bg) - e_bg)
        with np.load(directory / f"rays_projected_o_{key}_part0.npz", allow_pickle=False) as ray:
            from ray_wave_oneway.pharlap_validation import arrival
            arrival_az, arrival_el = arrival(intersection, ray["wavevector_ecef_rad_km"][-1])
            np.testing.assert_allclose(ray["trajectory_ecef_km"], path, rtol=0, atol=1e-10)
        row = {
            "case": style["name"], "tid_amplitude_percent": amplitude,
            "source_summary": str((directory / "summary.json").relative_to(ROOT)),
            "source_npz": str(result_file.relative_to(ROOT)),
            "source_sampling_grid": int(record["source_grid"]), "local_wave_slices": int(record["slices"]),
            "reflection_apex_km": float(np.max(np.linalg.norm(path, axis=1)) - radius),
            "geometric_length_including_low_layers_km": float(data["path_geom_km"][-1]),
            "group_delay_including_low_layers_ms": float(data["path_group_time_s"][-1]) * 1000,
            "rx_plane_offset_km": float(np.linalg.norm(offset)),
            "rx_plane_east_km": float(offset @ east), "rx_plane_north_km": float(offset @ north),
            "arrival_azimuth_deg": arrival_az, "arrival_elevation_deg": arrival_el,
            "H_bg": _complex_pair(h_bg), "delta_H": _complex_pair(delta), "H_total": _complex_pair(h_total),
            "power_bg_W": float(powers[0]), "power_bg_dBW": float(10 * np.log10(powers[0])),
            "delta_H_abs_sqrt_W": float(abs(delta)), "power_delta_W": float(powers[1]),
            "power_cross_W": float(powers[2]), "power_total_W": float(powers[3]),
            "power_total_dBW": float(10 * np.log10(powers[3])),
            "r_abs": float(abs(ratio)), "r_phase_deg": float(np.degrees(np.angle(ratio))),
            "cross_relative": float(2 * ratio.real), "scatter_power_relative": float(abs(ratio)**2),
            "power_change_relative": float(powers[3] / powers[0] - 1),
            "H_bg_error_abs_sqrt_W": e_bg, "delta_H_error_abs_sqrt_W": e_delta,
            "delta_H_error_relative": float(estimate["delta_estimate_relative"]),
            "r_error_abs_estimate": float(e_ratio),
            "relative_power_error_abs_estimate": float(2 * e_ratio + 2 * abs(ratio) * e_ratio + e_ratio**2),
        }
        cases.append({"style": style, "metrics": row, "path": path, "intersection": intersection})
    return cases, geometry


def configure():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 12,
                         "axes.labelsize": 12, "xtick.labelsize": 10, "ytick.labelsize": 10,
                         "axes.titlesize": 14, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.fonttype": "none", "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.facecolor": "white"})


def save_figure(fig, stem):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    return fig


def _path_projection(ax, case, geo):
    path, style = case["path"], case["style"]
    s, h, _ = _surface(path, geo["origin"], geo["along"], geo["side"], geo["radius"])
    effects = [pe.Stroke(linewidth=4.5, foreground="white"), pe.Normal()]
    ax.plot(s, h, color="#17212b", lw=2.5, linestyle=style["line"],
            path_effects=effects, zorder=5)


def figure_geometry(cases, geo):
    r = geo["radius"]
    rx_s = float(_surface(geo["rx"], geo["origin"], geo["along"], geo["side"], r)[0])
    last_s = max([rx_s] + [float(_surface(c["intersection"], geo["origin"], geo["along"],
                                        geo["side"], r)[0]) for c in cases])
    s_max = last_s + 6
    s_grid, h_grid = np.meshgrid(np.linspace(0, s_max, 230), np.linspace(0, 320, 161))
    angle = s_grid / r
    points = ((r + h_grid)[..., None] *
              (np.cos(angle)[..., None] * geo["origin"] + np.sin(angle)[..., None] * geo["along"]))
    backgrounds = []
    for case in cases:
        amplitude = case["metrics"]["tid_amplitude_percent"] / 100
        model_case, _, tid, _ = _models(amplitude)
        ne = _batch_ne(model_case, tid.provider, points)
        sample = points[[12, 78, 140], [17, 115, 211]]
        np.testing.assert_allclose(_batch_ne(model_case, tid.provider, sample),
                                   _sample_ne(model_case, tid.provider, sample),
                                   rtol=2e-12, atol=1e-5)
        assert np.all(np.isfinite(ne)) and np.min(ne) >= 0
        backgrounds.append(ne / 1e11)
    assert not np.allclose(backgrounds[0], backgrounds[1])
    assert not np.allclose(backgrounds[1], backgrounds[2])
    np.testing.assert_allclose(backgrounds[2] - backgrounds[0],
                               5 * (backgrounds[1] - backgrounds[0]), rtol=2e-10, atol=2e-12)
    reference = backgrounds[0]
    valid = reference > .01 * reference.max()
    relative = [np.ma.masked_where(
        ~valid, 100 * np.divide(ne - reference, reference, out=np.zeros_like(ne), where=valid))
        for ne in backgrounds]
    for case, perturbation in zip(cases, relative):
        assert np.max(np.abs(perturbation)) <= case["metrics"]["tid_amplitude_percent"] + 1e-9
    np.testing.assert_allclose(relative[2].compressed(), 5 * relative[1].compressed(),
                               rtol=2e-10, atol=2e-10)
    vmax = 2 * np.ceil(max(ne.max() for ne in backgrounds) / 2)
    density_bounds = np.arange(0, vmax + .25, .5)
    density_cmap = plt.get_cmap("jet", len(density_bounds) - 1)
    density_norm = BoundaryNorm(density_bounds, density_cmap.N)
    perturbation_bounds = [-5, -4, -3, -2, -1, -.5, -.1, .1, .5, 1, 2, 3, 4, 5]
    colors = plt.get_cmap("jet")(np.linspace(0, 1, len(perturbation_bounds) - 1))
    colors[6] = [1, 1, 1, 1]  # Keep the zero-perturbation interval visually neutral.
    perturbation_cmap = ListedColormap(colors, name="tid_rainbow")
    perturbation_cmap.set_bad("#dedede")
    perturbation_norm = BoundaryNorm(perturbation_bounds, perturbation_cmap.N)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True,
                             gridspec_kw={"height_ratios": (1, 1)})
    fig.subplots_adjust(left=.065, right=.875, bottom=.165, top=.805, wspace=.15, hspace=.43)
    bs, bh, _ = _surface(geo["body"], geo["origin"], geo["along"], geo["side"], r)
    for i, (case, ne, perturbation) in enumerate(zip(cases, backgrounds, relative)):
        upper, lower = axes[:, i]
        density_mesh = upper.pcolormesh(
            s_grid, h_grid, ne, cmap=density_cmap, norm=density_norm,
            shading="auto", alpha=.5, rasterized=True)
        perturbation_mesh = lower.pcolormesh(
            s_grid, h_grid, perturbation, cmap=perturbation_cmap, norm=perturbation_norm,
            shading="auto", alpha=.5, rasterized=True)
        assert density_mesh.get_alpha() == perturbation_mesh.get_alpha() == .5
        for ax in (upper, lower):
            _path_projection(ax, case, geo)
            ax.plot(bs, bh, "D", ms=5.5, mfc="white", mec="#17212b", zorder=7)
            ax.set(xlim=(0, s_max), xticks=[0, 50, 100, 150, 200])
            ax.tick_params(labelsize=10)
        upper.set_ylim(0, 320)
        upper.set_yticks([0, 100, 200, 300])
        upper.plot([0, rx_s], [0, 0], "k*", ms=8, zorder=8, clip_on=False)
        upper.annotate("TX", (0, 0), xytext=(3, -20), textcoords="offset points", fontsize=10)
        upper.annotate("RX", (rx_s, 0), xytext=(-9, -20), textcoords="offset points", fontsize=10)
        name = ("平滑 Chapman", "TID 1%", "TID 5%")[i]
        upper.set_title(f"{'ABC'[i]}  {name}", fontsize=15, fontweight="bold",
                        color=case["style"]["color"], pad=9)
        lower.set(ylim=(0, 320), yticks=[0, 100, 200, 300],
                  xlabel="沿 TX–RX 大圆的投影弧长 (km)")
        lower.set_title(f"{'DEF'[i]}  相对平滑背景的密度扰动", fontsize=12, pad=8)
        if i:
            upper.tick_params(labelleft=False)
            lower.tick_params(labelleft=False)
            lower.contour(s_grid, h_grid, perturbation, levels=[-4, -2, -.5, .5, 2, 4],
                          colors="#555555", linewidths=.65)
    axes[0, 0].set_ylabel("高度 (km)", fontsize=12)
    axes[1, 0].set_ylabel("高度 (km)", fontsize=12)
    for row, mesh in enumerate((density_mesh, perturbation_mesh)):
        bbox = axes[row, -1].get_position()
        color_ax = fig.add_axes([.90, bbox.y0, .014, bbox.height])
        ticks = np.arange(0, vmax + 1, 2) if row == 0 else [-5, -3, -1, 0, 1, 3, 5]
        cbar = fig.colorbar(mesh, cax=color_ax, spacing="proportional", ticks=ticks)
        label = ("电子密度 Ne ($10^{11}$ m$^{-3}$)" if row == 0
                 else r"相对扰动 $(N_e-N_{e,0})/N_{e,0}$ (%)")
        cbar.set_label(label, fontsize=11)
        cbar.ax.tick_params(labelsize=10)
    handles = [
        Line2D([0], [0], color="#17212b", lw=2.5, label="AH3D 完整背景路径"),
        Line2D([0], [0], marker="D", color="none", mec="#17212b", mfc="white",
               markersize=6, label="参数化密度扰动中心投影"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.49, .875),
               ncol=2, frameon=False, fontsize=11)
    fig.suptitle("电离层背景、反射路径与 TID 扰动结构", fontsize=22, fontweight="bold", y=.975)
    fig.text(.5, .915, "8 MHz · O 模 · 同一 TX、RX 与参数化密度扰动", ha="center", fontsize=13)
    fig.text(.065, .091, "上下排均显示 0–320 km 高度的完整路径，共用横轴。密度底图取 TX–RX 大圆截面，三维路径按同一大圆投影。", fontsize=10.5)
    fig.text(.065, .065, "菱形为设定的高斯密度扰动中心；1/e 尺度为 200、4000、1200 m。两排均采用离散彩虹色标、50% 透明度。", fontsize=10.5)
    fig.text(.065, .039, "两排分别统一色阶；下排灰区为平滑背景密度不超过峰值 1% 的位置，白色区间为 -0.1% 至 +0.1%。", fontsize=10.5)
    fig.text(.065, .013, "下排共用 -5% 至 +5% 色阶；细线为 ±0.5%、±2%、±4% 等值线。", fontsize=10.5)
    return save_figure(fig, "fig01_background_paths")


def _parameter_rows(cases, specifications):
    return [[label, unit] + [format(case["metrics"][key] * scale, fmt) for case in cases]
            for label, unit, key, fmt, scale in specifications]


def _figure_table(cases, specifications, title, subtitle, footnote, stem,
                  footer="共同条件为 8 MHz、同一 1 W 模拟矢量源及其 O 模边界波前，固定 RX 采用半径 5 km 的高斯接收模态。"):
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_axis_off()
    fig.subplots_adjust(left=.025, right=.975, bottom=.05, top=.89)
    table = ax.table(cellText=_parameter_rows(cases, specifications),
                     colLabels=["参数", "单位", "平滑 Chapman", "TID 1%", "TID 5%"],
                     colWidths=[.31, .12, .19, .19, .19], cellLoc="center",
                     bbox=[.025, .13, .95, .77])
    table.auto_set_font_size(False)
    table.set_fontsize(14)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d5dce3")
        cell.set_linewidth(.65)
        if row == 0:
            cell.set_facecolor("#e8eef4")
            cell.set_text_props(weight="bold", color="#17212b")
            if col >= 2:
                cell.set_text_props(color=STYLES[col - 2]["color"])
        else:
            cell.set_facecolor("#f5f8fb" if row % 2 == 0 else "white")
            if col == 0:
                cell.set_text_props(ha="left")
                cell.PAD = .045
    fig.suptitle(title, fontsize=22, fontweight="bold", y=.97)
    fig.text(.5, .91, subtitle, ha="center", fontsize=13)
    fig.text(.05, .095, footnote, fontsize=11)
    fig.text(.05, .058, footer, fontsize=11)
    return save_figure(fig, stem)


def figure_metrics(cases):
    return _figure_table(
        cases, PARAMETER_ROWS, "三种电离层背景下的传播参数对比",
        "路径几何、群时延、接收面交点与到达方向",
        "路长与群时延沿源面至 RX 面完整积分；相位来波方向采用 -k，仰角向上为正。",
        "fig02_propagation_parameters")


def figure_coherence(cases):
    return _figure_table(
        cases, RESPONSE_ROWS, "三种电离层背景下的相干接收响应对比",
        r"$H_{\mathrm{RX}}=H_{\mathrm{bg}}+\Delta H$，"
        r"$P_{\mathrm{RX}}=|H_{\mathrm{bg}}|^2+|\Delta H|^2+2\mathrm{Re}(H_{\mathrm{bg}}^*\Delta H)$",
        "功率调制以各自背景功率为参照，末行是既有有限采样组合估计，具体定义见 metrics.json。",
        "fig03_coherent_response")


def write_parameter_tables(cases):
    headers = ["参数", "单位", "平滑 Chapman", "TID 1%", "TID 5%"]
    lines = [
        "# 三种电离层背景下的传播参数与相干接收响应",
        "",
        "共同条件为 8 MHz、同一 1 W 模拟源及其实际 O 模边界波前。三个背景共用 TX、RX 和参数化密度扰动，"
        "RX 采用半径 5 km、单位功率归一化的高斯接收模态。",
        "",
    ]
    for title, specifications in (("传播参数", PARAMETER_ROWS), ("相干接收响应", RESPONSE_ROWS)):
        lines.extend(["## " + title, "", "| " + " | ".join(headers) + " |",
                      "|---|---|---:|---:|---:|"])
        for row in _parameter_rows(cases, specifications):
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    lines.extend([
        "几何路长和总群时延采用完整介质积分。固定 RX 面偏移为该切平面中交点相对 RX 中心的距离，"
        "东、北分量采用当地 ENU 基。",
        "相位来波方向采用接收端的 -k，即朝向来波来源，仰角向上为正。",
        "",
        r"相干功率满足 $P_{\mathrm{RX}}=|H_{\mathrm{bg}}|^2+|\Delta H|^2"
        r"+2\operatorname{Re}(H_{\mathrm{bg}}^*\Delta H)$。"
        "功率调制相对各自背景定义，差分复幅的组合相对估计采用各案例的有限采样数值预算。",
        "",
        "三背景均取自 S4y 完整路径重算。完整数值、来源和误差传播定义见 "
        "[metrics.csv](metrics.csv)及[metrics.json](metrics.json)。",
        "",
    ])
    (OUT / "parameter_tables.md").write_text("\n".join(lines), encoding="utf-8")


def write_metrics(cases, geometry):
    rows = [c["metrics"] for c in cases]
    with (OUT / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "task": "AH3D-ONEWAY-HYBRID-20261105",
        "scope": "Full-medium one-way fixed-source O-branch AH/paraxial and local-Maxwell comparison; three parameterized backgrounds and a prescribed anisotropic Gaussian electron-density perturbation.",
        "frequency_MHz": 8.0,
        "background_visualization": {
            "layout": "Columns are smooth, TID 1%, TID 5%; rows are absolute Ne and relative perturbation.",
            "absolute_density": "Common discrete jet rainbow map, alpha=0.5; 0.5e11 m^-3 intervals.",
            "relative_density": "100*(Ne-Ne_smooth)/Ne_smooth, common -5 to +5 percent scale, alpha=0.5.",
            "relative_display_mask": "Ne_smooth > 0.01*max(Ne_smooth) on the displayed fixed section; excluded cells are grey.",
            "relative_neutral_interval_percent": [-0.1, 0.1],
            "relative_color_boundaries_percent": [-5, -4, -3, -2, -1, -0.5, -0.1, 0.1, 0.5, 1, 2, 3, 4, 5],
            "relative_panel_height_km": [0, 320],
        },
        "provenance": "All H, complete paths, body and endpoints from S4y summary.json and per-case NPZ; fixed-section Ne resampled from the same parameterized provider.",
        "receiver_power_contract": "1 W physical E/H source; coherent overlap with unit-power normalized Gaussian receive mode (radius 5 km), fixed RX plane, position, polarization and carrier; model port power, not calibrated measured antenna power.",
        "geometry_definitions": {
            "fixed_section": "Vertical TX--RX great-circle plane; s=R atan2(p dot along,p dot tx_radial), h=norm(p)-R.",
            "cross_track": "R asin((p dot side)/norm(p)); side=along cross tx_radial, eastward at TX.",
            "rx_offset": "ENU projection of actual path's intersection with the fixed RX tangent plane relative to RX center, not a recalculated spherical ground intersection.",
            "length": "Native integrated geometric length from the actual source aperture to the fixed RX plane.",
            "group_delay": "Full-medium AH group time from the actual source aperture to the fixed RX plane.",
            "arrival_direction": "Incoming phase bearing uses -k in local ENU, looking toward the source of arrival; elevation is positive upward.",
        },
        "power_definitions": {
            "H_units": "sqrt(W)",
            "power_components_order": "|H_bg|^2, |delta_H|^2, 2 Re(conj(H_bg)*delta_H), |H_bg+delta_H|^2",
            "r": "delta_H/H_bg",
            "incoherent_comparison": "1+|r|^2, algebraic comparison using the same calculated fields",
            "coherent_comparison": "1+2 Re(r)+|r|^2, algebraic comparison using the same calculated fields",
        },
        "budget_definitions": {
            "type": "finite-sample combined absolute estimates, not statistical confidence intervals; each case uses its accepted source summary budget",
            "E_r": "(E_delta + |r| E_bg)/(|H_bg|-E_bg), when |H_bg|>E_bg",
            "E_power_relative": "2 E_r + 2|r| E_r + E_r^2",
            "limits": "These estimates cover the sampled terms stated in the source summaries and are not universal bounds on model-form or untested discretization errors.",
        },
        "common_geometry": {"earth_radius_km": geometry["radius"],
                            "tx_ecef_km": geometry["tx"].tolist(),
                            "rx_ecef_km": geometry["rx"].tolist(),
                            "body_center_ecef_km": geometry["body"].tolist(),
                            "body_basis_ecef": geometry["body_basis"].tolist()},
        "irregularity_definition": {
            "name": "parameterized anisotropic Gaussian electron-density perturbation",
            "density_m3": "0.05*Ne_smooth(r)*exp(-(s/200m)^2-(u/4000m)^2-(v/1200m)^2)",
            "length_convention": "All three lengths are 1/e amplitude lengths.",
            "interpretation": "Prescribed numerical case; the geometry and scales are model settings.",
        },
        "cases": rows,
    }
    (OUT / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_pharlap_validation():
    directory = S4 / "s4y_fullpath" / "pharlap"
    summary, arrays = _read_product(directory)
    assert summary["earth_radius_km"] == 6371.0 and summary["frequency_mhz"] == 8.0
    cases = []
    for style, key in zip(STYLES, ("smooth", "tid01", "tid05")):
        metrics = summary["cases"][key]["metrics"]
        s = arrays[key + "_common_s_km"]
        ah = arrays[key + "_ah_aligned_ecef_km"]
        ph = arrays[key + "_ph_aligned_ecef_km"]
        error = arrays[key + "_error_norm_m"]
        np.testing.assert_allclose(np.linalg.norm(1000 * (ah - ph), axis=1), error, rtol=1e-10, atol=1e-7)
        np.testing.assert_allclose(np.sqrt(np.mean(error**2)), metrics["path_rms_m"])
        cases.append({"style": style, "key": key, "metrics": metrics, "s": s, "error": error,
                      "ah": arrays[key + "_ah_path_ecef_km"], "ph": arrays[key + "_ph_path_ecef_km"]})
    return cases


def figure_pharlap_paths(cases, geo, *, title="三种背景完整路径与 PHaRLAP 的对照",
                         stem="fig04_pharlap_paths",
                         range_note="由实际源面至固定 RX 面完整积分，按原生几何路长对齐。"):
    projections = [(_surface(case["ah"], geo["origin"], geo["along"], geo["side"], geo["radius"]),
                    _surface(case["ph"], geo["origin"], geo["along"], geo["side"], geo["radius"]))
                   for case in cases]
    s_min = min(float(p[0].min()) for pair in projections for p in pair)
    s_max = max(float(p[0].max()) for pair in projections for p in pair)
    h_min = min(float(p[1].min()) for pair in projections for p in pair)
    h_max = max(float(p[1].max()) for pair in projections for p in pair)
    max_error = max(case["metrics"]["path_max_m"] for case in cases)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.subplots_adjust(left=.07, right=.975, bottom=.18, top=.815, wspace=.2, hspace=.53)
    for i, (case, (ah, ph)) in enumerate(zip(cases, projections)):
        upper, lower = axes[:, i]
        upper.plot(ah[0], ah[1], color="#17212b", lw=2, label="AH3D")
        upper.plot(ph[0], ph[1], color="#CC3311", lw=1, ls="--",
                   marker="o", mfc="white", ms=4, markevery=max(1, len(ph[0]) // 16),
                   label="PHaRLAP")
        upper.set(xlim=(s_min - 3, s_max + 3), ylim=(h_min - 5, h_max + 5),
                  xlabel="地表弧长 (km)")
        upper.set_title(f"{'ABC'[i]}  {case['style']['name']}", color=case["style"]["color"],
                        fontsize=15, fontweight="bold", pad=9)
        lower.plot(case["s"], case["error"], color="#CC3311", lw=1.8)
        lower.fill_between(case["s"], 0, case["error"], color="#CC3311", alpha=.12)
        lower.set(xlim=(float(case["s"][0]), float(case["s"][-1])),
                  ylim=(0, 1.15 * max(max_error, .001)), xlabel="共同积分几何路长 (km)")
        lower.set_title(f"{'DEF'[i]}  三维路径位置差", fontsize=12, pad=8)
        lower.text(.04, .95, f"RMS  {case['metrics']['path_rms_m']:.4g} m\n"
                   f"最大  {case['metrics']['path_max_m']:.4g} m",
                   transform=lower.transAxes, va="top", fontsize=11,
                   bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9})
        upper.grid(alpha=.15)
        lower.grid(False)
    axes[0, 0].set_ylabel("高度 (km)")
    axes[1, 0].set_ylabel("三维位置差 (m)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .905),
               ncol=2, frameon=False, fontsize=12)
    fig.suptitle(title, fontsize=22, fontweight="bold", y=.975)
    fig.text(.5, .925, "PHaRLAP 4.7.4 · raytrace_3d_sp · 6371 km 球地 · 8 MHz · O 模",
             ha="center", fontsize=12)
    fig.text(.07, .075, "同一物理背景与完整入射波矢，AH 参考匹配 PH 的两项静态推断常数，PH 最大步长 1 km。", fontsize=11)
    fig.text(.07, .044, range_note, fontsize=11)
    return save_figure(fig, stem)


def figure_pharlap_errors(cases):
    return _figure_table(
        cases, PHARLAP_ROWS, "三背景完整路径的 PHaRLAP 验证",
        "实际源面至同一固定 RX 面的完整介质独立求解",
        "带符号差采用 AH−PH，方位差取最小环绕角。位置差包含介质网格、积分与路径插值的贡献。",
        "fig05_pharlap_errors",
        footer="6371 km 球地、8 MHz、共同实际源初态、Ne/B、零碰撞及匹配物理常数。")


def write_pharlap_error_table(cases):
    fields = [row[2] for row in PHARLAP_ROWS]
    with (OUT / "pharlap_errors.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case"] + fields)
        writer.writeheader()
        for case in cases:
            writer.writerow({"case": case["style"]["name"], **{key: case["metrics"][key] for key in fields}})
    lines = ["# 实际发射源的完整路径 PHaRLAP 对照", "",
             "三背景均采用实际 O 投影源的完整初始位置与波矢，从源面独立积分至同一固定 RX 面。",
             "共同设置为 6371 km 球地、8 MHz、O 模、相同 Ne/B 网格节点、零碰撞及匹配物理系数。",
             "AH 使用解析背景，PH 使用该背景采样网格。位置差包含网格插值、积分与轨迹表示贡献。", "",
             "| 参数 | 单位 | 平滑 Chapman | TID 1% | TID 5% |",
             "|---|---|---:|---:|---:|"]
    lines.extend("| " + " | ".join(row) + " |" for row in _parameter_rows(cases, PHARLAP_ROWS))
    lines.extend(["", "群时延统一由群程按 c=299792458 m/s 换算。带符号差为 AH−PH。",
                  "路径按照原生积分几何路长对齐，采用 AH 三次样条和 PH 线性位置插值。",
                  "[原生数据与完整结果](../s4/s4y_fullpath/pharlap/summary.json)。", ""])
    (OUT / "pharlap_error_table.md").write_text("\n".join(lines), encoding="utf-8")


def load_full_path_validation():
    directory = S4.parent / "full_path_validation_20261109"
    if not (directory / "summary.json").exists():
        return None
    summary, arrays = _read_product(directory)
    assert summary["medium"]["earth_radius_km"] == 6371.0
    assert summary["medium"]["frequency_mhz"] == 8.0
    assert summary["numerical_control"]["status"] == "COMPLETED"
    cases = []
    for style, key in zip(STYLES, ("smooth", "tid01", "tid05")):
        record = summary["cases"][key]
        s = arrays[key + "_common_s_km"]
        ah = arrays[key + "_full_ah_aligned_ecef_km"]
        ph = arrays[key + "_full_ph_aligned_ecef_km"]
        error = arrays[key + "_error_norm_m"]
        assert ah.shape == ph.shape == (len(s), 3)
        assert np.all(np.diff(s) > 0) and error.shape == s.shape
        np.testing.assert_allclose(np.linalg.norm(1000 * (ah - ph), axis=1), error,
                                   rtol=1e-10, atol=1e-7)
        metrics = record["full_ah_vs_ph"]
        np.testing.assert_allclose(np.sqrt(np.mean(error ** 2)), metrics["path_rms_m"])
        np.testing.assert_allclose(np.max(error), metrics["path_max_m"])
        low_metrics = dict(record["full_ah_vs_simplified_same_constants"])
        low_metrics["rx_plane_eikonal_direct_difference_rad"] = (
            low_metrics["direct_phase"]["rx_plane_eikonal_direct_difference_rad"])
        low_metrics["ground_after_rx_delay_ns"] = (
            record["full_ah"]["group_time_s"] - low_metrics["full_rx_plane_group_time_s"]) * 1e9
        cases.append({"style": style, "key": key, "metrics": metrics,
                      "low_metrics": low_metrics,
                      "control": summary["numerical_control"],
                      "s": s, "error": error, "ah": arrays[key + "_full_ah_ecef_km"],
                      "ph": arrays[key + "_full_ph_ecef_km"]})
    return cases


def figure_low_layer_errors(cases):
    low = [{**case, "metrics": case["low_metrics"]} for case in cases]
    control = cases[0]["control"]
    position_mm = control["rx_plane_position_difference_m"] * 1000
    delay_ps = abs(control["rx_plane_group_delay_difference_ps"])
    return _figure_table(
        low, LOW_LAYER_ROWS, "低层直线接续的全程对照与终点几何",
        "相同地面 70° 发射、相同物理背景和常数，带符号差为完整 AH−近似接续",
        f"5% TID 的步长控制差为 {position_mm:.3g} mm、{delay_ps:.3g} ps，其全／简微差处于该控制量级内。",
        "fig07_low_layer_errors",
        footer="相位采用直接 ODE 积分的中心射线作用量，球面落点与固定 RX 切平面分别计算。")


def write_full_path_tables(cases):
    control = cases[0]["control"]
    groups = (
        ("完整 AH 与 PH 地面至地面对照", "full_path_errors.csv", FULL_PATH_ROWS, cases),
        ("完整 AH 与低层近似接续", "low_layer_errors.csv", LOW_LAYER_ROWS,
         [{**case, "metrics": case["low_metrics"]} for case in cases]),
    )
    lines = ["# 完整背景路径与低层接续误差", ""]
    for title, filename, specifications, group in groups:
        fields = [row[2] for row in specifications]
        with (OUT / filename).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["case"] + fields)
            writer.writeheader()
            for case in group:
                writer.writerow({"case": case["style"]["name"],
                                 **{field: case["metrics"][field] for field in fields}})
        lines.extend([f"## {title}", "", "| 参数 | 单位 | 平滑 Chapman | TID 1% | TID 5% |",
                      "|---|---|---:|---:|---:|"])
        lines.extend("| " + " | ".join(row) + " |"
                     for row in _parameter_rows(group, specifications))
        lines.append("")
    lines.extend([
        "PH 全程对照采用共同地面完整初态并积分至首次球面落地，密度网格覆盖 0–300 km。"
        "路径差按原生积分几何路长对齐，包含当前路径表示与线性插值的贡献。",
        "", "低层自身比较使用相同地面发射和相同常数。5% TID 的 0.5→0.25 km 步长控制差为 "
        f"{control['rx_plane_position_difference_m'] * 1000:.3g} mm、"
        f"{abs(control['rx_plane_group_delay_difference_ps']):.3g} ps。"
        "相位采用直接 ODE 积分的中心射线作用量，在共同 RX 位置比较。"
        "固定 RX 切平面和实际球面地表分别评价，相位直接积分控制单列于原生结果中。",
        "", "完整原生数据、控制及相位定义见 "
        "[全程结果](../full_path_validation_20261109/summary.json)。", "",
    ])
    (OUT / "full_path_validation_tables.md").write_text("\n".join(lines), encoding="utf-8")


def load_spectra():
    directory = S4 / "s4y_fullpath" / "dynamic"
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    sampling = json.loads((directory / "summary_32_32.json").read_text(encoding="utf-8"))
    products = []
    for filename in ("static_32_hann.npz", "joint_32_32_hann_hann.npz"):
        with np.load(directory / filename, allow_pickle=False) as file:
            data = {key: file[key].copy() for key in file.files}
        for name in ("bg", "delta", "total"):
            np.testing.assert_allclose(data[f"P_{name}"], abs(data[f"h_{name}"])**2,
                                       rtol=2e-12, atol=1e-25)
        np.testing.assert_allclose(data["h_total"], data["h_bg"] + data["h_delta"],
                                   rtol=2e-12, atol=1e-16)
        np.testing.assert_allclose(data["P_total"],
                                   data["P_bg"] + data["P_delta"] + data["P_cross"],
                                   rtol=2e-12, atol=1e-20)
        assert np.all(np.isfinite(data["P_total"])) and np.max(data["P_delta"]) > 0
        products.append(data)
    return summary, sampling, products[0], products[1]


def figure_spectra(static, joint):
    fig, axes = plt.subplots(1, 2, figsize=(16, 9))
    fig.subplots_adjust(left=.075, right=.865, bottom=.20, top=.79, wspace=.30)
    peak_dbw = 10*np.log10(np.max(static["P_total"]))
    for name, label, color, line in (("bg", "背景", "#666666", "-"),
                                     ("delta", "散射差分", "#D55E00", "-"),
                                     ("total", "相干总场", "#0072B2", "--")):
        power = static[f"P_{name}"]
        dbw = 10*np.log10(np.maximum(power, 1e-300))
        displayed_dbw = np.where(dbw >= peak_dbw-95, dbw, np.nan)
        axes[0].plot(static["delay_s"]*1000, displayed_dbw,
                     label=label, color=color, linestyle=line, lw=2)
    axes[0].set(xlabel="物理时延 (ms)", ylabel="时延单元端口功率 (dBW)",
                xlim=(static["delay_s"][0]*1000, static["delay_s"][-1]*1000),
                ylim=(peak_dbw-95, peak_dbw+5))
    axes[0].set_title("A  静态宽带时延响应", loc="left", fontsize=15, pad=14)
    axes[0].legend(loc="upper right", frameon=False, fontsize=11)
    power = joint["P_delta"]
    relative_db = 10*np.log10(np.maximum(power, np.max(power)*1e-12)/np.max(power))
    mesh = axes[1].pcolormesh(joint["doppler_hz"], joint["delay_s"]*1000,
                              relative_db, cmap="jet", vmin=-60, vmax=0,
                              shading="nearest", rasterized=True)
    axes[1].set(xlabel="Doppler 频移 (Hz)", ylabel="物理时延 (ms)")
    axes[1].set_title("B  漂移密度扰动差分联合谱", loc="left", fontsize=15, pad=14)
    color_ax = fig.add_axes([.91, .20, .015, .59])
    fig.colorbar(mesh, cax=color_ax, label="相对差分谱峰值 (dB)")
    fig.suptitle("完整传播链的宽带时延与漂移扰动时延—Doppler 响应",
                 fontsize=21, fontweight="bold", y=.96)
    fig.text(.5, .885, "16 kHz 带宽 · 40 s 观测 · 参数化密度扰动漂移 60 m/s · 固定源与 RX",
             ha="center", fontsize=13)
    fig.text(.075, .105, "A 为 t=0 的 Hann 频窗响应，B 为 Hann×Hann 差分联合谱；两者保留实际窗增益。", fontsize=11)
    fig.text(.075, .065, "完整路径频率锚点经独立频点检验；中间频率逐频、逐慢时求解局域窗并校准外段输运。", fontsize=11)
    return save_figure(fig, "fig06_delay_doppler")


def write_spectrum_tables(summary, sampling):
    rows = [
        ["带宽", "kHz", sampling["bandwidth_hz"]/1000, sampling["bandwidth_hz"]/1000],
        ["频率采样数", "点", sampling["nf"], sampling["nf"]],
        ["慢时采样数", "点", 1, sampling["nt"]],
        ["时延格距", "μs", sampling["delay_resolution_s"]*1e6, sampling["delay_resolution_s"]*1e6],
        ["密度扰动漂移速度", "m/s", 0, sampling["velocity_m_s"]],
        ["完整路径参考群时延", "ms", summary["reference_delay_s"]*1000, summary["reference_delay_s"]*1000],
        ["观测时长", "s", "—", sampling["period_s"]],
        ["Doppler 格距", "Hz", "—", sampling["doppler_resolution_hz"]],
    ]
    for name, label in (("bg", "背景"), ("delta", "差分"), ("total", "总场")):
        static_peak = summary["static"]["peak"][name]
        moving_peak = summary["dynamic"]["peak"][f"P_{name}"]
        rows.extend([
            [label+"峰值功率", "W", static_peak["power_W"], moving_peak["power_W"]],
            [label+"峰值时延", "ms", static_peak["delay_s"]*1000, moving_peak["delay_s"]*1000],
            [label+"谱组合相对估计", "%",
             summary["static"]["combined_estimate"][f"h_{name}"]["relative"]*100,
             summary["dynamic"]["combined_estimate"][f"h_{name}"]["relative"]*100],
        ])
    rows.append(["差分谱峰值 Doppler", "Hz", "—", summary["dynamic"]["peak"]["P_delta"]["doppler_hz"]])
    headers = ["参数", "单位", "静态宽带 Hann", "漂移扰动联合谱 Hann×Hann"]
    with (OUT / "spectrum_parameters.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)
    lines = ["# 完整路径宽带与漂移扰动谱参数", "", "| " + " | ".join(headers) + " |",
             "|---|---|---:|---:|"]
    for row in rows:
        lines.append("| " + " | ".join(format(x, ".7g") if isinstance(x, (int, float)) else x for x in row) + " |")
    lines.extend(["", "静态宽带取同一传播序列的 t=0 切片。峰值保留 Hann／Hann×Hann 窗增益，组合估计为有限采样复谱 L2 口径。",
                  "频率锚点采用完整源面至固定 RX 面传播，中间频率采用经独立持出点检验的输运校准。",
                  "高斯电子密度扰动的形状、1/e 尺度和漂移速度均为数值案例设定。",
                  "[正式谱结果与预算](../s4/s4y_fullpath/dynamic/summary.json)。", ""])
    (OUT / "spectrum_parameter_table.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    configure()
    cases, geometry = load_cases()
    OUT.mkdir(parents=True, exist_ok=True)
    write_metrics(cases, geometry)
    write_parameter_tables(cases)
    pharlap = load_pharlap_validation()
    write_pharlap_error_table(pharlap)
    spectrum_summary, sampling, static, joint = load_spectra()
    write_spectrum_tables(spectrum_summary, sampling)
    with PdfPages(OUT / "stage_briefing_figures.pdf") as book:
        book.savefig(figure_geometry(cases, geometry))
        book.savefig(figure_metrics(cases))
        book.savefig(figure_coherence(cases))
        book.savefig(figure_pharlap_paths(
            pharlap, geometry, title="发射源面至接收面的完整路径与 PHaRLAP 对照",
            range_note="同一源面边界初态至固定 RX 面完整积分，按原生几何路长对齐。"))
        book.savefig(figure_pharlap_errors(pharlap))
        book.savefig(figure_spectra(static, joint))
    stems = ["fig01_background_paths", "fig02_propagation_parameters",
             "fig03_coherent_response", "fig04_pharlap_paths", "fig05_pharlap_errors", "fig06_delay_doppler"]
    for stem in stems:
        for ext in ("png", "pdf", "svg"):
            assert (OUT / f"{stem}.{ext}").stat().st_size > 1000
    print(f"PASS: {len(stems)} complete-path 16:9 figures in PNG/PDF/SVG and data tables")
    print(f"output: {OUT}")


if __name__ == "__main__":
    main()
