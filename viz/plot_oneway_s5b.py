"""Plot saved smooth/bubble full-path results without rerunning propagation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import matplotlib.patheffects as pe
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ray_wave_oneway.ecef_tid05_corrected import _batch_ne
from ray_wave_oneway.pharlap_validation import arrival
from ray_wave_oneway.s4y_fullpath import OUT as SMOOTH_DIR
from ray_wave_oneway.s5a_suite import coherent_budget
from ray_wave_oneway.s5b_background import OUT, bubble_model
from viz.plot_oneway_stage_briefing import _surface, configure


def load_case(name, directory, *, ray_name=None):
    stem = directory / f"case_{name}_g101_s480_src51"
    response = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as saved:
        data = {key: saved[key].copy() for key in saved.files}
    with np.load(directory / (ray_name or f"rays_projected_o_{name}_part0.npz"), allow_pickle=False) as ray:
        launch_k, arrival_k = ray["launch_k"].copy(), ray["wavevector_ecef_rad_km"][-1].copy()
        np.testing.assert_allclose(data["path_ecef_km"], ray["trajectory_ecef_km"], rtol=0, atol=1.e-10)
    np.testing.assert_allclose(data["path_ecef_km"][0], data["source_origin_ecef_km"], rtol=0, atol=1.e-10)
    np.testing.assert_allclose(data["path_ecef_km"][-1], data["rx_intersection_ecef_km"], rtol=0, atol=1.e-10)
    budget = coherent_budget(complex(*response["H_bg"]), complex(*response["delta_H"]),
                             response["source_O_power_W"] + response["source_X_power_W"])
    np.testing.assert_allclose(complex(*response["H_total"]), complex(*budget["H_total"]), rtol=0, atol=1.e-12)
    az, el = arrival(data["rx_intersection_ecef_km"], arrival_k)
    radius = float(np.linalg.norm(data["source_origin_ecef_km"]))
    record = {
        "frequency_MHz": response["frequency_mhz"],
        "geometric_path_km": float(data["path_geom_km"][-1]),
        "group_delay_ms": float(data["path_group_time_s"][-1] * 1000.),
        "reflection_apex_height_km": float(np.max(np.linalg.norm(data["path_ecef_km"], axis=1)) - radius),
        "rx_offset_km": float(np.linalg.norm(data["rx_intersection_ecef_km"] - data["rx_center_ecef_km"])),
        "arrival_phase_azimuth_deg": az, "arrival_phase_elevation_deg": el,
        "delta_H_abs_sqrtW": abs(complex(*response["delta_H"])), **budget,
    }
    return data, record, launch_k


def save(fig, stem, *, output_dir=OUT):
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output_dir / f"{stem}.{suffix}", dpi=300, facecolor="white")
    plt.close(fig)


def main():
    configure()
    case, bubble, smooth, metadata = bubble_model()
    datasets, records, launch = zip(load_case("smooth", SMOOTH_DIR), load_case("bubble", OUT))
    for key in ("source_origin_ecef_km", "rx_center_ecef_km", "body_center_ecef_km"):
        np.testing.assert_allclose(datasets[0][key], datasets[1][key], rtol=0, atol=1.e-10)
    np.testing.assert_allclose(launch[0], launch[1], rtol=0, atol=1.e-8)
    radius = case.earth_radius_km
    origin = datasets[0]["source_origin_ecef_km"] / radius
    target = datasets[0]["rx_center_ecef_km"]
    along = target - np.dot(target, origin) * origin
    along /= np.linalg.norm(along)
    side = np.cross(origin, along)
    paths = [_surface(data["path_ecef_km"], origin, along, side, radius) for data in datasets]
    # Surface arc uses atan2 for the entire path, including the low layers.
    rx_s = float(_surface(target[None, :], origin, along, side, radius)[0][0])
    right = max(rx_s, *(float(path[0][-1]) for path in paths))
    s = np.linspace(0., right, 281)
    h = np.linspace(0., 310., 201)
    sg, hg = np.meshgrid(s, h)
    points = (radius + hg[..., None]) * (np.cos(sg / radius)[..., None] * origin
                                       + np.sin(sg / radius)[..., None] * along)
    ne0 = _batch_ne(case, smooth.provider, points)
    ne1 = _batch_ne(case, bubble.provider, points)
    valid = ne0 > .01 * np.max(ne0)
    depletion = np.ma.array(100. * np.divide(ne0 - ne1, ne0, out=np.zeros_like(ne0), where=valid), mask=~valid)
    if not np.isfinite(ne1).all() or float(depletion.max()) < 4.9:
        raise AssertionError("bubble density map does not match the declared 5 percent case")
    styles = (("平滑", "#0072B2", "--"), ("bubble", "#B21F35", "-"))
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.2), layout="constrained")
    bounds = np.linspace(0., np.ceil(ne0.max() / 1.e10), 9)
    cmap = plt.get_cmap("jet", len(bounds) - 1)
    for i, density in enumerate((ne0, ne1)):
        mesh = axes[0, i].pcolormesh(sg, hg, density / 1.e10, cmap=cmap,
                                    norm=BoundaryNorm(bounds, cmap.N), alpha=.5,
                                    shading="auto", rasterized=True)
        axes[0, i].set_title(f"({'ab'[i]}) {styles[i][0]}背景与完整 O 模路径")
    fig.colorbar(mesh, ax=axes[0, :], label=r"$N_e$ ($10^{10}$ m$^{-3}$)", shrink=.88)
    cmap = plt.get_cmap("jet", 10)
    mesh = axes[1, 0].pcolormesh(sg, hg, depletion, cmap=cmap,
                                norm=BoundaryNorm(np.linspace(0., 5., 11), cmap.N),
                                alpha=.5, shading="auto", rasterized=True)
    axes[1, 0].contour(sg, hg, depletion, levels=(1., 3., 4.5), colors="#555555", linewidths=.7)
    axes[1, 0].set_title("(c) bubble 密度耗减与全程路径对照")
    fig.colorbar(mesh, ax=axes[1, 0], label=r"$(N_{e,0}-N_e)/N_{e,0}$ (%)", shrink=.88)
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        for (name, color, line), (distance, height, _) in zip(styles, paths):
            ax.plot(distance, height, color=color, linestyle=line, lw=1.9, label=name,
                    path_effects=[pe.Stroke(linewidth=3.6, foreground="white"), pe.Normal()])
        ax.axvline(rx_s, color="#555555", lw=.8, ls=":")
        ax.set(xlim=(0., right), ylim=(0., 310.), ylabel="物理高度 (km)")
        ax.legend(loc="upper left", framealpha=.92, fontsize=10)
    # Compare heights at the same ground arc, with no extrapolation of either ray.
    for distance, _, _ in paths:
        if np.any(np.diff(distance) <= 0):
            raise AssertionError("path is not monotonic in surface arc")
    common = np.linspace(0., min(path[0][-1] for path in paths), 1001)
    dh = np.interp(common, paths[1][0], paths[1][1]) - np.interp(common, paths[0][0], paths[0][1])
    axes[1, 1].plot(common, dh, color=styles[1][1], lw=2.)
    axes[1, 1].axhline(0., color="#777777", lw=.8)
    axes[1, 1].set(title="(d) 同地表弧长处的路径高度差", xlim=(0., right),
                   ylabel="bubble − 平滑：高度差 (km)")
    axes[1, 1].text(.04, .95, f"几何路长差：{records[1]['geometric_path_km'] - records[0]['geometric_path_km']:+.3f} km\n"
                              f"总群时延差：{records[1]['group_delay_ms'] - records[0]['group_delay_ms']:+.6f} ms",
                    transform=axes[1, 1].transAxes, va="top", fontsize=11)
    for ax in axes.flat:
        ax.set_xlabel("自源点起的地表弧长 (km)")
        ax.grid(alpha=.15)
    fig.suptitle("共源、固定 RX：磁场方向相关的参数化 bubble 背景改变完整传播路径", fontsize=15)
    save(fig, "fig_s5b_fullpath_backgrounds")

    specifications = (
        ("频率", "MHz", "frequency_MHz", ".1f"),
        ("完整几何路长", "km", "geometric_path_km", ".6f"),
        ("中心射线总群时延", "ms", "group_delay_ms", ".6f"),
        ("反射顶高", "km", "reflection_apex_height_km", ".6f"),
        ("固定 RX 面交点偏移", "km", "rx_offset_km", ".6f"),
        ("相位来波方位角", "deg", "arrival_phase_azimuth_deg", ".6f"),
        ("相位来波仰角", "deg", "arrival_phase_elevation_deg", ".6f"),
        ("背景接收功率", "W", "power_bg_W", ".9g"),
        ("差分复场模", "W^1/2", "delta_H_abs_sqrtW", ".9g"),
        ("相干交叉功率", "W", "power_cross_W", "+.9g"),
        ("总接收功率", "W", "power_total_W", ".9g"),
        ("总功率相对背景变化", "%", "power_change_percent", "+.6f"),
        ("背景有效损耗", "dB", "L_bg_dB", ".6f"),
        ("散射有效损耗", "dB", "L_sc_eff_dB", "+.6f"),
        ("总有效损耗", "dB", "L_total_dB", ".6f"),
    )
    rows = [[label, unit, format(records[0][key], fmt), format(records[1][key], fmt)]
            for label, unit, key, fmt in specifications]
    with (OUT / "table_s5b_comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["parameter", "unit", "smooth", "bubble"])
        writer.writerows(rows)
    text = ["# S5b 平滑／bubble 完整单程对照", "",
            "8 MHz、相同 1 W 模拟源、相同固定 RX 模式及相同局域高斯散射增量。平滑结果复用已接受 S4y 主例；bubble 路径、有限束、窗口和接收积分为 S5b 新算。", "",
            "| 参数 | 单位 | 平滑 | bubble |", "|---|---|---:|---:|"]
    text.extend("| " + " | ".join(row) + " |" for row in rows)
    text.extend(["", "总群时延取完整中心射线的介质积分。有效损耗按相干总接收功率计算，包含背景与散射场的交叉项。",
                 "bubble 使用中心局域磁场对齐、link-frame 固定轴的参数化耗减结构；其单独的背景变化与叠加局域散射增量分别计算。",
                 "数值误差、收敛及 PHaRLAP 对照以 S5b 专项报告和审查记录为准；本表不据微小调制符号推导物理结论。", ""])
    (OUT / "table_s5b_comparison.md").write_text("\n".join(text), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(10.8, 8.4), layout="constrained")
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=["传播参数", "单位", "平滑", "bubble"],
                     colWidths=[.34, .13, .265, .265], loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1., 1.85)
    for (r, _), cell in table.get_celld().items():
        cell.set_edgecolor("#d0d8df")
        if r == 0:
            cell.set_facecolor("#e3edf5")
            cell.set_text_props(weight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f4f7fa")
    ax.set_title("相同发射与接收条件下的完整传播参数及相干功率", pad=16)
    fig.text(.5, .015, "平滑：复用已接受主例；bubble：完整路径与局域散射新算。误差情况见 S5b 专项报告。",
             ha="center", fontsize=10)
    save(fig, "fig_s5b_parameter_table")
    comparison = OUT / "pharlap" / "comparison.json"
    if comparison.exists():
        metrics = json.loads(comparison.read_text(encoding="utf-8"))["metrics"]
        with np.load(comparison.with_suffix(".npz"), allow_pickle=False) as native:
            ah = _surface(native["ah_path_ecef_km"], origin, along, side, radius)
            ph = _surface(native["ph_path_ecef_km"], origin, along, side, radius)
            distance, error = native["common_s_km"].copy(), native["error_norm_m"].copy()
        np.testing.assert_allclose(np.sqrt(np.mean(error**2)), metrics["path_rms_m"], rtol=1.e-12)
        np.testing.assert_allclose(np.max(error), metrics["path_max_m"], rtol=1.e-12)
        fig, axes = plt.subplots(2, 1, figsize=(10.8, 7.5), layout="constrained")
        axes[0].plot(ah[0], ah[1], color="#B21F35", lw=2.2, label="AH3D")
        axes[0].plot(ph[0], ph[1], color="#0072B2", lw=1.6, ls="--", label="PHaRLAP")
        axes[0].set(title="(a) bubble 背景下的完整路径对照", ylabel="物理高度 (km)",
                    xlabel="自源点起的地表弧长 (km)", xlim=(0., max(ah[0][-1], ph[0][-1])))
        axes[0].legend(loc="upper left")
        axes[1].plot(distance, error, color="#B21F35", lw=1.8)
        axes[1].set(title="(b) 相同几何路长处的三维位置差", ylabel="三维位置差 (m)",
                    xlabel="自源点起的几何路长 (km)", xlim=(0., distance[-1]))
        axes[1].text(.04, .95, f"RMS：{metrics['path_rms_m']:.3f} m；最大差：{metrics['path_max_m']:.3f} m\n"
                                f"固定 RX 交点差：{metrics['rx_plane_position_difference_m']:.3f} m；群时延差："
                                f"{1000. * metrics['rx_plane_group_delay_difference_us']:.3f} ns",
                     transform=axes[1].transAxes, va="top", fontsize=11)
        for ax in axes:
            ax.grid(alpha=.15)
        fig.suptitle("同 Ne/B、同源初态、同地球半径与固定 RX 面：AH3D–PHaRLAP 新背景验证", fontsize=14)
        save(fig, "fig_s5b_pharlap_comparison")
        ph_rows = [
            ["完整路径三维位置 RMS", "m", metrics["path_rms_m"]],
            ["完整路径三维位置最大差", "m", metrics["path_max_m"]],
            ["固定 RX 面交点差", "m", metrics["rx_plane_position_difference_m"]],
            ["总群时延差 AH-PH", "ns", 1000. * metrics["rx_plane_group_delay_difference_us"]],
            ["几何路长差 AH-PH", "m", metrics["rx_plane_geometric_length_difference_m"]],
            ["反射顶高差 AH-PH", "m", metrics["apex_height_error_m"]],
            ["相位来波方位差 AH-PH", "deg", metrics["arrival_phase_az_difference_deg"]],
            ["相位来波仰角差 AH-PH", "deg", metrics["arrival_phase_el_difference_deg"]],
        ]
        with (OUT / "table_s5b_pharlap.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["metric", "unit", "difference"])
            writer.writerows(ph_rows)
        with (OUT / "table_s5b_comparison.md").open("a", encoding="utf-8") as stream:
            stream.write("\n## 同参数 PHaRLAP 完整中心射线对照\n\n| 指标 | 单位 | 误差 |\n|---|---|---:|\n")
            stream.writelines(f"| {label} | {unit} | {value:.9g} |\n" for label, unit, value in ph_rows)
            stream.write("\n上述误差来自本轮 bubble 的实际 PHaRLAP 新轨迹；位置差按相同几何路长对齐，接收参数按同一固定 RX 面分别求交。\n")
    (OUT / "figure_sources.json").write_text(json.dumps({
        "source_directories": [str(SMOOTH_DIR), str(OUT)],
        "earth_radius_km": radius, "density_alpha": .5, "density_colormap": "jet",
        "density_plane": "fixed source-RX great-circle plane",
        "relative_density_mask": "smooth Ne greater than 1 percent of sampled plane peak",
        "bubble_model": metadata, "path_height_difference_max_km": float(np.max(np.abs(dh))),
        "common_arc_limit_km": float(common[-1]), "full_display_arc_limit_km": right,
        "depletion_max_percent": float(depletion.max()),
    }, indent=2) + "\n", encoding="utf-8")
    print("S5B_FIGURES_COMPLETE", str(OUT), flush=True)


if __name__ == "__main__":
    main()
