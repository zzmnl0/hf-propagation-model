"""Plot saved complete O/X paths and fixed-port observables for S5c."""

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
from ray_wave_oneway.s4y_fullpath import OUT as O_DIR, _case_model
from viz.plot_oneway_s5b import load_case, save
from viz.plot_oneway_stage_briefing import _surface, configure

OUT = ROOT / "output2/ray_wave_oneway/s5/s5c_modes"


def main():
    configure()
    source = json.loads((OUT / "x_source.json").read_text(encoding="utf-8"))
    if source["branch"] != "X":
        raise ValueError("S5c figures require the X source contract")
    summary_path = OUT / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
    direction_status = ("已分辨" if summary["power_change_resolution"]["sign_resolved_by_budget"] else "未分辨") if summary else "见专项预算"
    direction_note = f"X 微小调制及散射损耗为计算值；保守误差界下的方向分辨状态：{direction_status}。"
    data, records, _ = zip(load_case("smooth", O_DIR),
                          load_case("x_smooth", OUT, ray_name="rays_projected_x_smooth_part0.npz"))
    for key in ("source_origin_ecef_km", "rx_center_ecef_km", "body_center_ecef_km"):
        np.testing.assert_allclose(data[0][key], data[1][key], rtol=0, atol=1.e-10)
    case, model, _ = _case_model("smooth")
    radius = case.earth_radius_km
    origin = data[0]["source_origin_ecef_km"] / radius
    target = data[0]["rx_center_ecef_km"]
    along = target - (target @ origin) * origin
    along /= np.linalg.norm(along)
    side = np.cross(origin, along)
    paths = [_surface(item["path_ecef_km"], origin, along, side, radius) for item in data]
    right = max(float(path[0][-1]) for path in paths)
    height = 1.12 * max(record["reflection_apex_height_km"] for record in records)
    sg, hg = np.meshgrid(np.linspace(0., right, 281), np.linspace(0., height, 201))
    points = (radius + hg[..., None]) * (np.cos(sg / radius)[..., None] * origin
                                       + np.sin(sg / radius)[..., None] * along)
    ne = _batch_ne(case, model.provider, points) / 1.e10
    bounds = np.linspace(0., np.ceil(ne.max()), 9)
    cmap = plt.get_cmap("jet", len(bounds) - 1)
    fig, axes = plt.subplots(2, 1, figsize=(10.8, 8.2), layout="constrained")
    mesh = axes[0].pcolormesh(sg, hg, ne, cmap=cmap, norm=BoundaryNorm(bounds, cmap.N),
                              alpha=.5, shading="auto", rasterized=True)
    fig.colorbar(mesh, ax=axes[0], label=r"$N_e$ ($10^{10}$ m$^{-3}$)", shrink=.9)
    for (label, color, line), path in zip((("O", "#0072B2", "--"), ("X", "#B21F35", "-")), paths):
        axes[0].plot(path[0], path[1], color=color, lw=2., ls=line, label=label,
                     path_effects=[pe.Stroke(linewidth=3.8, foreground="white"), pe.Normal()])
    rx_s = float(_surface(target[None, :], origin, along, side, radius)[0][0])
    axes[0].axvline(rx_s, color="#777777", lw=.8, ls=":")
    axes[0].set(title="(a) 相同背景中的完整 O/X 反射路径", ylabel="物理高度 (km)",
                ylim=(0., height), xlabel="自源点起的地表弧长 (km)")
    axes[0].legend(loc="upper left")
    for path in paths:
        if np.any(np.diff(path[0]) <= 0):
            raise ValueError("surface arc must be monotonic for the path-height comparison")
    common = np.linspace(0., min(float(path[0][-1]) for path in paths), 1001)
    difference = np.interp(common, paths[1][0], paths[1][1]) - np.interp(common, paths[0][0], paths[0][1])
    axes[1].plot(common, difference, color="#B21F35", lw=2.)
    axes[1].axhline(0., color="#777777", lw=.8)
    axes[1].set(title="(b) 相同地表弧长处的 X−O 路径高度差", ylabel="高度差 (km)",
                xlabel="自源点起的地表弧长 (km)")
    for ax in axes:
        ax.set_xlim(0., right)
        ax.grid(alpha=.15)
    fig.suptitle("同背景、同源面与固定 RX 几何：O/X 模式对应的完整单程路径", fontsize=14)
    save(fig, "fig_s5c_ox_fullpaths", output_dir=OUT)

    specifications = (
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
    with (OUT / "table_s5c_ox.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["parameter", "unit", "O_to_O", "X_to_X"])
        writer.writerows(rows)
    text = ["# 完整 O/X 同模单程路径和固定接收对照", "",
            "smooth Chapman、8 MHz、各自 1 W 源功率；源面、标量波前／孔径、固定 RX 几何和局域密度增量相同。",
            "O/X 两例的发射偏振与预定义接收偏振按各自模式设置，接收量分别为 H_O←O 和 H_X←X。O 例复用已接受 S4y 主例，X 例为 S5c 新算。", "",
            "| 参数 | 单位 | O→O | X→X |", "|---|---|---:|---:|"]
    text.extend("| " + " | ".join(row) + " |" for row in rows)
    text.extend(["", "总群时延为完整中心射线的介质积分；接收功率含背景与散射差分场的相干交叉项。",
                 direction_note,
                 "路径图展示各自完整源面至固定 RX 面的轨迹；高度差在共同地表弧长上插值，不外推。数值误差与接受范围见 S5c 专项报告及审查。", ""])
    if summary is not None:
        resolution = summary["power_change_resolution"]
        text.extend(["## X 主例复幅组合预算", "", "| 接收量 | 组合估计 / W^1/2 | 本阶段阈值 / W^1/2 |", "|---|---:|---:|"])
        for key, check in summary["acceptance_checks"].items():
            text.append(f"| {key} | {check['estimated_error_abs']:.9g} | {check['threshold_abs']:.9g} |")
        text.extend(["", f"X 功率变化计算值为 {resolution['estimated_change_W']:.9g} W，"
                     f"当前保守绝对误差界为 {resolution['absolute_error_bound_W']:.9g} W；方向分辨状态为{direction_status}。", ""])

    comparison = OUT / "pharlap" / "comparison.json"
    if comparison.exists():
        metrics = json.loads(comparison.read_text(encoding="utf-8"))["metrics"]
        with np.load(comparison.with_suffix(".npz"), allow_pickle=False) as saved:
            ah = _surface(saved["ah_path_ecef_km"], origin, along, side, radius)
            ph = _surface(saved["ph_path_ecef_km"], origin, along, side, radius)
            distance, error = saved["common_s_km"].copy(), saved["error_norm_m"].copy()
        np.testing.assert_allclose(np.sqrt(np.mean(error**2)), metrics["path_rms_m"], rtol=1.e-12)
        np.testing.assert_allclose(error.max(), metrics["path_max_m"], rtol=1.e-12)
        fig, axes = plt.subplots(2, 1, figsize=(10.8, 7.5), layout="constrained")
        axes[0].plot(ah[0], ah[1], color="#B21F35", lw=2.2, label="AH3D X")
        axes[0].plot(ph[0], ph[1], color="#0072B2", lw=1.6, ls="--", label="PHaRLAP X")
        axes[0].set(title="(a) 完整 X 模路径对照", xlabel="自源点起的地表弧长 (km)",
                    ylabel="物理高度 (km)", xlim=(0., max(ah[0][-1], ph[0][-1])))
        axes[0].legend(loc="upper left")
        axes[1].plot(distance, error, color="#B21F35", lw=1.8)
        axes[1].set(title="(b) 相同几何路长处的三维位置差", xlabel="自源点起的几何路长 (km)",
                    ylabel="三维位置差 (m)", xlim=(0., distance[-1]))
        axes[1].text(.04, .96, f"RMS：{metrics['path_rms_m']:.3f} m；最大差：{metrics['path_max_m']:.3f} m\n"
                                f"固定 RX 交点差：{metrics['rx_plane_position_difference_m']:.3f} m；"
                                f"群时延差：{1000. * metrics['rx_plane_group_delay_difference_us']:.3f} ns",
                     transform=axes[1].transAxes, va="top", fontsize=11)
        for ax in axes:
            ax.grid(alpha=.15)
        fig.suptitle("实际 X 分支、同介质与初态：AH3D–PHaRLAP 完整路径验证", fontsize=14)
        save(fig, "fig_s5c_x_pharlap", output_dir=OUT)
        ph_rows = [["三维位置 RMS", "m", metrics["path_rms_m"]],
                   ["三维位置最大差", "m", metrics["path_max_m"]],
                   ["固定 RX 面交点差", "m", metrics["rx_plane_position_difference_m"]],
                   ["总群时延差 AH-PH", "ns", 1000. * metrics["rx_plane_group_delay_difference_us"]],
                   ["几何路长差 AH-PH", "m", metrics["rx_plane_geometric_length_difference_m"]],
                   ["反射顶高差 AH-PH", "m", metrics["apex_height_error_m"]]]
        with (OUT / "table_s5c_pharlap.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["metric", "unit", "difference"])
            writer.writerows(ph_rows)
        text.extend(["## 同参数 PHaRLAP X 对照", "", "| 指标 | 单位 | 误差 |", "|---|---|---:|"])
        text.extend(f"| {label} | {unit} | {value:.9g} |" for label, unit, value in ph_rows)
        text.append("")
    (OUT / "table_s5c_ox.md").write_text("\n".join(text), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(10.8, 8.), layout="constrained")
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=["传播参数", "单位", "O→O", "X→X"],
                     colWidths=[.34, .13, .265, .265], loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1., 1.9)
    for (r, _), cell in table.get_celld().items():
        cell.set_edgecolor("#d0d8df")
        if r == 0:
            cell.set_facecolor("#e3edf5")
            cell.set_text_props(weight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f4f7fa")
    ax.set_title("同一背景与固定几何下的 O/X 同模接收参数", pad=16)
    fig.text(.5, .015, "两例各自采用模式对应的发射与接收偏振；O：已接受参考，X：S5c 新算。\n"
             + direction_note, ha="center", fontsize=9)
    save(fig, "fig_s5c_ox_parameters", output_dir=OUT)
    print("S5C_FIGURES_COMPLETE", str(OUT), flush=True)


if __name__ == "__main__":
    main()
