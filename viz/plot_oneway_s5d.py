"""Plot the saved three-background O/X paths, observables and PH comparisons."""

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
from ray_wave_oneway.s5b_background import OUT as BUBBLE_DIR, bubble_model
from viz.plot_oneway_s5b import load_case, save
from viz.plot_oneway_stage_briefing import _surface, configure

OUT = ROOT / "output2/ray_wave_oneway/s5/s5d_x_backgrounds"
X_SMOOTH = OUT.parent / "s5c_modes"
BACKGROUNDS = (("smooth", "平滑"), ("tid05", "5% TID"), ("bubble05", "5% bubble"))
STYLES = (("O", "#0072B2", "--"), ("X", "#B21F35", "-"))


def load_results():
    datasets, records, summaries, directories = {}, {}, {}, {}
    for background, _ in BACKGROUNDS:
        o_name = "bubble" if background == "bubble05" else background
        o_dir = BUBBLE_DIR if background == "bubble05" else O_DIR
        x_dir = X_SMOOTH if background == "smooth" else OUT / background
        directories[background] = x_dir
        summaries[background] = json.loads((x_dir / "summary.json").read_text(encoding="utf-8"))
        for branch, name, directory, ray in (
            ("O", o_name, o_dir, None),
            ("X", f"x_{background}", x_dir, f"rays_projected_x_{background}_part0.npz"),
        ):
            data, record, _ = load_case(name, directory, ray_name=ray)
            datasets[background, branch] = data
            records[background, branch] = record
    reference = datasets["smooth", "O"]
    for data in datasets.values():
        for key in ("source_origin_ecef_km", "rx_center_ecef_km", "body_center_ecef_km"):
            np.testing.assert_allclose(data[key], reference[key], rtol=0., atol=1.e-10)
    return datasets, records, summaries, directories


def table_figure(rows, labels, title, widths, stem, note):
    fig, ax = plt.subplots(figsize=(15., 4.5), layout="constrained")
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=labels, colWidths=widths,
                     loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10.5)
    table.scale(1., 2.)
    for (r, _), cell in table.get_celld().items():
        cell.set_edgecolor("#d0d8df")
        if r == 0:
            cell.set_facecolor("#e3edf5")
            cell.set_text_props(weight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f4f7fa")
    ax.set_title(title, pad=18)
    fig.text(.5, .025, note, ha="center", fontsize=9)
    save(fig, stem, output_dir=OUT)


def main():
    configure()
    OUT.mkdir(parents=True, exist_ok=True)
    data, records, summaries, directories = load_results()
    case, smooth, _ = _case_model("smooth")
    _, tid, _ = _case_model("tid05")
    _, bubble, _, _ = bubble_model()
    radius = case.earth_radius_km
    reference = data["smooth", "O"]
    origin = reference["source_origin_ecef_km"] / radius
    target = reference["rx_center_ecef_km"]
    along = target - (target @ origin) * origin
    along /= np.linalg.norm(along)
    side = np.cross(origin, along)
    paths = {key: _surface(item["path_ecef_km"], origin, along, side, radius)
             for key, item in data.items()}
    rx_s = float(_surface(target[None, :], origin, along, side, radius)[0][0])
    right = max(rx_s, *(float(path[0].max()) for path in paths.values()))
    height = 1.12 * max(item["reflection_apex_height_km"] for item in records.values())
    sg, hg = np.meshgrid(np.linspace(0., right, 281), np.linspace(0., height, 201))
    points = (radius + hg[..., None]) * (np.cos(sg / radius)[..., None] * origin
                                       + np.sin(sg / radius)[..., None] * along)
    densities = [_batch_ne(case, model.provider, points) for model in (smooth, tid, bubble)]
    if any(not np.isfinite(ne).all() or np.any(ne < 0.) for ne in densities):
        raise ValueError("invalid background density in the common full-path section")
    valid = densities[0] > .01 * densities[0].max()
    relative = [np.ma.array(100. * np.divide(ne - densities[0], densities[0],
                  out=np.zeros_like(ne), where=valid), mask=~valid) for ne in densities]
    ne_bounds = np.linspace(0., np.ceil(max(ne.max() for ne in densities) / 1.e10), 9)
    delta_bounds = np.linspace(-5., 5., 11)
    cmap = plt.get_cmap("jet", 10)
    fig, axes = plt.subplots(2, 3, figsize=(16., 8.6), layout="constrained")
    for col, (background, label) in enumerate(BACKGROUNDS):
        ne_mesh = axes[0, col].pcolormesh(sg, hg, densities[col] / 1.e10, cmap=cmap,
            norm=BoundaryNorm(ne_bounds, cmap.N), alpha=.5, shading="auto", rasterized=True)
        delta_mesh = axes[1, col].pcolormesh(sg, hg, relative[col], cmap=cmap,
            norm=BoundaryNorm(delta_bounds, cmap.N), alpha=.5, shading="auto", rasterized=True)
        axes[0, col].set_title(f"({'abc'[col]}) {label}：背景密度与完整 O/X 路径")
        axes[1, col].set_title(f"({'def'[col]}) 相对平滑背景的密度变化与全程路径")
        for ax in axes[:, col]:
            for branch, color, line in STYLES:
                path = paths[background, branch]
                ax.plot(path[0], path[1], color=color, ls=line, lw=1.9, label=branch,
                    path_effects=[pe.Stroke(linewidth=3.5, foreground="white"), pe.Normal()])
            ax.axvline(rx_s, color="#666666", lw=.8, ls=":")
            ax.set(xlim=(0., right), ylim=(0., height), xlabel="沿 TX–RX 方向的投影弧长 (km)")
            ax.grid(alpha=.12)
            ax.legend(loc="upper left", fontsize=10, framealpha=.9)
        axes[0, col].text(.96, .94, f"X−O 群时延："
            f"{1000. * (records[background, 'X']['group_delay_ms'] - records[background, 'O']['group_delay_ms']):+.2f} μs",
            transform=axes[0, col].transAxes, ha="right", va="top", fontsize=10,
            bbox=dict(facecolor="white", edgecolor="none", alpha=.85))
    axes[0, 0].set_ylabel("物理高度 (km)")
    axes[1, 0].set_ylabel("物理高度 (km)")
    fig.colorbar(ne_mesh, ax=axes[0, :], label=r"$N_e$ ($10^{10}$ m$^{-3}$)", shrink=.9)
    fig.colorbar(delta_mesh, ax=axes[1, :], label=r"$(N_e-N_{e,0})/N_{e,0}$ (%)", shrink=.9)
    fig.suptitle("三类电离层背景、模式对应源与固定 RX 几何：完整单程 O/X 对照", fontsize=15)
    save(fig, "fig_s5d_background_ox_fullpaths", output_dir=OUT)

    rows, path_rows, power_rows = [], [], []
    for background, label in BACKGROUNDS:
        for branch, _, _ in STYLES:
            record = records[background, branch]
            rows.append({"background": background, "branch": branch, **record})
            path_rows.append([label, f"{branch}→{branch}", f"{record['geometric_path_km']:.3f}",
                f"{record['group_delay_ms']:.6f}", f"{record['reflection_apex_height_km']:.3f}",
                f"{record['rx_offset_km']:.6f}", f"{record['arrival_phase_azimuth_deg']:.5f}",
                f"{record['arrival_phase_elevation_deg']:.5f}"])
            power_rows.append([label, f"{branch}→{branch}", f"{record['power_bg_W']:.6g}",
                f"{record['delta_H_abs_sqrtW']:.6g}", f"{record['power_cross_W']:+.6g}",
                f"{record['power_total_W']:.6g}", f"{record['L_bg_dB']:.6f}",
                f"{record['L_sc_eff_dB']:+.6f}", f"{record['L_total_dB']:.6f}"])
    with (OUT / "table_s5d_ox.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    note = "8 MHz、各自 1 W；O/X 各用预定义模式偏振，源面、固定 RX 几何及局域密度增量相同。"
    direction_note = "X 调制方向（本次有限采样预算）：" + "，".join(
        label + ("已分辨" if summaries[background]["power_change_resolution"]["sign_resolved_by_budget"]
                 else "未分辨") for background, label in BACKGROUNDS) + "。"
    table_figure(path_rows, ["背景", "收发模式", "几何路长\n(km)", "总群时延\n(ms)", "反射顶高\n(km)",
        "RX 交点偏移\n(km)", "来波方位\n(deg)", "来波仰角\n(deg)"],
        "三背景 O/X：完整路径与到达参数", [.12, .09, .13, .14, .12, .14, .13, .13],
        "fig_s5d_ox_path_parameters", note)
    table_figure(power_rows, ["背景", "收发模式", "背景功率\n(W)", "|ΔH|\n(W^1/2)", "相干交叉功率\n(W)",
        "总接收功率\n(W)", "背景有效损耗\n(dB)", "散射有效损耗\n(dB)", "总有效损耗\n(dB)"],
        "三背景 O/X：固定端口相干接收响应", [.105, .075, .12, .12, .135, .12, .105, .115, .105],
        "fig_s5d_ox_receive_parameters", note + "\n" + direction_note)
    text = ["# 三背景完整 O/X 单程对照", "", note,
        "smooth X 复用 S5c，全部 O 复用 S4y/S5b；tid05 与 bubble05 的 X 为 S5d 新算。",
        "图中上下两排均展示各自完整源面至固定 RX 面路径。背景密度取共同 TX–RX 大圆剖面，三维轨迹投影到沿 TX–RX 方向的弧长与物理高度。背景图不含共同局域高斯密度增量；相对密度图在平滑密度大于峰值 1% 的区域显示。", "",
        "| 背景 | 模式 | 几何路长 / km | 总群时延 / ms | 顶高 / km | RX 偏移 / km | 来波方位 / deg | 来波仰角 / deg |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    text.extend("| " + " | ".join(row) + " |" for row in path_rows)
    text.extend(["", "| 背景 | 模式 | 背景功率 / W | 差分复幅模 / W^1/2 | 相干交叉功率 / W | 总功率 / W | 背景损耗 / dB | 散射有效损耗 / dB | 总损耗 / dB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    text.extend("| " + " | ".join(row) + " |" for row in power_rows)
    text.extend(["", "总群时延为完整背景中心射线的介质积分。零碰撞例的有效损耗由源功率与固定接收模式功率之比定义，包含空间、相位及偏振耦合。", "",
        "## X 接收功率变化的数值分辨", "", "| 背景 | 功率变化计算值 / W | 保守误差界 / W | 方向状态 |",
        "|---|---:|---:|---|"])
    for background, label in BACKGROUNDS:
        resolution = summaries[background]["power_change_resolution"]
        text.append(f"| {label} | {resolution['estimated_change_W']:+.9g} | "
            f"{resolution['absolute_error_bound_W']:.9g} | "
            f"{'已分辨' if resolution['sign_resolved_by_budget'] else '未分辨'} |")
    text.extend(["", "方向状态以本次有限采样组合预算为条件。"])

    ph_rows = []
    fig, axes = plt.subplots(2, 3, figsize=(16., 8.2), layout="constrained")
    for col, (background, label) in enumerate(BACKGROUNDS):
        comparison = directories[background] / "pharlap/comparison.json"
        metrics = json.loads(comparison.read_text(encoding="utf-8"))["metrics"]
        with np.load(comparison.with_suffix(".npz"), allow_pickle=False) as saved:
            ah = _surface(saved["ah_path_ecef_km"], origin, along, side, radius)
            ph = _surface(saved["ph_path_ecef_km"], origin, along, side, radius)
            distance, error = saved["common_s_km"].copy(), saved["error_norm_m"].copy()
        np.testing.assert_allclose(np.sqrt(np.mean(error**2)), metrics["path_rms_m"], rtol=1.e-12)
        np.testing.assert_allclose(error.max(), metrics["path_max_m"], rtol=1.e-12)
        axes[0, col].plot(ah[0], ah[1], color="#B21F35", lw=2., label="AH3D X")
        axes[0, col].plot(ph[0], ph[1], color="#0072B2", lw=1.5, ls="--", label="PHaRLAP X")
        axes[0, col].set(title=f"({'abc'[col]}) {label}：完整 X 路径",
            xlim=(0., max(ah[0].max(), ph[0].max())), xlabel="沿 TX–RX 方向的投影弧长 (km)")
        axes[0, col].legend(loc="upper left", fontsize=10)
        axes[1, col].plot(distance, error, color="#B21F35", lw=1.7)
        axes[1, col].set(title=f"({'def'[col]}) 同几何路长的三维位置差",
            xlim=(0., distance[-1]), xlabel="自源点起的几何路长 (km)")
        axes[1, col].text(.04, .96, f"RMS：{metrics['path_rms_m']:.3f} m\n最大差：{metrics['path_max_m']:.3f} m",
            transform=axes[1, col].transAxes, va="top", fontsize=11,
            bbox=dict(facecolor="white", edgecolor="none", alpha=.85))
        ph_rows.append({"background": background, **metrics})
        for ax in axes[:, col]:
            ax.grid(alpha=.15)
    axes[0, 0].set_ylabel("物理高度 (km)")
    axes[1, 0].set_ylabel("三维位置差 (m)")
    fig.suptitle("三背景真实 X 分支、同参数初态：AH3D–PHaRLAP 全程路径对照", fontsize=15)
    save(fig, "fig_s5d_x_pharlap", output_dir=OUT)
    with (OUT / "table_s5d_pharlap.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ph_rows[0]))
        writer.writeheader()
        writer.writerows(ph_rows)
    text.extend(["", "## 同参数 PHaRLAP X 对照", "",
        "| 背景 | 全程 RMS / m | 最大差 / m | RX 交点差 / m | 总群时延差 AH−PH / ns | 几何路长差 / m |",
        "|---|---:|---:|---:|---:|---:|"])
    for (_, label), metrics in zip(BACKGROUNDS, ph_rows):
        text.append(f"| {label} | {metrics['path_rms_m']:.6f} | {metrics['path_max_m']:.6f} | "
            f"{metrics['rx_plane_position_difference_m']:.6f} | "
            f"{1000. * metrics['rx_plane_group_delay_difference_us']:.6f} | "
            f"{metrics['rx_plane_geometric_length_difference_m']:.6f} |")
    text.extend(["", "PH 对照支持背景中心射线；局部散射和固定接收响应另见 S5d 专项控制及独立审查。", ""])
    (OUT / "table_s5d_ox.md").write_text("\n".join(text), encoding="utf-8")
    print("S5D_FIGURES_COMPLETE", str(OUT), flush=True)


if __name__ == "__main__":
    main()
