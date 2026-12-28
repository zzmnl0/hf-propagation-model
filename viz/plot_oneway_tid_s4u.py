"""Plot the S4u four-way comparison and the separate accepted S4t example."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "output2/ray_wave_oneway/s4/s4u_tid"
FIGURES = RESULTS / "figures"
COLORS = ("#0072B2", "#D55E00")


def _save(fig, name, directory=FIGURES):
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{suffix}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def _surface_coordinates(points, tx, rx, radius_km):
    radial = tx / np.linalg.norm(tx)
    along = rx - radial * np.dot(rx, radial)
    along /= np.linalg.norm(along)
    cross = np.cross(radial, along)
    lengths = np.linalg.norm(points, axis=-1)
    distance = radius_km * np.arctan2(points @ along, points @ radial)
    transverse = radius_km * np.arcsin(np.clip(points @ cross / lengths, -1., 1.))
    return distance, transverse, lengths - radius_km


def plot_geometry(data, figures=FIGURES, prefix="s4u"):
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.2), layout="constrained",
                             gridspec_kw={"height_ratios": [1.8, 1.]})
    tx, rx = data["tx_ecef_km"], data["rx_ecef_km"]
    radius = float(data["earth_radius_km"])
    for name, color, label in zip(("smooth", "tid"), COLORS, ("平滑背景", "TID 背景")):
        along, cross, height = _surface_coordinates(data[f"{name}_path_ecef_km"], tx, rx, radius)
        axes[0, 0].plot(along, height, color=color, label=label)
        axes[0, 1].plot(along, cross, color=color, label=label)
        endpoint = data[f"{name}_rx_intersection_ecef_km"]
        x, y, _ = _surface_coordinates(endpoint, tx, rx, radius)
        axes[0, 1].scatter(x, y, color=color, s=28, zorder=4)
        path = data[f"{name}_path_ecef_km"]
        for segment in (np.array([tx, path[0]]), np.array([path[-1], endpoint])):
            x, y, z = _surface_coordinates(segment, tx, rx, radius)
            axes[0, 0].plot(x, z, color="#888888", linestyle="--", linewidth=.8)
            axes[0, 1].plot(x, y, color="#888888", linestyle="--", linewidth=.8)
    for point, label, marker in ((tx, "TX", "^"), (rx, "固定 RX", "v"),
                                 (data["body_center_ecef_km"], "固定局域体", "s")):
        x, y, z = _surface_coordinates(point, tx, rx, radius)
        axes[0, 0].scatter(x, z, marker=marker, color="#333333", s=32, zorder=5)
        axes[0, 0].annotate(label, (x, z), xytext=(5, 7), textcoords="offset points", fontsize=9)
        axes[0, 1].scatter(x, y, marker=marker, color="#333333", s=28, zorder=5)
    axes[0, 0].set(title="(a) 实际背景射线与固定几何", xlabel="球面沿程 (km)", ylabel="高度 (km)")
    axes[0, 0].plot([], [], color="#888888", linestyle="--", label="低层真空延拓近似")
    axes[0, 0].legend(frameon=False)
    axes[0, 1].set(title="(b) 三维横向偏折及 RX 面交点", xlabel="球面沿程 (km)", ylabel="球面横程 (km)")
    axes[0, 1].ticklabel_format(axis="y", style="plain", useOffset=False)

    xy = data["body_plane_coordinates_m"] / 1000.
    relative = 100. * (data["body_plane_ne_tid_m3"] / data["body_plane_ne_smooth_m3"] - 1.)
    scale = max(float(np.max(abs(relative))), 1.e-12)
    image = axes[1, 0].pcolormesh(xy[..., 0], xy[..., 1], relative, shading="auto",
                                  cmap="RdBu_r", vmin=-scale, vmax=scale, rasterized=True)
    fig.colorbar(image, ax=axes[1, 0], label="TID 相对密度变化 (%)", shrink=.75)
    image = axes[1, 1].pcolormesh(xy[..., 0], xy[..., 1], data["body_plane_delta_ne_m3"] / 1.e7,
                                  shading="auto", cmap="viridis", rasterized=True)
    fig.colorbar(image, ax=axes[1, 1], label=r"固定 $\delta N_b$ ($10^7$ m$^{-3}$)", shrink=.75)
    for ax, title in zip(axes[1], ("(c) 同一物理截面的背景变化", "(d) 两背景共用的绝对局域密度扰动")):
        ax.set(title=title, xlabel="体平行方向 (km)", ylabel="体垂直方向 (km)", aspect="equal")
    fig.suptitle(f"{float(data['frequency_mhz']):g} MHz · TID 振幅 {100.*data['tid_amplitude']:g}% · 固定源 / RX / 绝对密度体", fontsize=15)
    _save(fig, f"{prefix}_geometry", figures)


def plot_responses(data, figures=FIGURES, prefix="s4u", power_scale="linear"):
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.1), layout="constrained")
    for pair, color in zip((("H00", "H01"), ("H10", "H11")), COLORS):
        values = np.array([complex(data[key]) for key in pair])
        axes[0, 0].plot(values.real, values.imag, color=color, linewidth=1)
        for key, value, marker in zip(pair, values, ("o", "s")):
            axes[0, 0].scatter(value.real, value.imag, color=color, marker=marker, s=48, label=key)
    axes[0, 0].set(title="(a) 四组接收复响应", xlabel=r"Re $H$ (W$^{1/2}$)", ylabel=r"Im $H$ (W$^{1/2}$)")
    axes[0, 0].legend(frameon=False, ncol=2)
    for key, color, label in zip(("delta_H_smooth", "delta_H_tid"), COLORS, ("平滑背景", "TID 背景")):
        value = complex(data[key])
        axes[0, 1].plot([0., value.real], [0., value.imag], color=color, marker="o", label=label)
        error = float(data[key.replace("delta_H_", "delta_error_abs_")])
        axes[0, 1].add_patch(Circle((value.real, value.imag), error, facecolor=color, alpha=.16,
                                  edgecolor=color, linewidth=.8))
    axes[0, 1].set(title="(b) 同体接收差分及复幅误差估计圆", xlabel=r"Re $\Delta H$ (W$^{1/2}$)",
                   ylabel=r"Im $\Delta H$ (W$^{1/2}$)")
    axes[0, 1].set_aspect("equal", adjustable="datalim")
    axes[0, 1].legend(frameon=False)
    for ax in axes[0]:
        ax.ticklabel_format(axis="both", style="sci", scilimits=(-2, 3), useOffset=False)
        ax.grid(alpha=.2)
    x = np.arange(2)
    for j, (key, color, label) in enumerate(zip(("power_smooth_W", "power_tid_W"), COLORS,
                                               ("平滑背景", "TID 背景"))):
        power = data[key]
        axes[1, 0].bar(x + (j - .5) * .34, power[[0, 3]], width=.32, color=color, label=label)
        terms = 100. * np.array([power[1], power[2], power[3] - power[0]]) / power[0]
        axes[1, 1].bar(np.arange(3) + (j - .5) * .34, terms, width=.32, color=color, label=label)
    axes[1, 0].set(title="(c) 固定接收端功率", ylabel="接收功率 (W)", xticks=x,
                   xticklabels=("无局域体", "有局域体"))
    axes[1, 0].set_yscale(power_scale)
    axes[1, 1].set(title="(d) 相干功率变化分解", ylabel="相对于各自背景功率 (%)",
                   xticks=np.arange(3), xticklabels=(r"$|\Delta H|^2$", "相干交叉项", "总功率变化"))
    axes[1, 1].axhline(0., color="#444444", linewidth=.7)
    for ax in axes[1]:
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("同源、同 RX、同局域体的接收端四组对照", fontsize=15)
    _save(fig, f"{prefix}_receiver_comparison", figures)


def plot_delay_doppler():
    path = ROOT / "output2/ray_wave_oneway/s4/s4t_delay_doppler/joint_32_32_hann_hann.npz"
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    delay, doppler = data["delay_s"] * 1000., data["doppler_hz"]
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.6), sharex=True, sharey=True, layout="constrained")
    maximum = 10. * np.log10(float(np.max(data["P_total"])))
    for ax, key, title in zip(axes, ("P_bg", "P_delta", "P_total"),
                               ("(a) 背景反射", "(b) 局域体差分", "(c) 相干总响应")):
        assert np.all(np.isfinite(data[key])) and np.min(data[key]) >= 0.
        power_dbw = 10. * np.log10(np.maximum(data[key], 1.e-300))
        image = ax.pcolormesh(doppler, delay, power_dbw, shading="auto", cmap="magma",
                              vmin=maximum - 70., vmax=maximum, rasterized=True)
        ax.set(title=title, xlabel="Doppler (Hz)", xlim=(-.2, .2), ylim=(1.6, 2.7))
    axes[0].set_ylabel("物理时延 (ms)")
    fig.colorbar(image, ax=axes, label="每格功率 (dBW)", shrink=.85)
    fig.suptitle("S4t 独立受控案例 · Chapman 背景 · 60 m/s 横向漂移", fontsize=14)
    fig.supxlabel("Hann 频窗 × Hann 慢时窗 · 40 s · 62.5 μs / 0.025 Hz 格距 · 窗增益未补偿", fontsize=10)
    _save(fig, "s4t_delay_doppler_reference")


def main():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 10, "axes.titlesize": 11,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    with np.load(RESULTS / "results.npz", allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    data["tid_amplitude"] = float(summary["tid_parameters"]["amplitude_list"][0])
    for key in ("H00", "H01", "H10", "H11", "delta_H_smooth", "delta_H_tid",
                "body_plane_ne_smooth_m3", "body_plane_ne_tid_m3", "body_plane_delta_ne_m3"):
        assert np.all(np.isfinite(data[key])), key
    for suffix, bg, total, delta in (("smooth", "H00", "H01", "delta_H_smooth"),
                                      ("tid", "H10", "H11", "delta_H_tid")):
        assert np.allclose(data[total] - data[bg], data[delta], rtol=1.e-10, atol=1.e-13)
        power = data[f"power_{suffix}_W"]
        assert power.shape == (4,) and power[0] > 0.
        assert np.isclose(power[3], power[0] + power[1] + power[2], rtol=1.e-10, atol=1.e-13)
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_geometry(data)
    plot_responses(data)
    plot_delay_doppler()
    print("Saved three figure pairs (PNG/PDF) to " + str(FIGURES))


if __name__ == "__main__":
    main()
