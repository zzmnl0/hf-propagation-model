"""Plot the repaired original 5% TID case and its numerical baseline."""
import json

import numpy as np
from matplotlib.patches import Circle

from plot_oneway_tid_s4u import ROOT, _save, plot_geometry, plot_responses, plt


RESULTS = ROOT / "output2/ray_wave_oneway/s4/s4v_tid05"
FIGURES = RESULTS / "figures"


def plot_repair_comparison(data, summary):
    path = ROOT / "output2/ray_wave_oneway/s4/s4u_tid/tid_05_101x9.json"
    old = json.loads(path.read_text(encoding="utf-8"))
    new = summary["tid"]
    keys = ("window_up_scattered_power_W", "window_x_scattered_power_W",
            "window_background_up_power_W", "window_background_x_power_W")
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5), layout="constrained")
    x = np.arange(len(keys))
    for j, (values, color, label) in enumerate(((old, "#777777", "修复前估计"),
                                               (new, "#D55E00", "修复后计算"))):
        power = np.array([values[key] for key in keys], dtype=float)
        assert np.all(np.isfinite(power)) and np.min(power) >= 0.
        axes[0].bar(x + (j - .5) * .34, np.maximum(power, 1.e-30), width=.32,
                    color=color, label=label)
    axes[0].set(title="(a) 原 5% 案例的端口反射与生成功率", ylabel="波动窗功率估计 (W)",
                yscale="log", xticks=x, xticklabels=("差分上行", "差分 X", "背景上行", "背景 X"))
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=.2)

    previous = complex(*old["DeltaH"])
    current = complex(data["delta_H_tid"])
    axes[1].plot([previous.real, current.real], [previous.imag, current.imag], color="#777777", linewidth=1.)
    axes[1].scatter(previous.real, previous.imag, color="#777777", marker="s", label="原 101×9 诊断")
    axes[1].scatter(current.real, current.imag, color="#D55E00", marker="o", label="修复后")
    axes[1].add_patch(Circle((current.real, current.imag), float(data["delta_error_abs_tid"]),
                            facecolor="#D55E00", edgecolor="#D55E00", alpha=.16))
    axes[1].set(title="(b) 固定 RX 的差分复响应与误差估计圆",
                xlabel=r"Re $\Delta H$ (W$^{1/2}$)", ylabel=r"Im $\Delta H$ (W$^{1/2}$)")
    axes[1].set_aspect("equal", adjustable="datalim")
    axes[1].ticklabel_format(axis="both", style="sci", scilimits=(0, 0), useOffset=False)
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=.2)
    fig.suptitle("端口与纵向分辨率修复 · 同一 5% TID / 源 / RX / 绝对局域体", fontsize=14)
    _save(fig, "s4v_repair_comparison", FIGURES)


def main():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 10, "axes.titlesize": 11,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    with np.load(RESULTS / "results.npz", allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    data["tid_amplitude"] = float(summary["tid_parameters"]["amplitude_list"][0])
    assert data["tid_amplitude"] == .05
    for bg, total, delta in (("H00", "H01", "delta_H_smooth"), ("H10", "H11", "delta_H_tid")):
        assert all(np.all(np.isfinite(data[key])) for key in (bg, total, delta))
        assert np.allclose(data[total] - data[bg], data[delta], rtol=1.e-10, atol=1.e-13)
    for name in ("smooth", "tid"):
        power = data[f"power_{name}_W"]
        assert power.shape == (4,) and power[0] > 0.
        assert np.isclose(power[3], sum(power[:3]), rtol=1.e-10, atol=1.e-13)
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_geometry(data, FIGURES, prefix="s4v")
    plot_responses(data, FIGURES, prefix="s4v", power_scale="log")
    plot_repair_comparison(data, summary)
    print("Saved three S4v figure pairs (PNG/PDF) to " + str(FIGURES))


if __name__ == "__main__":
    main()
