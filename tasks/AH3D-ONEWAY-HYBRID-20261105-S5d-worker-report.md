# S5d X 模两背景实施交接

后续 [S5d 独立审查](AH3D-ONEWAY-HYBRID-20261105-S5d-review.md) 决定为 **ACCEPT**，适用于本次 8 MHz、静态 `tid05`／`bubble05` 背景、固定源和固定接收端的单程 X 入射与 X 同模接收案例。本报告末尾的 `READY_FOR_REVIEW` 保留实施交接时的原始状态。

任务 `AH3D-ONEWAY-HYBRID-20261105`，细案 [S5d v1.0](AH3D-ONEWAY-HYBRID-20261105-S5d-plan.md)，授权来自用户继续单程并完善；不含双程。现有分支 `codex/ah-oneway-reflection-scattering`，工作前后 HEAD 为 `97d2708`；工作区已有大量未提交研究资料，均予保留。本实施为自检交接，独立审查结论另见阶段审查。

## 实现与运行

- `ray_wave_oneway/s5c_modes.py` 将现有 X 源、完整射线、束和窗口链扩展至 `tid05`、`bubble05`；默认 smooth 与新背景分别使用原目录和 `s5d_x_backgrounds/<背景>`。TID 使用 `_case_model("tid05")`，bubble 使用 `bubble_model(delta_max=0.05)` 的 Provider；局域增量仍按已批准基准使用 smooth Chapman 密度归一化。新背景 9 条路径分别从地面传播至固定 RX 面，非平静背景不复用旧 X 或 O 射线。
- `ray_wave_oneway/s5d_contract.py` 在源、射线、束和局域窗口记录并比对介质参数、背景、模式、源/RX、数值设置及传播合同，束另检查实际矢量源采样。两个 v1 固定数值项 `near_cutoff_n2=0.02`、`spatial_fd_scales=(0.5,1,2)` 在运行时核对并明文记录在 source JSON；其变化必须更新合同，不能复用 v1 缓存。仅无合同的历史 smooth 数据允许显式 `--allow-legacy-smooth` 回放，衍生缓存保留 legacy 标记。
- `ray_wave_oneway/s5c_results.py` 汇总并核对两背景窗口和各收敛控制的合同及误差预算；`tests/_verify_oneway_s5d.py` 覆盖完整 X 路径、RX、PH、功率闭合和介质变更拒用。`README.md` 记录正常入口和旧 smooth 回放命令。PH 接口、独立比较及图件由协作代理实施，详见阶段主报告。

## 本次实际输出

结果分别位于 `output2/ray_wave_oneway/s5/s5d_x_backgrounds/tid05/` 和 `.../bubble05/`，每个目录含 9 个 `rays_projected_x_<背景>_part*.npz`、有限束、局部窗口、各项控制、`summary.json`、`observables.csv` 及同参数 PH 对照。两背景沿路径和局域窗口比较 Provider 标量与矢量采样，最大相对差分别为 `7.53e-16` 和 `2.79e-16`；对应的磁化窗口与射线 B 一致性自检通过。两背景发射点 9 个初态、源矢量锚点和固定 RX 模板与 smooth X 的最大差均为 0；源面密度差分别约 `5.01e-317`、0 m^-3。

| 指标 | TID 5% X | bubble 5% X |
|---|---:|---:|
| 完整几何路长 / km | 572.131162 | 571.766710 |
| 群时延 / ms | 2.083366 | 2.085367 |
| 反射顶高 / km | 263.694975 | 264.074113 |
| RX 面中心射线偏心 / km（RX 半径 5 km） | 4.997050 | 4.840583 |
| 背景 RX 功率 / W | 4.4711473e-7 | 1.3537041e-3 |
| 含局域结构 RX 功率 / W | 4.4721179e-7 | 1.3539329e-3 |
| 功率变化估计 / 绝对误差界 / W | +9.7063e-11 / 5.6360e-10 | +2.28835e-7 / 3.08861e-8 |
| 功率变化方向 | 本预算下未分辨 | 本预算下已分辨 |
| PH 全程路径 RMS / 最大差 / m | 0.529188 / 2.659268 | 0.273408 / 1.932065 |

两背景 H_bg、ΔH 和 H_total 均满足既定有限采样复幅判据；零局域结构时 ΔH 与 S−S0 为 0，散射矩阵及固定 RX 复幅重建误差为 0。非简并点 X 色散残差最大分别 `3.89e-16`、`2.22e-16`，局域 Maxwell 抽样残差最大 `5.98e-8`、`3.21e-8`。局域其他模／反向出口计入预算，不视作已传播至 RX 的跨模功率。

PH 使用实际 X 初态及 X 模，两个案例标签均为 1；两背景的 PH 网格各 824857 个 Ne 节点与 Provider 逐点核对最大归一差 0，B、频率、球地、碰撞、源波矢与 RX 一致。PH 任务的实际 MATLAB 原始数据、检查和误差在各 `pharlap/` 下。TID 接收点近固定口径边界，功率数值和分辨状态应联合解释。

## 验证与复现

环境为 Windows `C:\Users\12238\.conda\envs\pytorch_cpu\python.exe`，实际以 `OPENBLAS_NUM_THREADS=1`、`OMP_NUM_THREADS=1` 和 `MKL_NUM_THREADS=1` 执行。正常入口的源、中心射线、其余射线、组装、束、主窗、分支／介质核查、控制和汇总命令见 [README](../README.md)。两背景每项控制及汇总进程均退出码 0。另执行：

```powershell
python -m py_compile ray_wave_oneway/s5c_modes.py ray_wave_oneway/s5d_contract.py ray_wave_oneway/s5c_results.py tests/_verify_oneway_s5d.py
python tests/_verify_oneway_s5d.py
python tests/_verify_oneway_s5c.py
```

上述命令退出码均为 0，分别输出 `S5D_CHECKS PASS` 与 `S5C_CHECKS PASS; X_PHARLAP PASS; O_REGRESSION PASS; POWER_CHANGE_SIGN UNRESOLVED`。正常入口在独立目录对 smooth X 的 9×9/4 层零结构案例显式回放，对 smooth O 的 31×31/40 层回归重算；两者与历史场、散射矩阵、复响应逐项最大差均为 0。测试为实施自检，不代替独立审查。

正常入口还分别使用 `--background tid05`、`--background bubble05` 且不指定输出目录运行 9×9/4 层零结构窗，两次退出码 0，确认参数分发和各自默认目录；该低网格只用于入口冒烟，不用于物理结果或误差预算。

## 范围与后续

本交付为指定 8 MHz、固定源与固定 RX、静态参数化背景下的 X→X 单程案例，未构成一般跨模接收、外部电子密度、统一 P-D/慢时产品或单程整体验收；当前 TID 功率变化正负未分辨。旧 smooth PH 数据的历史合同兼容另列延期，由阶段主报告汇总。未提交、推送或发布。

状态：READY_FOR_REVIEW。
