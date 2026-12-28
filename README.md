# AH 单程反射＋散射

## S5d：TID 与 bubble 背景的 X 模链路

S5d 沿用固定 8 MHz 发射源、局域结构及接收点，对 `tid05` 和 `bubble05` 分别新算 X 模完整射线、有限束和局部磁化散射响应。各背景使用独立输出目录；X 模局域窗口以所选背景 Provider 计算介质，局域增量的幅度基准沿用既有 smooth Chapman 定义。

[S5d 独立审查](tasks/AH3D-ONEWAY-HYBRID-20261105-S5d-review.md) 的决定为 **ACCEPT**，适用于本次 8 MHz、静态 `tid05`／`bubble05` 背景、固定源和固定接收端的单程 X 入射与 X 同模接收案例。

通过正常入口计算时，以下示例以 `tid05` 为例；将背景名及目录中的 `tid05` 换为 `bubble05` 即可计算另一背景：

```powershell
$out = 'output2/ray_wave_oneway/s5/s5d_x_backgrounds/tid05'
python -m ray_wave_oneway --case fullpath-x --source --background tid05 --output-dir $out
python -m ray_wave_oneway --case fullpath-x --ray 0 --background tid05 --output-dir $out
python -m ray_wave_oneway --case fullpath-x --other-rays --workers 3 --background tid05 --output-dir $out
python -m ray_wave_oneway --case fullpath-x --assemble --background tid05 --output-dir $out
python -m ray_wave_oneway --case fullpath-x --beam --background tid05 --output-dir $out
python -m ray_wave_oneway --case fullpath-x --window --background tid05 --output-dir $out
python -m ray_wave_oneway --case fullpath-x --branch-diagnostics --background tid05 --output-dir $out
python -m ray_wave_oneway --case fullpath-x --medium-diagnostics --background tid05 --output-dir $out
python -m ray_wave_oneway --case fullpath-x --controls --workers 2 --background tid05 --output-dir $out
python -m ray_wave_oneway.s5c_results --background tid05 --output-dir $out
```

汇总还需先生成对应背景的 PHaRLAP 对照结果，详见 S5d 实施记录。改变介质、源或接收合同后应新算受影响的射线及束；合同不匹配的缓存不会被当成新案例使用。

## S5c：smooth 背景 X 模单程主例

S5c 在独立单程路线增加 8 MHz、smooth 背景的 X 入射到 X 接收链路：1 W X 极化矢量源、9 条完整介质路径、有限束、局部磁化散射窗和固定 X 接收模板。它与 O 案例共用源位置、标量波前、RX 几何及空间载波，但源和接收偏振分别选用对应的 O／X 模式。输出保存于 `output2/ray_wave_oneway/s5/s5c_modes/`；[实施报告](tasks/AH3D-ONEWAY-HYBRID-20261105-S5c-report.md) 记录同参数 PHaRLAP X 对照和误差预算，阶段验收以独立审查为准。

[S5c 独立审查](tasks/AH3D-ONEWAY-HYBRID-20261105-S5c-review.md) 的决定为 **ACCEPT**，范围为本次 8 MHz、smooth Chapman 背景的单程 X 入射与 X 同模接收主例；其他背景、一般跨模接收及单程整体完成情况不在该结论范围内。

重放既有、尚无介质合同元数据的 S5c smooth X 有限束时，显式启用旧数据回放：

```powershell
python -m ray_wave_oneway --case fullpath-x --window --allow-legacy-smooth
python -m ray_wave_oneway.s5c_results --allow-legacy-smooth
python tests/_verify_oneway_s5c.py
```

新计算的 smooth、tid05 和 bubble05 X 射线及有限束包含可读的介质、源和接收几何合同，正常复用时自动核对；不同介质不会因为源和接收点相同而共用射线。`--allow-legacy-smooth` 只用于明确回放没有合同的旧 smooth 数据，不适用于 TID 或 bubble，也不将旧数据标记为已通过介质合同验证。

静态案例的局域 O 模和反向出口作为遗漏通道记录，不能解释为固定 RX 的 O 模接收功率。`observables.csv` 包含路径、群时延、顶高、相位来波方向、功率和有效损耗；本案例不计算 Doppler 谱。当前微小功率变化的估计误差界跨越零，其方向尚未分辨。

从头计算可选择新的输出目录，在各命令后增加相同的 `--output-dir <目录>`：依次运行 `python -m ray_wave_oneway.s5c_modes --source`、`--ray 0`、`--other-rays --workers 3`、`--assemble`、`--beam`、`--branch-diagnostics`；再从 `--case fullpath-x --window` 运行主窗，以 `s5c_modes --controls --workers 2` 和 `--o-regression` 计算数值控制。PH 输入由 `python -m ray_wave_oneway.s5c_pharlap input` 生成，以安装版 MATLAB 执行 `ray_wave_oneway/matlab/oneway_s5c_pharlap.m` 后运行同模块的 `compare`；最后运行 `s5c_results` 与上述专项测试。图表可由 `python viz/plot_oneway_s5c.py` 根据已保存结果重建。

## S5b：参数化 bubble 背景

S5b 在独立单程路线中增加一个场向参数化高斯耗减背景，以同一地面源、固定接收面和局域散射体重新计算 O 模完整路径、有限束和散射响应。背景轴在泡状体中心处与背景模型的局部磁场对齐，随后在 Provider 的链路坐标中保持固定；本例使用设定的恒定模型磁场，该结构不表示全域沿真实磁力线跟随。泡状体高斯标准差尺度与局部散射增量使用的 e 折尺度分别定义。当前算例与独立审查状态见 [S5b 方案](tasks/AH3D-ONEWAY-HYBRID-20261105-S5b-plan.md) 和 [S5b 实施报告](tasks/AH3D-ONEWAY-HYBRID-20261105-S5b-report.md)。

已有完整射线和有限束时，从正常入口重新求解主散射窗与固定 RX 相干积分：

```powershell
python -m ray_wave_oneway --case fullpath-bubble --window
python -m ray_wave_oneway.s5b_results
python tests/_verify_oneway_s5b.py
python viz/plot_oneway_s5b.py
```

图表脚本读取已保存的案例与 PHaRLAP 结果，生成[完整路径背景对比](output2/ray_wave_oneway/s5/s5b_backgrounds/fig_s5b_fullpath_backgrounds.png)、[传播参数表](output2/ray_wave_oneway/s5/s5b_backgrounds/fig_s5b_parameter_table.png)和 [PHaRLAP 路径误差图](output2/ray_wave_oneway/s5/s5b_backgrounds/fig_s5b_pharlap_comparison.png)，无需重新积分路径。

从零重算可使用一个新的输出目录，保留现有结果；以下每条命令的 `--output-dir` 均显式指向该目录：

```powershell
$s5bOut = 'output2/ray_wave_oneway/s5/s5b_reproduction'
python -m ray_wave_oneway.s5b_background --check-density --output-dir $s5bOut
python -m ray_wave_oneway.s5b_background --all --workers 3 --output-dir $s5bOut
python -m ray_wave_oneway.s5b_background --ray 0 --zero --output-dir $s5bOut
python -m ray_wave_oneway.s5b_background --assemble --output-dir $s5bOut
python -m ray_wave_oneway.s5b_background --beam --output-dir $s5bOut
python -m ray_wave_oneway --case fullpath-bubble --window --output-dir $s5bOut
python -m ray_wave_oneway.s5b_background --controls --workers 2 --output-dir $s5bOut
python -m ray_wave_oneway.s5b_pharlap all --output-dir $s5bOut
python -m ray_wave_oneway.s5b_results --output-dir $s5bOut
python tests/_verify_oneway_s5b.py --output-dir $s5bOut
```

本轮前六条新算射线在逐文件元数据字段添加前启动，其来源由同轮预先写入的模型清单和完成日志记录；这六条无逐文件物理元数据的旧格式文件不会作为未来计算的可复用缓存，因此不能在原成果目录直接重跑 `--all`。新目录中新算的每条射线均包含物理元数据。

## 单程完整路径统一入口（S5a）

当前主线继续完善单程：v0.1 为限定范围的阶段验收，单程全部能力完成后再启动双程。背景／模式及完整运行链路的剩余工作见[总体计划 v1.48](tasks/AH3D-ONEWAY-HYBRID-20261105-plan.md)。

2026-11-11：S5a 实施与声明适用域的参数化 O 模单程 v0.1 已独立 ACCEPT。[版本适用域与冻结接口](tasks/AH3D-ONEWAY-HYBRID-20261105-S5-acceptance.md) [独立审查](tasks/AH3D-ONEWAY-HYBRID-20261105-S5a-review.md)

在原 AH 入口之外，通过独立的 `ray_wave_oneway` 路线运行三个完整路径参数化 O 模案例：

```powershell
python -B -m ray_wave_oneway --case fullpath-oneway --background all --output-dir output2/ray_wave_oneway/s5/s5a_fullpath
python -B tests/_verify_oneway_suite_s5a.py --fresh
```

默认重新求解局域磁化 Maxwell 窗和固定 RX 积分，复用 S4y 保存的完整九射线、波束及模拟源／接收合同；输入资产及既有 PHaRLAP、宽带和漂移谱证据的来源写入结果。可选择 `--background smooth|tid01|tid05`；增加 `--reuse-results` 显式读取 S4y 现有案例，结果标识为复用。输出目录须与原 S4y 目录分开。输出为每例原生 JSON／NPZ、统一 `summary.json`、`observables.csv` 与 `results.md`。

`L_total = L_bg + L_sc,eff` 基于同一模拟源、固定 RX 上的相干总功率定义。有效散射损耗含相干交叉项，允许为负；误差估计沿用相同输入下已完成的有限采样比较。输出中的 `group_delay_ms` 取完整 AH 中心射线的 `path_group_time_s[-1]`，单位换算为 ms；总接收复响应的相位斜率时延需由相应频率响应另行计算。当前为指定参数化背景、固定模拟端口与 O 模主支的 S5a 整合，真实天线标定、实测验证和整个 S5 总体验收另行记录。[S5a 方案](tasks/AH3D-ONEWAY-HYBRID-20261105-S5a-plan.md)

## S4y 完整路径参数化案例与正式图表

独立审查 ACCEPT 覆盖本阶段单程、O 模主支、参数化三背景与固定接收模态，以及相应宽带／漂移谱、稿件和图册。[S4y 独立审查](tasks/AH3D-ONEWAY-HYBRID-20261105-S4y-review.md)

S4y 已完成三背景完整路径、固定 RX 复场、静态宽带及漂移密度扰动谱的重算，稿图整合完成，指定参数化算例已通过独立审查 ACCEPT。正式图表统一使用源面至固定 RX 面的完整介质输运。三背景与 PHaRLAP 的中心 O 射线路径 RMS 差为 0.265／0.460／0.456 m，RX 面交点差为 0.714／0.995／0.916 m，群时延差为 1.678／6.424／5.409 ns。5% TID 与平滑背景的固定端口背景功率相差 41.35 dB。

局域散射结构命名为“参数化各向异性高斯电子密度扰动”，形状、200／4000／1200 m 的 1/e 尺度和 5% 参考幅度为数值案例设定。三背景共用同一密度增量分布，漂移谱取 60 m/s、40 s、16 kHz。完整路径频率锚点配合独立持出点检验和逐频逐慢时局域窗，静态／动态差分复谱的有限采样组合估计为 0.20491%／0.21927%。
        
正式材料见[阶段稿件](tasks/AH3D-ONEWAY-HYBRID-20261105-stage-briefing.md)、[六页图表册](output2/ray_wave_oneway/briefing_fullpath_20261109/stage_briefing_figures.pdf)、[传播与相干响应表](output2/ray_wave_oneway/briefing_fullpath_20261109/parameter_tables.md)及[谱参数表](output2/ray_wave_oneway/briefing_fullpath_20261109/spectrum_parameter_table.md)。三背景按列对照，采用离散彩虹色标与50%透明度。总体计划为v1.46，实施详见[S4y报告](tasks/AH3D-ONEWAY-HYBRID-20261105-S4y-report.md)。

```powershell
python -B -m ray_wave_oneway.s4y_fullpath rays --case smooth
python -B -m ray_wave_oneway.s4y_fullpath beam --case smooth
python -B -m ray_wave_oneway.s4y_fullpath case --case smooth
python -B -m ray_wave_oneway.s4y_pharlap all
python -B -m ray_wave_oneway.s4y_dynamic complete
python -B viz/plot_oneway_stage_briefing.py
```

## 历史阶段记录

以下按原阶段保留执行记录，当前汇报采用上列S4y完整路径产物。

S4x 已补算三背景从地面发射、经反射至首次球面落地的完整 AH／PH 背景路径。共同物理输入下，全程路径 RMS 差为 0.374／0.417／0.421 m，落点差为 0.867／0.996／0.884 m。同地面发射、同常数的完整 AH 与低层近似另作自身对照，固定 RX 面交点观测差为 1.52／0.205／0.214 mm，群时延观测差为 −0.230／−1.427／−1.508 ps。5% TID 的单档步长控制差为 3.90 mm、3.05 ps。球面地表与固定 RX 切平面分别定义，5% TID 两者的继续传播群时延约为 28.84 ns。[S4x 方案](tasks/AH3D-ONEWAY-HYBRID-20261105-S4x-plan.md) [完整对照表](output2/ray_wave_oneway/briefing_20261109/full_path_validation_tables.md)

S4w 已完成平滑 Chapman、1% TID 和 5% TID 的同参数 PHaRLAP 背景 O 波反射段对照。两端采用 6371 km 球地、8 MHz、同一完整入口状态及物理背景，AH 隔离参考匹配 PH 静态推断的两项常数。三背景三维路径 RMS 差为 0.338／0.400／0.330 m，最大差为 0.991／0.908／0.884 m。参数合同、沿迹介质差和九项传播误差见 [S4w 报告](tasks/AH3D-ONEWAY-HYBRID-20261105-S4w-report.md)及[可编辑 PH 误差表](output2/ray_wave_oneway/briefing_20261109/pharlap_error_table.md)。

阶段性成果汇报材料见[发布式讲述稿](tasks/AH3D-ONEWAY-HYBRID-20261105-stage-briefing.md)及[七页图表册](output2/ray_wave_oneway/briefing_20261109/stage_briefing_figures.pdf)。三背景按列对照，图中同时展示绝对 Ne、完整反射路径和相对密度扰动，采用离散彩虹色标与 50% 透明度。传播参数和相干接收响应分别排成表格，并提供[可编辑参数表](output2/ray_wave_oneway/briefing_20261109/parameter_tables.md)。图、表、数据及 PDF 图表册可通过 `python -B viz/plot_oneway_stage_briefing.py` 从既有结果重新生成。

S4v 已完成原 8 MHz、5% TID 固定收发四组重算。局部波动窗采用左右实际介质端口、背景半段共基转换及细纵向分层，源面采用同一物理 E/H 的 31 点求积和 41 点对照。平滑／5% TID 差分有限组合估计为 0.120241%／3.96168%，六项接收复幅满足原定判据，受控单频单 O 固定 RX 产品获独立 ACCEPT。5% 差分绝对估计为 6.88252e-7，原低功率门限为 5e-6。转折附近束矩阵结构收敛与极弱反向功率的相对收敛继续记录。S4u 的 1% 独立 ACCEPT 和第一档阶段汇报成果保留。[S4v 方案](tasks/AH3D-ONEWAY-HYBRID-20261105-S4v-plan.md) [实施报告与汇报图](tasks/AH3D-ONEWAY-HYBRID-20261105-S4v-report.md) [独立审查](tasks/AH3D-ONEWAY-HYBRID-20261105-S4v-review.md)

```powershell
python -B -m ray_wave_oneway --case ecef-ah-ground-tid05-corrected
python -B tests/_verify_oneway_ecef_matched_s4v.py
python -B tests/_verify_oneway_ecef_tid_s4u.py
python -B tests/_verify_oneway_ecef_wideband_boundaries_s4s.py
python -B viz/plot_oneway_tid_s4v.py
```

主结果、三组 PNG/PDF 图和真实 CLI／回归日志位于 `output2/ray_wave_oneway/s4/s4v_tid05/`。S4u 的 1% 结果保存在 `output2/ray_wave_oneway/s4/s4u_tid/`。总体计划已更新为 v1.42，下一主线为 S5 的代表场景整合、正常入口与适用域验收。

当前 S4t 已完成固定源、固定 RX 和参数化漂移密度扰动的 H(f,t)、联合时延—Doppler 与相干 P-D，v1.1 的正式 Hann 频窗范围独立 ACCEPT。首例采用 60 m/s 横向冻结漂移、40 s 观测、每慢时三真实锚点校准，形成 32×32 主格及 64×32 频率参考。差分联合 L2 有限采样估计为 4.0221%／3.4156%，矩形频窗的远旁瓣保留未收敛诊断。[S4t 方案](tasks/AH3D-ONEWAY-HYBRID-20261105-S4t-plan.md) [实施报告](tasks/AH3D-ONEWAY-HYBRID-20261105-S4t-report.md) [独立审查](tasks/AH3D-ONEWAY-HYBRID-20261105-S4t-review.md)

结果位于 `output2/ray_wave_oneway/s4/s4t_delay_doppler/`。正式频窗为 Hann，慢时提供矩形与 Hann，保留原始三路复响应及矩形频窗诊断。时延格距为 62.5 us，Hann 理想主瓣全宽为 250 us；Doppler 格距为 0.025 Hz。格功率保留 1 W 参考源和实际窗增益。当前近轴单 O、静止 Chapman 背景及有限采样估计的范围随合同保存。

```powershell
python -B -m ray_wave_oneway --case ecef-ah-ground-delay-doppler
python -B tests/_verify_oneway_ecef_delay_doppler_s4t.py
python -B tests/_probe_oneway_ecef_dynamic_convergence_s4t.py
python -B tests/_probe_oneway_ecef_dynamic_budget_s4t.py
```

本分支 `codex/ah-oneway-reflection-scattering` 用于独立单程反射／散射混合路线。新实现位于 `ray_wave_oneway/`，物理参数、L2 积分和空间差分配置由该包独立管理，通过适配器复用既有 AH 动力学与色散内核。

| 项目 | 原 AH 路线 | 单程反射＋散射路线 |
|---|---|---|
| 入口 | `main.py` / `main2.py` | `python -m ray_wave_oneway` |
| 配置 | `config.py` | `ray_wave_oneway/config.py` |
| 核心实现 | 既有 AH 生产模块 | `ray_wave_oneway/` |
| 输出 | 既有场景输出目录 | `output2/ray_wave_oneway/` |

## 单程路线运行

S4h 提供静态快照下的真实宽带复频响和功率—时延。背景反射后台为分层 Maxwell，短接收下段为平面 WKB，实际 AH 混合锚点单独比较。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -B -m ray_wave_oneway --case wideband-delay
python -B tests/_verify_oneway_wideband_delay_s4h.py
python -B tests/_verify_oneway_stratified_transport_s4h.py
```

结果位于 `output2/ray_wave_oneway/s4/wideband_delay/`。256 个真实频率支持同一 80 kHz 带内的 128／256 粗细格，时延 bin 为 12.5 µs，理想 Hann 零点间主瓣约 50 µs。保存实际脉冲、反馈分项、周期折回及功率归一。S4h 已独立 ACCEPT。[细案](tasks/AH3D-ONEWAY-HYBRID-20261105-S4h-plan.md) [实施报告](tasks/AH3D-ONEWAY-HYBRID-20261105-S4h-report.md) [独立审查](tasks/AH3D-ONEWAY-HYBRID-20261105-S4h-review.md)

S4g 在同一非线性背景下直接重算移动不规则体的局部波窗，输出完整 O/X Jones、固定相干源功率以及总场／散射增量多普勒谱。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -B -m ray_wave_oneway --case moving-irregularity
python -B tests/_verify_oneway_doppler_s4g.py
python -B tests/_verify_oneway_moving_irregularity_s4g.py
```

结果位于 `output2/ray_wave_oneway/s4/slow_time_doppler/`。受控周期冻结漂移采用 100／60 m/s、40 s 观测，频谱间隔为 0.025 Hz，保留 5×5／7×7、静态、零扰动、反向速度及半时间步对照。S4g 已独立 ACCEPT。[S4g 细案](tasks/AH3D-ONEWAY-HYBRID-20261105-S4g-plan.md) [实施报告](tasks/AH3D-ONEWAY-HYBRID-20261105-S4g-report.md) [独立审查](tasks/AH3D-ONEWAY-HYBRID-20261105-S4g-review.md)

S4f 非线性背景案例由现有 Chapman Provider 提供同一平面纵剖面，贯通 AH、Maxwell、真实窗口两端及 RX 端口。

```powershell
python -B -m ray_wave_oneway --case nonlinear-background
python -B tests/_verify_oneway_background_profile_s4f.py
python -B tests/_verify_oneway_nonlinear_background_s4f.py
```

正式三频 3×3 与中心 5×5 结果位于 `output2/ray_wave_oneway/s4/nonlinear_background/`，包含局部相位时延、端口功率及窗口冻结／分层对照。S4f 已获独立 ACCEPT。[S4f 细案](tasks/AH3D-ONEWAY-HYBRID-20261105-S4f-plan.md) [实施报告](tasks/AH3D-ONEWAY-HYBRID-20261105-S4f-report.md) [独立审查](tasks/AH3D-ONEWAY-HYBRID-20261105-S4f-review.md)

S4e 两横向磁化反射—散射通过以下入口运行，输出真实 AH 外段、局部矢量转折、二维散射及固定 RX 的 2×2 Jones 复响应。

```powershell
python -B -m ray_wave_oneway --case two-transverse-reflection
python -B tests/_verify_oneway_layered_reflection_s4e.py
python -B tests/_verify_oneway_two_transverse_s4e.py
```

正式案例采用三频 3×3 与中心 5×5，结果位于 `output2/ray_wave_oneway/s4/two_transverse_reflection/`。S4e 已获独立 ACCEPT，细案与总体计划分别保存。[S4e 细案](tasks/AH3D-ONEWAY-HYBRID-20261105-S4e-plan.md) [实施报告](tasks/AH3D-ONEWAY-HYBRID-20261105-S4e-report.md) [独立审查](tasks/AH3D-ONEWAY-HYBRID-20261105-S4e-review.md)

S4d 磁化分层 O/X 反射—散射案例通过以下入口运行，分别生成 O/X 五频 5×5 与中心 7×7 产品。输出位于 `output2/ray_wave_oneway/s4/magnetized_reflection/{O,X}/`。

```powershell
python -B -m ray_wave_oneway --case magnetic-reflection
python -B tests/_verify_oneway_magnetic_reference_s4d.py
python -B tests/_verify_oneway_magnetic_reflection_s4d.py
```

X 分支在实际 AH 反射相位上加入偏振修正，使用独立 Maxwell 参考检验后接入既有完整窗口反馈与固定 RX。该阶段已获独立 ACCEPT，详见 [S4d 细案](tasks/AH3D-ONEWAY-HYBRID-20261105-S4d-plan.md)、[实施报告](tasks/AH3D-ONEWAY-HYBRID-20261105-S4d-report.md) 与 [独立审查](tasks/AH3D-ONEWAY-HYBRID-20261105-S4d-review.md)。

在仓库根目录、配置好原项目 Python 依赖后执行。

```powershell
python -B -m ray_wave_oneway --case reflection
python -B tests/_verify_oneway_reflection_s4c.py
python -B tests/_verify_oneway_ah_adapter.py
python -B tests/_verify_oneway_route_isolation.py
```

反射入口生成五个频点及 7×7 对照的 AH 反射—Maxwell 散射—固定 RX 复响应，结果位于 `output2/ray_wave_oneway/s4/reflection/`。反射验证器读取该入口生成的产物并重放验证。

既有 S4a 受控磁化散射案例通过无参数入口运行，生成 13 个频点和 9 个慢时间切片，结果位于 `output2/ray_wave_oneway/s4/observables/`。

```powershell
python -B -m ray_wave_oneway
python -B tests/_verify_oneway_observables_s4.py
```

## 当前研究进度

S1/S2/S3 和 S4 各受控阶段按各自范围验收。S4t v1.1 已在固定地面源、球地心 AH 反射与固定 RX 链路上形成实际移动体的联合时延—Doppler，正式 Hann 频窗产品独立 ACCEPT，矩形频窗保留旁瓣失配诊断。下一主线为共享 NeProvider 的横向非均匀 TID 代表场景，先以单频固定收发检验复场接续、三响应和接收方向。[总体计划与参考文献](tasks/AH3D-ONEWAY-HYBRID-20261105-plan.md) [S4t 报告](tasks/AH3D-ONEWAY-HYBRID-20261105-S4t-report.md)

- [总体计划](tasks/AH3D-ONEWAY-HYBRID-20261105-plan.md)
- [S4 细化方案](tasks/AH3D-ONEWAY-HYBRID-20261105-S4-plan.md)
- [S4 实施报告](tasks/AH3D-ONEWAY-HYBRID-20261105-S4-report.md)
- [S4 独立审查](tasks/AH3D-ONEWAY-HYBRID-20261105-S4-review.md)
- [S4c 反射复场细案](tasks/AH3D-ONEWAY-HYBRID-20261105-S4c-plan.md)
- [S4c 实施报告](tasks/AH3D-ONEWAY-HYBRID-20261105-S4c-report.md)
- [S4c 独立审查](tasks/AH3D-ONEWAY-HYBRID-20261105-S4c-review.md)

### S4q 同源有限场反射散射入口

从 `code/` 执行，使用项目 Python 环境。

```powershell
$env:OPENBLAS_NUM_THREADS='2'
$env:OMP_NUM_THREADS='2'
python -B -m ray_wave_oneway --case ground-localized-full-b
python -B tests/_verify_oneway_ground_localized_s4q.py
```

同一个 8 km 半径、总功率 1 W Gaussian 源与固定地面 RX，经实际照射位置的二维局域 Ne 包络、全波散射和反射反馈，得到背景、总场和差分复响应。背景／总场模板功率约为 0.153947／0.152684 W，保留相干交叉项。150→180 km 的差分变化约为 0.1796%，主网格谱细化约为 0.0123%。正常热路径约 210.77 s，37 项专项及相邻回归通过，独立审查 ACCEPT。

缺失时包内自动生成 S4p Gaussian、180 km 域和 150 km 分辨率参考，已有一致产物则复用。完整清空产物后的冷启动尚未整批实测，调度分支已检查。早期参考的输入合同按事后重建记录，新运行保存完整合同。

150 km 数组为周期空间表示，收敛结论绑定本次指定 RX。球地心 AH 复场及完整链路宽带／P-D 继续接续。[S4q 细案](tasks/AH3D-ONEWAY-HYBRID-20261105-S4q-plan.md) [实施报告](tasks/AH3D-ONEWAY-HYBRID-20261105-S4q-report.md) [独立审查](tasks/AH3D-ONEWAY-HYBRID-20261105-S4q-review.md)

### S4p 完整 B 地面接续入口

从 `code/` 执行。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -B -m ray_wave_oneway --case ground-periodic-full-b
python -B -m ray_wave_oneway --case ground-gaussian-full-b
python -B tests/_verify_oneway_full_field_reflection_s4p.py
python -B tests/_verify_oneway_ground_periodic_s4p.py
python -B tests/_verify_oneway_ground_gaussian_s4p.py
```

两个正常入口均已运行成功。完整 B 反射、周期地面、Gaussian 背景专项分别为 13／13、18／18、14／14 通过，原 Bv-only 回归 24／24 通过。周期胞总响应为 H_total≈−0.149895+0.815124i，3×3→5×5 散射差分约 1.663%。完整 Gaussian 背景为 H_bg≈0.380477+0.078840i，60→90 km 域差约 2.392%，三项分别获受控范围独立 ACCEPT。

本阶段地面复通道采用受控平面分层介质，实际球地心 AH 几何另行保存。Gaussian 响应由电离层反射 E/H 的有限模板积分与非周期界面直返复幅组成；完整非周期总场数组及同源有限场散射继续接续。260 m 周期胞与 8 km 完整源分别采用各自的源和 RX 合同。[S4p 细案](tasks/AH3D-ONEWAY-HYBRID-20261105-S4p-plan.md) [实施报告](tasks/AH3D-ONEWAY-HYBRID-20261105-S4p-report.md) [独立审查](tasks/AH3D-ONEWAY-HYBRID-20261105-S4p-review.md)

### S4i 宽带 AH 混合入口

从 `code/` 执行。

```powershell
& 'C:\Users\12238\.conda\envs\pytorch_cpu\python.exe' -B -m ray_wave_oneway --case wideband-ah
& 'C:\Users\12238\.conda\envs\pytorch_cpu\python.exe' -B tests/_verify_oneway_wideband_ah_s4i.py
```

结果目录为 `output2/ray_wave_oneway/s4/wideband_ah/`。全频采用分层 AH 作用量及完整偏振输运，局部 Maxwell 计算转折，11 个实际 ECEF AH 射线锚点负责独立对照，接收下段采用 `planar_wkb`。正式验收 29/29、回放 18/18、上段专项 13/13、S4h 回归 20/20。全频反射块最大差 1.546e-3、复脉冲 L2 最大差 5.701e-4，Hann 首反馈总功率相对全波差约 8.2%，用于弱回波强度比较时继续做针对性收敛。[S4i 细案](tasks/AH3D-ONEWAY-HYBRID-20261105-S4i-plan.md) [实施报告](tasks/AH3D-ONEWAY-HYBRID-20261105-S4i-report.md) [独立审查](tasks/AH3D-ONEWAY-HYBRID-20261105-S4i-review.md)

### S4j 联合时延—Doppler 入口

前置为 S4h `wideband-delay` 与 S4i `wideband-ah` 的逐频资产。从 `code/` 按以下顺序运行首次联合计算。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
& 'C:\Users\12238\.conda\envs\pytorch_cpu\python.exe' -B -u -m ray_wave_oneway --case joint-delay-doppler
& 'C:\Users\12238\.conda\envs\pytorch_cpu\python.exe' -B -u -m ray_wave_oneway --case joint-delay-doppler-grid7
& 'C:\Users\12238\.conda\envs\pytorch_cpu\python.exe' -B -u -m ray_wave_oneway --case joint-delay-doppler
& 'C:\Users\12238\.conda\envs\pytorch_cpu\python.exe' -B -u tests/_verify_oneway_joint_delay_doppler_s4j.py
```

首次主入口生成 256 频×40 实际慢时的主数据。7 格参考未齐时返回 `PENDING_REFERENCE`、退出码 1，并提示下一条参考命令；参考完成后重跑主入口汇总正式验收。当前工作区已具备完整参考，可直接执行主入口与回放。

结果位于 `output2/ray_wave_oneway/s4/joint_delay_doppler/`。主入口 28/28、主回放 16/16、参考入口 9/9、参考回放 19/19，独立审查 ACCEPT。5→7 的 128 共同频四窗峰功率相对差最大 0.00408%，源归一 Jones 差最大 1.11516e-6。40 个实际状态按 10 s 周期构造 160 点、40 s 变换窗，Hann 相邻窗瓣按窗口响应解释。初始 3→5 弱峰 45.39% 超限及 S4i 的 8.2% 全波差异继续保留。[S4j 细案](tasks/AH3D-ONEWAY-HYBRID-20261105-S4j-plan.md) [报告](tasks/AH3D-ONEWAY-HYBRID-20261105-S4j-report.md) [审查](tasks/AH3D-ONEWAY-HYBRID-20261105-S4j-review.md)

### S4k 参数化三维背景入射入口

在 `code/` 运行。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m ray_wave_oneway --case parameterized-incident
python tests/_verify_oneway_parameterized_incident_s4k.py
```

输出位于 `output2/ray_wave_oneway/s4/parameterized_incident/`。本入口追踪球地心参数化背景中的实际 O/X 上行射线，以群速度定义局部窗口法向，保留实际切向波矢，并计算共同功率归一端口上的真实背景／总 Ne 全波矩阵及差分复场。参数独立记录于 `ray_wave_oneway/parameterized_incident_config.py`。正式尺度、原始短尺度失败和弱边带精度按细案与产物分别记录。[S4k 细案](tasks/AH3D-ONEWAY-HYBRID-20261105-S4k-plan.md)

S4k 在实际入射接口和主要共同通道范围获得独立 ACCEPT。正常入口 31/31、回放 55/55。完整角谱复向量误差仍约 6%，入射端口归一功率、差分场功率及相干交叉项分别保存。[实施报告](tasks/AH3D-ONEWAY-HYBRID-20261105-S4k-report.md) [独立审查](tasks/AH3D-ONEWAY-HYBRID-20261105-S4k-review.md)

### S4o 有限源 AH 入射与共同窗口接续入口

```powershell
python -B -m ray_wave_oneway --case source-incident
python tests/_verify_oneway_source_receiver_s4o.py
python tests/_verify_oneway_uniform_gaussian_s4o.py
python tests/_verify_oneway_inbound_controls_s4o.py
```

默认沿用 10 MHz、85°、1 W 和 5 km 半径 Gaussian 源。在中心 up 坐标 200 km 的真实倾斜面重新求值源 E/H，经约 30.122 km 的 O/X 九点 AH 输运，在同一 500×600 m² 物理窗口相干组合并重新计算局部全波反馈，复用已接受的 162 束九点出射输运到固定有限模板。入口复用此前 S4l／S4m 数据，输出保存于 `output2/ray_wave_oneway/s4/s4o/`。

主 CLI 退出 0，主链回放 36／36 通过，独立审查 ACCEPT。窗口实际截获约 7.576 mW，有限 Gaussian 窗口点复 E/H 误差约 1.1473%，固定模板 H_total 最大相对差约 0.006138%。同源全波对照覆盖共同窗口及其后出射链，实际背景入射另以有限束、细化、边缘与局部方程核验。完整反射下行和地面 RX 为下一主线。[细化方案](tasks/AH3D-ONEWAY-HYBRID-20261105-S4o-plan.md) [实施报告](tasks/AH3D-ONEWAY-HYBRID-20261105-S4o-report.md) [独立审查](tasks/AH3D-ONEWAY-HYBRID-20261105-S4o-review.md)

### S4n 地面矢量源与匹配面入口

```powershell
python -B -m ray_wave_oneway --case ground-source
python tests/_verify_oneway_ground_source_s4n.py
```

输出位于 `output2/ray_wave_oneway/s4/ground_source/`。默认受控例采用 10 MHz、85° 仰角、5 km 半径的 TE 矢量 Gaussian 角谱和 40 km／256×256 计算胞。地面等效切平面的向上 Poynting 通量归一为 1 W，在 195／200 km 公共 ECEF 匹配面保存物理复 E/H、相位参考、波前 Hessian、当地四态端口基底及系数。

正常 CLI 与专项验证均退出 0，71／71 检查通过，独立只读回放和补充核验后获首段 ACCEPT。完整计算胞功率约 1 W，200 km 的 ±10 km 有限区域截获约 0.999823 W。匹配面至共同散射窗口的 AH 入射已由 S4o 完成。[细化方案](tasks/AH3D-ONEWAY-HYBRID-20261105-S4n-plan.md) [实施报告](tasks/AH3D-ONEWAY-HYBRID-20261105-S4n-report.md) [独立审查](tasks/AH3D-ONEWAY-HYBRID-20261105-S4n-review.md)

### S4m 三维 AH 射线束复场输运入口

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -B -m ray_wave_oneway --case parameterized-transport
python -B -m ray_wave_oneway --case parameterized-transport-1km-reference
python -B -m ray_wave_oneway --case parameterized-transport-1km
python tests/_verify_oneway_ray_bundle_s4m.py
python tests/_verify_oneway_parameterized_transport_s4m.py O
python tests/_verify_oneway_parameterized_transport_s4m.py X
python tests/_verify_oneway_parameterized_transport_s4m.py O long
```

300 m 输出位于 `output2/ray_wave_oneway/s4/parameterized_transport/`，1 km 位于其 `long_1km/`。每个入射分支有 162 束，每束九条实际空间射线，恢复物理束面积、波前混合项和完整偏振输运，再计算固定有限 E/H 模板的总场及散射增量复响应。精确内部场驱动对照与自主前向近似链路分别保存。

300 m／1 km 的 O/X 均已获限定范围独立 ACCEPT。默认 300 m 命令覆盖 O/X，默认 1 km 命令覆盖 O。单支选择使用 `--branch O` 或 `--branch X`，独立保存分支汇总。1 km X 的完整结果保存在独立分支汇总。当前案例采用无碰撞、分离模态、非焦散背景及 1 W 参考照明，实际 TX→RX 功率和一般三维完整反射／P-D 继续接续。[细化方案](tasks/AH3D-ONEWAY-HYBRID-20261105-S4m-plan.md) [实施报告](tasks/AH3D-ONEWAY-HYBRID-20261105-S4m-report.md) [独立审查](tasks/AH3D-ONEWAY-HYBRID-20261105-S4m-review.md)

### S4l 参数化三维局部接收入口

本入口依赖匹配的 S4k 入射产物。在 `code/` 首次运行以下流程，已有匹配入射时可从第二条命令开始。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m ray_wave_oneway --case parameterized-incident
python -m ray_wave_oneway --case parameterized-receiver
python tests/_verify_oneway_galerkin_s4l.py
python tests/_verify_oneway_parameterized_receiver_s4l.py
```

输出位于 `output2/ray_wave_oneway/s4/parameterized_receiver/`。新求解器独立控制波模数与材料积分采样，60 m 局域扰动窗口和 300 m 实际背景外延采用完整双向 Maxwell 级联。固定有限 E/H 接收模板给出 `H_bg`、`H_total`、`DeltaH` 与相干功率，AH 出射路径在同一面给出真实交点、作用量、群时延及波矢／群速度传播方向角。参考照明为 300000 m² 上 1 W，大小胞保持相同功率密度及同一物理接收模板。[S4l 细案](tasks/AH3D-ONEWAY-HYBRID-20261105-S4l-plan.md)

S4l 已获限定范围独立 ACCEPT。O/X 各 12 档实际数据，88/88 接收响应比较和 12/12 物理控制通过。数据由首轮正常 CLI、四份追加物理解算和 refinement CLI 汇总形成，当前默认每支路完整 12 档命令尚未从零整批重跑。[实施报告](tasks/AH3D-ONEWAY-HYBRID-20261105-S4l-report.md) [独立审查](tasks/AH3D-ONEWAY-HYBRID-20261105-S4l-review.md)

## 既有模型详细使用手册

**研究项目**：李慧敏-22  复杂电离层环境短波反射/散射混合传播机理及建模研究

**测试链路**：TX @ 30°N 120°E → RX @ 1169 km，f = 10 MHz，2020-06-01 12:00 UT

**当前生产链**：`main.py`/`main2.py` -> `models/unified_hybrid_pipeline.py` -> ECEF AH3D/P2P；坐标由 `AH3D_COORDINATE_MODEL` 指定，现默认 WGS84 测地纬经高，也支持显式球形地心坐标。旧2D/local-Cartesian射线、P2P、local_2p5d PE及tube/radar源码已移至`legacy/`，禁止生产模块导入。

**文档边界**：第3至10节保留Phase 1-7历史实现说明，所列`legacy.models.*`只能用于旧结果复核，不代表当前生产接口。A4当前执行状态与验收以`word/a4_pharlap_external_validation_implementation_plan.txt`和`word/a4_c1_prep_chapman_high_low_implementation_plan.txt`为准。

## AH3D 生产与研究精度：L2（2026-11-03）

直接 ECEF 模型、正式 fan 和 P2P 求解统一默认 `L2`，`rtol=1e-10`，位置绝对容差 `1e-8 km`，无量纲波法线容差 `atol_p=1e-12`，初始步长 `0.002 km`，最大步长 `0.5 km`。积分状态保存物理波矢 `k`，实际消费 `atol_k=k0*atol_p`，按本次频率计算，实际设置随轨迹元数据保存。`0.015625 km` 是正式生产和科研的空间差分默认基步及正式配置上限，细结构可使用更小基步。单程反射与散射模块共用这套设置。`0.03125 km` 可通过底层显式参数复现名义档对照。

正式 API 和 `main2.py` 的 P2P 档位只接受 L2；同档的最终结果复用 L2 收敛轨迹，若有回算则仍使用 L2。旧 `smoke`、`research`、`reference` 和自定义配置只保留为底层显式诊断或历史复核用途。高精度通常增加射线积分时间，正式全场景、P2P 完整性及一般三维物理资格仍须分别验证；不能把短程回归或旧版本结果当成这些验收。历史数据及其绑定的旧源版本保留在任务快照中，活动代码更新后旧清单的活动路径哈希会按预期变化。

---

## P3 径向无磁兼容模式（2026-10-09）

统一请求 `UnifiedPropagationRequest(..., plasma_coefficient=None)` 及直接 ECEF AH 模型省略系数时，普通物理模式采用 `config.AH3D_PLASMA_COEFFICIENT_SI=80.61638587963631`（Hz^2 m^3，已接受 SI_AFFINE 参考的冻结值，见 `S/run_reference.py`）。显式有限正值优先；PH 兼容模式保留 `80.61638494312905`。传入 `plasma_coefficient=config.K_FP**2` 可复现旧普通模式系数。ECEF 碰撞吸收消费射线元数据中的实际系数并校验，旧射线缺字段时回退 `K_FP**2`。共享 `config.K_FP`、Ne 生成及低层独立色散/吸收函数的省略参数默认保持原值。该局部修复不提升 PH 专属资格、完整 S3 或一般三维/O-X 验收状态。

`UPDATE2['PHARLAP_RADIAL_B0']` 是显式、默认关闭的实验兼容配置：统一等离子体系数为 `80.61638494312905`，空间差分基准为 `0.125 km`。直接 ECEF 模型通过 `compatibility_mode="pharlap_radial_b0"` 使用同一配置；Provider 必须显式采用 `interpolation='radial_hermite'`。普通物理模式使用上述 SI 系数和 L2 差分默认值。

支持范围限定为半径 6371 km 球面、横向均匀径向网格、零磁场、无碰撞；内部局部传播不得穿越非零密度边界。中心节点斜率 Hermite 的整个区间必须非负，输入不满足时明确拒绝。当前原光滑入口输入在 18–20 km 单元产生负密度，不能通过裁剪继续执行，也不能据此声明全程兼容通过。实施与科学验收分别记录于 P3 报告。

`trajectory_group_path_km` 来自原始积分时间状态。既有 `trajectory_group_tangent_ecef` 仍是位置弦估计；它不代表完整 Hamiltonian 群速度导数。无磁轨迹比较使用明确的物理方向导数。

直接构造示例（`Ne_m3` 的轴序为纬度、经度、高度；输入须满足上述适用域）：

```python
from models.ne_provider_geocentric import GeocentricGridNeProvider3D
from models.ray_tracer_ah_3d_ecef import RefractiveIndexAH3DECEF

provider = GeocentricGridNeProvider3D(
    Ne_m3, latitude_deg, longitude_deg, height_km,
    earth_radius_km=6371.0, interpolation="radial_hermite")
model = RefractiveIndexAH3DECEF(
    provider, earth_radius_km=6371.0, freq_MHz=10.0,
    gyro_MHz=0.0, collision_s=0.0,
    compatibility_mode="pharlap_radial_b0")
```

统一流水线通过 `UPDATE2['PHARLAP_RADIAL_B0']['enable']=True` 启用，并要求请求显式使用球面坐标、同一径向 Provider 和零磁场。启用开关不会把不支持的 IGRF 或 WGS84 请求自动改成球面无磁请求。完整入口一致性例子见 `tests/_verify_p3_compatibility.py`。省略兼容参数且保持开关关闭即使用默认物理模式。

径向物理背景可显式选择 `GeocentricGridNeProvider3D(..., interpolation="radial_pchip")`，并使用普通 AH3D 模式（不设置 `compatibility_mode`）。此选项要求横向均匀、有限非负节点、至少三个高度节点及真空填充值，采用区间内保形 PCHIP；非零密度边界以外仍拒绝查询。零端点向真空延续不自动保证导数连续，光滑入口须另查端点斜率。常规场景工厂已有纵向 PCHIP，不受该新增选项影响。

该物理选项不表示复现 PHaRLAP 未公开的入口规则。独立物理验收与 PH 等价验收分开记录，P4 准入修订见 [文档核查与后续方案](word/a4_c1m_ph_documentation_and_physical_followup_20261009.txt)。

## 目录

1. [快速上手](#1-快速上手)
2. [目录结构](#2-目录结构)
3. [整体数据流](#3-整体数据流)
4. [模块详解](#4-模块详解)
5. [参数速查表](#5-参数速查表)
6. [输出格式](#6-输出格式)
7. [场景运行示例](#7-场景运行示例)
8. [验证脚本汇总](#8-验证脚本汇总)
9. [常见修改方法](#9-常见修改方法)
10. [性能参考](#10-性能参考)
11. [参考文献](#11-参考文献)

---

## 1. 当前生产入口与正式测试

当前支持入口是 `main.py`、`main2.py` 和 `models/unified_hybrid_pipeline.py` 的 ECEF AH3D 接口。正式生产与测试禁止调用项目 `legacy/`；后续历史章节中的旧 API、测试和图形命令仅供查阅。

```powershell
# 从 code/ 运行；完整场景计算可能耗时较长
conda run -n pytorch_cpu python main.py
conda run -n pytorch_cpu python main2.py

# 正式轻量检查：精确测试集合、运行时 legacy 防护、结果写入新目录
conda run -n pytorch_cpu python tests/_run_production_checks.py --help
```

正式集合及历史排除清单以该 runner 为准，不应遍历 `tests/_verify_*.py` 全部执行。特别是名称包含 AH3D、physics 或 group_path 的旧测试，可能测试的是历史模块。

- 原 `ABSORPTION` D-layer 配置只保留废弃输入的拒绝契约；当前吸收使用 `UPDATE2.ABSORPTION_COMPLEX` 的 ECEF 路径积分。
- 旧 `PE_COUPLING` 的启用或功率应用请求明确拒绝。B1 的 `models/vector_pe_3d.py` 是单独在研接口，不通过旧局部 PE 入口启用。
- `legacy/` 和冻结实验工具保持原路径；正式测试不执行它们。P2 版本化脚本按各自 manifest 引用，不能只保留最新文件名。
- 有效源码、测试和 TXT 计划跟踪到 Git；`output/`、`output2/`、缓存和临时工作目录继续遵循 `.gitignore`。其他任务未提交文件不由清理任务夹带提交。

P3-0-0 实施与验收见 [清理报告](word/a4_c1m_p3_0_0_cleanup_report_20261009.txt)。此阶段不改变色散、空间差分或物理求解参数。

**依赖**：`numpy scipy matplotlib iri2016 ppigrf pyproj`。WGS84 站点和复合场链路切片使用 `pyproj` 椭球测地线。Windows 控制台诊断使用 ASCII；文档采用 UTF-8。

---

## 2. 目录结构

```
code/
├── config.py                     # 全局参数（唯一配置入口）
├── utils.py                      # 物理工具函数（EM、功率、坐标、地磁）
├── main.py                       # 场景驱动脚本（9 个场景函数）
│
├── models/
│   ├── ne_provider_geocentric.py       # 正式球形地心/ECEF Ne Provider
│   ├── ray_tracer_ah_3d_ecef.py        # 正式 ECEF AH3D DOP853 射线
│   ├── point_to_point_ah_3d_ecef.py    # 正式 ECEF P2P 有界求根
│   ├── scenario_provider_factory.py    # 统一场景 Provider 工厂
│   ├── unified_hybrid_pipeline.py      # main/main2 正式统一传播入口
│   ├── pd_spectrum.py                  # 正式 P-D 谱与主模式识别
│   ├── ionosphere_model.py             # 共享 IRI/参数化场基础
│   ├── ionosphere_components_3d.py     # 三维扰动分量
│   ├── dispersion_ah.py                # Appleton-Hartree 色散
│   └── scatter_*.py                    # 散射统计与诊断模块
│
├── legacy/                       # historical_reference_only，不进入生产链
│   ├── models/                   # 旧2D/local射线、P2P、PE、tube/radar
│   ├── analysis/                 # 依赖旧坐标的参数扫描
│   ├── viz/                      # 旧2D Ne背景图
│   └── _bench.py                 # 旧基准入口
│
├── viz/
│   └── plot_utils.py             # 正式 ECEF/geocentric 绘图函数
│
├── analysis/
│   ├── compare_pd.py             # 实测 vs 模型 P-D 谱比对（CLI）
│   └── mode_analyzer.py          # 模式特征分析工具（CLI）
│
├── tests/
│   ├── _verify_part0.py          # 导入健全性
│   ├── _verify_part1.py          # IonosphereModel 验证
│   ├── _verify_part2.py          # 二维射线追踪验证
│   ├── _verify_part3.py          # P2P 变分验证
│   ├── _verify_part4.py          # Es 模型验证
│   ├── _verify_part5.py          # PE/SSF 验证
│   ├── _verify_part6.py          # 混合 pipeline 验证
│   ├── _verify_radar.py          # OTH 雷达几何验证
│   ├── _verify_OX.py             # O/X 磁离子分裂验证
│   ├── _verify_absorption.py     # D 层吸收验证
│   ├── _verify_absorption_3d.py  # 三维功率链 D 层吸收验证
│   ├── _verify_group_path.py     # 几何路径/群路径/群延迟公式验证
│   ├── _verify_p2p_jacobian.py   # 三维 P2P forward/central Jacobian 验证
│   ├── _verify_scatter_coupling.py # 三维 Born/Rytov/MPS 耦合验证
│   ├── _verify_spreadf.py        # Spread-F 相位屏验证
│   ├── _verify_tube.py           # 二维流管追踪验证
│   ├── _verify_phase5.py         # Phase 5：三维背景 + 多方向 TID 验证
│   ├── _verify_phase6.py         # Phase 6：三维射线 + Born/Rytov 验证
│   └── _verify_phase7.py         # Phase 7：泡/流管/BG/屏/MPS 验证
│
├── upgrade_plan_3d_scatter.txt   # Phase 5/6/7 技术路线图
└── output/                       # 生成图 / CSV（gitignored）
```

---

## 3. 整体数据流

### 3.1 二维路径（主线，Phase 1–4）

```
config.py
    |
    v
IonosphereModel.build_Ne_field(BG_X, BG_Z)   [M1]
    ├─ IRI-2016 背景 profile  (iri2016.IRI)
    ├─ TID 扰动               (Hooke 1968, enable=TID['enable'])
    ├─ Es 薄层                (Hao 2017,   enable=ES['enable'])
    ├─ 等离子体泡             (Gaussian,   enable=BUBBLE['enable'])
    └─ Spread-F               (Rino 1979,  enable=SPREAD_F['enable'])
    |
    v  Ne_2d (Nx, Nz) [m^-3]
    |
    v
RefractiveIndex(Ne_2d, BG_X, BG_Z, FREQ_MHZ)           各向同性  [M2a]
RefractiveIndexAH(Ne_2d, BG_X, BG_Z, FREQ_MHZ, 'O'/'X') Appleton-Hartree
    |
    ├──[tube_mode=False]──────────────────────────────────────────────────
    |   find_all_rays_p2p(tx, rx, n_model, freq) -> rays [M2b]
    |       光程泛函 S = sum n(mid)*|seg|，梯度下降 + 弹簧平滑
    |
    └──[tube_mode=True]───────────────────────────────────────────────────
        TubeRayTracer.compute(tx, x_tgt, Pt, Gt, Gr, sigma0) -> modes [A3]
            扇形扫射 -> 相邻射线对 -> Newton 精化 -> Coleman 功率公式
    |
    v
Power pipeline（每条 ray）:
    Friis / 雷达方程 / Coleman 流管  ->  D层修正  ->  Es修正  ->  PE/SSF修正
    |
    v
build_pd_spectrum() -> tau_ax, pd_W
identify_main_mode() -> main_mode, ranked_modes, summary
```

### 3.2 三维路径（Phase 5–7）

```
IonosphereModel.build_Ne_field()  (同二维，建 Ne_2d 背景)
    |
    v
RefractiveIndex3D(Ne_2d, BG_X, BG_Z, FREQ_MHZ,
                  tid_params=TID,            # 三维 TID（ky != 0）
                  bubble_3d_params=BUBBLE_3D, # 场向椭球耗空
                  earth_flat=True)           # Jones 1975 展平

    n2(x, y, z):
        z_phys = z_cart - (x^2+y^2)/(2*RE)
        Ne_tot = Ne_bg + dNe_TID - Ne_bubble  （可叠加）
        n2     = max(1 - fp^2/f^2, 1e-6) * (1+z_phys/RE)^2
    |
    ├──[单射线]──────────────────────────────────────────────────────────
    |   trace_single_ray_3d(tx, beta_deg, az_deg, n3d) -> ray_3d [M2d]
    |       state = [x,y,z,kx,ky,kz], Haselgrove RK4, on-shell renorm
    |
    ├──[P2P]────────────────────────────────────────────────────────────
    |   find_all_rays_3d(tx, rx, n3d, freq, p2p_params=P2P_3D) [M2e]
    |       Newton(beta,az)，2x2 Jacobian 可选 forward / central 差分
    |
    └──[流管]───────────────────────────────────────────────────────────
        TubeRayTracer3D.compute(tx, x_tgt, Pt, Gt, Gr, sigma0) [A3b]
            F_focus_3d = sqrt(F_focus_el * F_focus_az)
            A_tube_3d  = delta_x * delta_y
    |
    v
散射模块（Phase 6/7，按 scatter_selector 选择）:
    scatter_phase_variance() -> sigma_phi^2
        < 0.1   -> Born  (scatter_born.py)
        0.1-10  -> Rytov (scatter_rytov.py)
        >= 10   -> MPS   (scatter_phase_screen.py)
    scatter_coupler.apply_scatter_regime_3d()
        给三维 mode dict 添加 scatter_method / sigma_phi / Born 或 Rytov 诊断字段

Es 各向异性散射（Phase 7）:
    booker_gordon_sigma_v(freq, Cs, Ne, L_perp, L_para, p_es, aspect)
        von Karman 谱 (perp) x Gaussian 方位角滤波器 (para)
```

---

## 4. 模块详解

### M1 — IonosphereModel

**文件**：`models/ionosphere_model.py`

```python
from models.ionosphere_model import IonosphereModel
import config as cfg

iono = IonosphereModel(
    iri_params      = {'dt': cfg.IRI_DT, 'lat': cfg.IRI_LAT, 'lon': cfg.IRI_LON},
    tid_params      = {**cfg.TID,      'enable': True},   # 可选
    es_params       = {**cfg.ES,       'enable': True},   # 可选
    bubble_params   = {**cfg.BUBBLE,   'enable': True},   # 可选
    spread_f_params = {**cfg.SPREAD_F, 'enable': True},   # 可选
    freq_MHz        = cfg.FREQ_MHZ,
)
Ne_2d, n_2d = iono.build_Ne_field(cfg.BG_X, cfg.BG_Z, t=0.0)
# Ne_2d: (Nx, Nz) [m^-3]   n_2d: (Nx, Nz) 各向同性折射率
```

**叠加顺序**（各层独立开关，顺序固定）：

| 顺序 | 扰动 | 物理模型 | 配置组 |
|------|------|----------|--------|
| 1 | IRI 背景 | iri2016，路径中点单剖面或每 50 km 横向采样 | `IRI_DT/LAT/LON`, `IRI_LATERAL` |
| 2 | 多方向 TID | Hooke (1968)，N 个方向分量叠加 | `TID` |
| 3 | Es 薄层 | Hao (2017) 密度剖面 | `ES` |
| 4 | 等离子体泡（二维） | Gaussian 耗空 (x,z) 平面 | `BUBBLE` |
| 5 | 等离子体泡（三维） | 场向椭球（RefractiveIndex3D 中处理） | `BUBBLE_3D` |
| 6 | Spread-F | Rino (1979) 幂律一维随机场 | `SPREAD_F` |

---

### M2a — 二维 RefractiveIndex / RefractiveIndexAH

**文件**：`legacy/models/ray_tracer.py`

```python
from legacy.models.ray_tracer import RefractiveIndex, RefractiveIndexAH
from legacy.models.ray_tracer import trace_single_ray, shoot_rays_fan

# 各向同性
nm = RefractiveIndex(Ne_2d, BG_X, BG_Z, FREQ_MHZ)

# O/X 磁离子
nm_O = RefractiveIndexAH(Ne_2d, BG_X, BG_Z, FREQ_MHZ,
                          wave_mode='O', geomag=cfg.GEOMAG)
nm_X = RefractiveIndexAH(Ne_2d, BG_X, BG_Z, FREQ_MHZ, wave_mode='X', geomag=cfg.GEOMAG)

# 单条射线
ray = trace_single_ray(TX_POS, beta_deg=25.0, n_model=nm, freq_MHz=FREQ_MHZ)
# ray 字典键: beta_deg, trajectory [(x,z),...], geom_path_km, group_path_km, tau_ms,
#             h_reflect_km, beta_recv_deg, wave_mode, label

# 扇形扫射
rays = shoot_rays_fan(TX_POS, nm, rt_params=cfg.RT)
```

**Haselgrove 二维方程**（等效于 Jones & Stephenson 1975）：

```
dx/ds = px/|p|,   dz/ds = pz/|p|
dpx/ds = (k0^2/2|p|) * dn^2/dx
dpz/ds = (k0^2/2|p|) * dn^2/dz
|p| = n * k0 (on-shell 约束)
```

**路径/时延约定**：

- `geom_path_km = integral(ds)`：射线几何弧长。
- `group_path_km = integral(ds/n)`：冷等离子体近似下的群路径（`n_g ~= 1/n`）。
- `tau_ms = group_path_km / c`，所有功率链中的群路径字段均按此口径使用。

---

### M2b — 二维 P2P 变分求解（Nosikov 2020）

**文件**：`legacy/models/point_to_point.py`

```python
from legacy.models.point_to_point import find_all_rays_p2p

rays = find_all_rays_p2p(
    tx_km      = TX_POS,
    rx_km      = RX_POS,
    n_model    = nm,
    freq_MHz   = FREQ_MHZ,
    p2p_params = cfg.P2P,
    wave_mode  = None,      # None=各向同性 | 'O' | 'X' | 'both'
    geomag     = cfg.GEOMAG,
)
```

**模式标签分类规则**：

| h_reflect | 标签 | 变体（O/X 开启后） |
|-----------|------|------------------|
| < 140 km | `Es` | `Es_O` / `Es_X` |
| 140–200 km | `E` | `E_O` / `E_X` |
| 200–300 km, tau<5 ms | `1F_low` | `1F_low_O` / ... |
| 200–300 km, tau>=5 ms | `1F_high` | `1F_high_O` / ... |
| >= 300 km | `2F` | `2F_O` / `2F_X` |

---

### M2c — 二维 TubeRayTracer（Coleman 1997/1998）

**文件**：`legacy/models/tube_tracer.py`

```python
from legacy.models.tube_tracer import TubeRayTracer
import numpy as np

sigma0 = 10.0 ** (cfg.RADAR['sigma0_ground_dB'] / 10.0)
tracer = TubeRayTracer(n_model=nm, freq_MHz=FREQ_MHZ,
                        tube_params=cfg.TUBE_TRACER, rt_params=cfg.RT)
modes = tracer.compute(TX_POS, x_tgt=1169.0,
                       Pt_W=1000.0, Gt=1.0, Gr=1.0, sigma0=sigma0, newton=True)
# 额外字段: F_focus, A_tube_km2, tau_spread_ms, tau_2way_ms
```

**核心公式（Coleman 1997, Eq. 15-17）**：

```
F_focus   = R_eff * d_beta_rad / d_x_land    # 聚焦因子（1=自由空间）
A_tube    = delta_x * L_cross_km              # 地面投影面积 [km^2]
Pr        = Pt*Gt*Gr*lambda^2*sigma0*A_tube / ((4*pi)^3 * P_one^4)
f_pulse   = T_pulse / tau_spread  if tau_spread > T_pulse else 1.0
```

---

### M2d — 三维 RefractiveIndex3D 与射线追踪（Phase 6/7）

**文件**：`legacy/models/ray_tracer_3d.py`

```python
from legacy.models.ray_tracer_3d import RefractiveIndex3D, trace_single_ray_3d
from legacy.models.ray_tracer_3d import shoot_rays_fan_3d

# 创建三维折射率模型
n3d = RefractiveIndex3D(
    Ne_2d            = Ne,
    x_km             = BG_X,
    z_km             = BG_Z,
    freq_MHz         = FREQ_MHZ,
    tid_params       = {**cfg.TID,       'enable': True},   # 含 ky 分量的三维 TID
    bubble_3d_params = {**cfg.BUBBLE_3D, 'enable': True},   # 场向椭球耗空
    earth_flat       = True,   # Jones 1975 展平
)

# 单条三维射线
ray3d = trace_single_ray_3d(TX_POS, beta_deg=25.0, az_deg=5.0,
                              n3d=n3d, freq_MHz=FREQ_MHZ, rt_params=cfg.RT_3D)
# 额外字段: x_land_km, y_land_km, z_land_km, h_reflect_km,
#           beta_deg_tx, az_deg_tx, beta_deg_rx, az_deg_rx,
#           azimuth_deflect_deg, trajectory_3d [(x,y,z,kx,ky,kz),...]
```

**地球展平变换（Jones 1975）**：

```
z_phys = z_cart - (x^2+y^2)/(2*RE)
n2_eff(x,y,z_cart) = n2_plasma(x, z_phys) * (1 + z_phys/RE)^2
```

**三维 TID 扰动（Phase 5，Hooke 1968 多方向）**：

```
dNe(x,y,z,t) = sum_i A_i * [-dNe_dz*sinI*sin(phi_i) - k_para_i*Ne*cos(phi_i)]
phi_i = kx_i*x + ky_i*y + kz_i*z - omega_i*t
kx_i = k_h*cos(az_i - link_az),  ky_i = k_h*sin(az_i - link_az)
```

**三维场向等离子体泡（Phase 7，Ma et al. 2023）**：

```
r_perp = r - (r . B_hat) * B_hat     # 垂直磁场方向
r_para = r . B_hat                    # 沿磁场方向
frac   = delta_max * exp(-|r_perp|^2/sigma_perp^2 - r_para^2/sigma_para^2)
Ne_tot = Ne_bg * (1 - frac)
B_hat  = (cos(I)*cos(D-phi), cos(I)*sin(D-phi), -sin(I))   在(x,y,z)系
```

---

### M2e — 三维 P2P Newton 双参数 Shooting（Phase 6）

**文件**：`legacy/models/point_to_point_3d.py`

```python
from legacy.models.point_to_point_3d import find_all_rays_3d

modes_3d = find_all_rays_3d(
    tx_pos     = TX_POS,
    rx_pos     = RX_POS,
    n3d        = n3d,
    freq_MHz   = FREQ_MHZ,
    p2p_params = cfg.P2P_3D,
)
# 额外字段（比二维 P2P 新增）:
#   y_land_km, azimuth_deflect_deg, beta_deg_tx, az_deg_tx
```

**Newton 迭代（2×2 Jacobian，可选 forward / central 差分）**：

```
F1(beta, az) = x_land - x_tgt = 0
F2(beta, az) = y_land - y_tgt = 0
J = [[dF1/dbeta, dF1/daz],      # 2x2 Jacobian，步长 d_beta=0.05°, d_az=0.10°
     [dF2/dbeta, dF2/daz]]
[beta, az] -= J^{-1} * F
```

`P2P_3D['jacobian']` 默认 `'forward'`（每轮 3 条射线，速度快），可改为 `'central'`（每轮 5 条射线，精度更高）。

---

### A3b — 三维 TubeRayTracer3D（Phase 7）

**文件**：`legacy/models/tube_tracer_3d.py`

```python
from legacy.models.tube_tracer_3d import TubeRayTracer3D

tt3d = TubeRayTracer3D(n3d=n3d, freq_MHz=FREQ_MHZ,
                        tube_params=cfg.TUBE_3D, rt_params=cfg.RT_3D)
modes3d = tt3d.compute(TX_POS, x_tgt=1169.0,
                        Pt_W=1000.0, Gt=1.0, Gr=1.0, sigma0=sigma0)
# 额外字段: F_focus_el, F_focus_az, F_focus_3d, A_tube_km2
```

**三维聚焦公式（Coleman 1997，扩展到三维）**：

```
F_focus_el = R_eff * d_beta_rad / |d_x_land|          # 仰角平面聚焦
F_focus_az = R_eff * d_az_rad  / |d_y_land(+az)-d_y_land(-az)|  # 方位角平面聚焦
F_focus_3d = sqrt(F_focus_el * F_focus_az)             # 三维几何平均
A_tube_3d  = |d_x_land| * |d_y_land|                  # 椭圆截面面积 [km^2]
```

---

### M3 — Es 层模型（Hao 2017 + Booker-Gordon，Phase 7）

**文件**：`models/es_model.py`

**① Hao (2017) 三段式模型（类 EsLayerModel）**：

```python
from models.es_model import EsLayerModel

es = EsLayerModel(foEs_MHz=5.0, h_Es_km=110.0, delta_h_m=115.0, n_exp=5,
                   L1_m=300.0, L2_m=300.0, L3_m=30.0, delta_N_N=0.3,
                   fr=0.25, fs=0.10)
result = es.compute_power(Pt_W=1e3, Gt=1.0, Gr=1.0, f_MHz=10.0,
                           D_km=1200.0, theta_rad=np.radians(20.0))
# result 键: Pr_W, Pr_reflect_W, Pr_scatter_W, mode, alpha, tau_ms, delta_tau_ms
```

| foEs/f 区间 | 模式 | 反射权重 alpha |
|-------------|------|---------------|
| > fr=0.25 | reflect | 1.0 |
| fs..fr | mixed | 线性插值 |
| < fs=0.10 | scatter | 0.0 |

**② Booker-Gordon 各向异性散射（Phase 7，函数级 API）**：

```python
from models.es_model import (booker_gordon_sigma_v,
                               es_aspect_angle_deg,
                               es_scatter_valid)

# 最优方位角（垂直 B，aspect=0）时的体散射截面
sv = booker_gordon_sigma_v(
    freq_MHz   = 10.0,
    Cs_rel     = 0.10,           # 相对起伏幅度
    Ne_m3      = 2e10,           # 背景电子密度 [m^-3]
    L_perp_m   = cfg.ES_BG['L_perp_m'],   # 外尺度（垂直 B）[m]
    L_para_m   = cfg.ES_BG['L_para_m'],   # 场向展伸尺度 [m]
    p_es       = cfg.ES_BG['p_es'],        # 谱指数
    aspect_deg = 0.0,            # 方位角（0=最优散射）
)

# 根据几何计算有效方位角
asp = es_aspect_angle_deg(theta_rad=np.radians(80.0))   # 近垂直入射

# 检查方位条件是否满足
ok = es_scatter_valid(aspect_deg=asp, L_para_m=1e4, freq_MHz=10.0)
```

**Booker-Gordon 公式**（von Karman 谱 + Gaussian 方位角滤波器）：

```
sigma_v = r_e^2 * (2pi)^3 * C_s_abs * (Dk_perp^2 + kappa_0^2)^(-(p+3)/2)
          * exp(-Dk_para^2 * L_para^2 / 4)

C_s_abs = Cs_rel^2 * Ne^2 * p * (2pi)^2 * kappa_0^p    [Born 惯例]
kappa_0 = 2*pi / L_perp      Dk = 2*k0（反散射 Bragg 波数）
Dk_perp = Dk*cos(asp),  Dk_para = Dk*sin(asp)
```

---

### C0/C1/C2 — 散射选择器 + Born + Rytov（Phase 6）

**文件**：`scatter_selector.py`, `scatter_born.py`, `scatter_rytov.py`

```python
from models.scatter_selector import scatter_phase_variance, select_scatter_method
from models.scatter_born import born_sigma_v, born_scatter
from models.scatter_rytov import rytov_full

# 步骤 1：计算相位方差选择方法
sp = scatter_phase_variance(Ne0_m3=5e10, Cs_rel=0.01,
                             DeltaL_km=100.0, L_outer_km=10.0,
                             freq_MHz=10.0)   # -> sigma_phi^2 [rad^2]
method = select_scatter_method(sp)            # -> 'Born'/'Rytov'/'MPS'

# Born 弱散射（sigma_phi^2 < 0.1）
sv = born_sigma_v(freq_MHz=10.0, Cs_rel=0.01, p_spec=3.0,
                   L_outer_km=10.0, Ne0_m3=5e10)   # sigma_v [m^-1]

# Rytov 中等散射（0.1 <= sigma_phi^2 < 10）
ryt = rytov_full(freq_MHz=10.0, Cs_rel=0.01, p=3.0,
                  L_outer_km=10.0, Ne0=5e10,
                  z_eff_km=300.0, DeltaL_km=100.0)
# ryt 键: S4, sigma_phi_rad, sigma_tau_ms, fresnel_r_km
```

**方法阈值（Rino 1979 / Yeh & Liu 1982）**：

| sigma_phi^2 [rad^2] | 方法 | 适用条件 |
|---------------------|------|---------|
| < 0.1 | Born | 弱单散射 dNe/Ne < 5% |
| 0.1 – 10 | Rytov | 中等散射 S4 < 0.6 |
| >= 10 | MPS | 强散射（等离子体泡） |

---

### C3/C5 — Rino 二维相位屏 + Knepp MPS（Phase 7）

**文件**：`models/scatter_phase_screen.py`

```python
from models.scatter_phase_screen import RinoPhaseScreen2D, MultiPhaseScreen

# ── C3: Rino (1979) 二维幂律相位屏 ──────────────────────────────────────────
screen = RinoPhaseScreen2D(
    freq_MHz   = 10.0,
    Cs_rel     = cfg.SCATTER['Cs_rel'],
    p          = cfg.SCATTER['p'],
    L_outer_km = cfg.SCATTER['L_outer_km'],
    Ne_m3      = 1e11,
    DeltaL_km  = cfg.SCATTER['DeltaL_km'],
    n_pts      = cfg.PHASE_SCREEN['n_pts'],    # 512
    dx_m       = cfg.PHASE_SCREEN['dx_m'],     # 200 m
    seed       = 42,
)
phi_screen = screen.generate()        # (n_pts, n_pts) [rad]
sigma_rms  = screen.sigma_phi_rms()   # 理论 RMS 相位 [rad]

# ── C5: Knepp (1983) 多相屏传播 ──────────────────────────────────────────────
mps = MultiPhaseScreen(
    freq_MHz   = 10.0,
    Cs_rel     = 0.10,
    p          = 3.0,
    L_outer_km = 10.0,
    Ne_m3      = 1e11,
    DeltaL_km  = 100.0,
    N_screen   = cfg.PHASE_SCREEN['N_screen'],  # 10
    n_pts      = 64,       # 快速测试用 64，精确用 512
    dx_m       = 200.0,
    seed       = None,     # None=随机
)
u0  = np.ones((64, 64), dtype=complex)   # 平面波入射
res = mps.propagate(u0)
# res 键: u_out (复场), I_mean, S4, Pr_norm（能量守恒比值）
```

**Rino 二维 PSD**（Rino 1979, Eq. 14）：

```
Phi_phi(kx,ky) = (r_e*lambda)^2 * C_s_abs * DeltaL * F(p)
                 * (kx^2 + ky^2 + kappa_0^2)^(-(p+2)/2)
F(p) = sqrt(pi) * Gamma((p+2)/2) / Gamma((p+3)/2)
sigma_phi^2 = A * kappa_0^(-p) / (2*pi*p)
```

**Knepp MPS 每步（Knepp 1983, Eq. 2-4）**：

```
Step 1: u -> u * exp(i*phi_i(x,y))          相位屏
Step 2: U = FFT2(u)                          角谱
Step 3: U -> U * exp(-i*(kx^2+ky^2)*dz/(2*k0))   自由传播
Step 4: u = IFFT2(U)
```

---

### M4 — PE/SSF 等离子体泡散射（Carrano 2020）

**文件**：`legacy/models/pe_propagator.py`

```python
from legacy.models.pe_propagator import PEPropagator, construct_incident_field

pe = PEPropagator(freq_MHz=FREQ_MHZ, pe_params=cfg.PE)
Ne_pe, x_pe, z_pe = pe.extract_domain(Ne_2d, BG_X, BG_Z,
                                        x_range=[500, 700], z_range=[200, 500])
u_inc = construct_incident_field(nm, ray, FREQ_MHZ, w0_km=20.0, x_pe, z_pe)
out   = pe.propagate(Ne_pe, x_pe, z_pe, u_inc, x_out=700.0, z_range_out=[200,500])
```

**SSF 单步**：

```
折射步（空域）: u_half = u * exp(i*k0*(n-1)*dx)
衍射步（谱域）: FFT -> exp(-i*kx^2*dx/(2k0)) -> IFFT
```

---

### M5-M7 — HybridPropagationModel（顶层 pipeline）

**文件**：`legacy/models/hybrid_model.py`

```python
from legacy.models.hybrid_model import HybridPropagationModel, build_pd_spectrum

model = HybridPropagationModel(
    iono_params  = {
        'iri_params':      {'dt': cfg.IRI_DT, 'lat': cfg.IRI_LAT, 'lon': cfg.IRI_LON},
        'tid_params':      {**cfg.TID,      'enable': True},
        'es_params':       {**cfg.ES,       'enable': True},
        'bubble_params':   {**cfg.BUBBLE,   'enable': True},
        'spread_f_params': {**cfg.SPREAD_F, 'enable': True},
    },
    radar_params = {'freq_MHz': 10.0, 'Pt_W': 1e3,
                    'Gt': 1.0, 'Gr': 1.0,
                    'sigma0_ground_dB': -20.0},  # 流管模式必须
    geomag_params      = {**cfg.GEOMAG, 'enable_OX': True},   # O/X 分裂
    absorption_params  = {**cfg.ABSORPTION, 'enable': True},   # D 层修正
    radar_mode = True,    # 雷达功率公式
    tube_mode  = True,    # Coleman 流管（需 radar_mode=True）
)
modes, tau_ax, pd_W, main = model.compute(cfg.TX_POS, cfg.RX_POS, t=0.0)
summary = model.mode_summary   # 见 §6
```

---

## 5. 参数速查表

所有参数集中于 `config.py`，修改该文件即可全局生效。

### 5.1 测试链路基本参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `TX_LAT/TX_LON` | 30.0 / 120.0 | 发射机纬经度 [°] |
| `RX_RANGE` | 1169.0 | TX-目标水平距离 [km] |
| `FREQ_MHZ` | 10.0 | 工作频率 [MHz] |
| `PT_W` | 1000.0 | 发射功率 [W] |
| `GT`, `GR` | 1.0 | 天线增益（线性，各向同性） |
| `IRI_DT` | 2020-06-01 12:00 | IRI 快照时间 |
| `IRI_LAT/IRI_LON` | 32.5 / 120.0 | IRI 路径中点 [°N / °E] |
| `LINK_BEARING_DEG` | 0.0 | 链路方位角 [° 从正北顺时针] |

### 5.2 背景网格（`BG_X`, `BG_Z`）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `BG_X_MIN/MAX/DX` | -50/1300/5 km | 水平范围和步长 |
| `BG_Z_MIN/MAX/DZ` | 60/600/2 km | 高度范围和步长 |

> 修改链路距离时同步更新 `BG_X_MAX = RX_RANGE + 200`

### 5.3 TID 参数（`config.TID`）

| 键 | 默认值 | 说明 |
|----|--------|------|
| `enable` | False | 总开关 |
| `amplitude` | 0.10 | 单分量峰值 dNe/Ne₀ |
| `lambda_h_km` | 300.0 | 水平波长 [km] |
| `T_s` | 2400.0 | 周期 [s]（40 min MSTID） |
| `I_dip_deg` | 50.0 | 地磁倾角 [°] |
| `H_km` | 60.0 | Chapman 标高 [km] |
| `omega_b_rad_s` | 2π/1200 | Brunt-Vaisala 频率 [rad/s] |
| `n_components` | 1 | 叠加分量数（Phase 5 多方向） |
| `az_deg_list` | [0.0] | 各分量传播方位角列表 [°] |
| `amplitude_list` | [0.10] | 各分量幅度列表 |
| `period_s_list` | [2400.0] | 各分量周期列表 [s] |
| `lambda_h_km_list` | [300.0] | 各分量水平波长列表 [km] |
| `link_bearing_deg` | 0.0 | 链路方位角（TID 投影用） |

### 5.4 Es 层参数（`config.ES`）

| 键 | 默认值 | 说明 |
|----|--------|------|
| `enable` | False | 总开关 |
| `foEs_MHz` | 5.0 | Es 等离子频率 [MHz] |
| `h_Es_km` | 110.0 | Es 中心高度 [km] |
| `delta_h_m` | 115.0 | 半厚度 [m]（Hao 2017 最佳拟合） |
| `n_exp` | 5 | 密度剖面指数 |
| `L1_m, L2_m` | 300.0 | 水平不规则体尺度 [m] |
| `L3_m` | 30.0 | 垂直不规则体尺度 [m] |
| `delta_N_N` | 0.3 | 相对密度起伏 ΔN/N |
| `fr` | 0.25 | 反射阈值 foEs/f |
| `fs` | 0.10 | 散射阈值 foEs/f |

### 5.5 Booker-Gordon Es 参数（`config.ES_BG`，Phase 7）

| 键 | 默认值 | 说明 |
|----|--------|------|
| `L_perp_m` | 300.0 | 垂直 B 方向外尺度 [m]（von Karman 截断） |
| `L_para_m` | 10000.0 | 沿 B 方向尺度 [m]（方位角滤波器半宽） |
| `p_es` | 1.5 | Es 谱指数（浅于 F 层 p~3） |

> 方位角允许窗口：asp < arcsin(1/(Dk*L_para)) ≈ 0.014° @10MHz

### 5.6 等离子体泡参数

**二维 Gaussian（`config.BUBBLE`）**：

| 键 | 默认值 | 说明 |
|----|--------|------|
| `enable` | False | 开关 |
| `delta_max` | 0.6 | 最大耗散比（0–1） |
| `x0_km, z0_km` | 600.0 / 350.0 | 泡中心 [km] |
| `Lx_km, Lz_km` | 100.0 / 150.0 | 水平/垂直半宽 [km] |

**三维场向椭球（`config.BUBBLE_3D`，Phase 7）**：

| 键 | 默认值 | 说明 |
|----|--------|------|
| `enable` | False | 开关（在 RefractiveIndex3D 中作用） |
| `delta_max` | 0.6 | 最大耗散比 |
| `x0_km, y0_km, z0_km` | 600 / 0 / 350 | 泡中心 [km] |
| `sigma_perp_km` | 50.0 | 垂直 B 半宽 [km]（典型 30–100 km） |
| `sigma_para_km` | 550.0 | 沿 B 半长 [km]（典型 500–1000 km） |

### 5.7 OTH 雷达参数（`config.RADAR`）

| 键 | 默认值 | 说明 |
|----|--------|------|
| `mode` | `'monostatic'` | 工作模式 |
| `target_range_km` | 1169.0 | TX → 目标单程距离 [km] |
| `sigma_rcs_m2` | 5.0 | 目标 RCS [m²]（10 MHz 飞机谐振区） |
| `two_way` | True | 输出双程时延 |
| `sigma0_ground_dB` | -20.0 | 地面归一化 RCS [dBsm]（海：-20，陆：-25） |

### 5.8 射线追踪参数（`config.RT` / `config.RT_3D`）

| 键 | RT 默认值 | RT_3D 默认值 | 说明 |
|----|-----------|--------------|------|
| `ds_km` | 0.5 | 0.5 | RK4 标称步长 [km] |
| `ds_min_km` | 0.1 | 0.1 | 自适应步长最小值 [km] |
| `ds_max_km` | 2.0 | 2.0 | 自适应步长最大值 [km] |
| `beta_min/max` | 5 / 85 | 5 / 85 | 扇形扫射仰角范围 [°] |
| `n_fan` | 33 | 33 | 扇形扫射射线数 |
| `z_stop_km` | 550.0 | 550.0 | 射线上升截断高度 [km] |
| `max_steps` | 4000 | 4000 | 每条射线最大 RK4 步数 |
| `earth_flat` | — | True | Jones 1975 展平（仅 RT_3D） |

### 5.9 P2P 变分参数（`config.P2P` / `config.P2P_3D`）

| 键 | P2P 默认值 | P2P_3D 默认值 | 说明 |
|----|------------|---------------|------|
| `n_init` | 18 | **6** | 初始仰角数（P2P_3D 用 fan 热启动，取最近 RX 的前 6 条） |
| `n_ctrl` | 30 | — | 控制点数（P2P 仅） |
| `alpha_km` | 0.5 | — | 梯度下降步长 [km]（P2P 仅） |
| `k_spring` | 0.1 | — | 平滑弹簧系数（P2P 仅） |
| `max_iter` | 500 | **12** | 最大迭代次数（P2P_3D 发散时提前退出） |
| `tol_km` | 0.05 | 5.0 | 收敛准则 [km] |
| `d_beta` | — | 0.05 | Jacobian 仰角步 [°]（P2P_3D 仅） |
| `d_az` | — | 0.10 | Jacobian 方位步 [°]（P2P_3D 仅） |
| `jacobian` | — | `forward` | 三维 P2P Jacobian 差分方式：`forward` 或 `central` |
| `clust_h_km` | 10.0 | 10.0 | 去重高度容差 [km] |
| `clust_tau_ms` | 0.05 | 0.05 | 去重时延容差 [ms] |
| `n_workers` | 1 | — | 并行进程（0=自动；脚本需 `__main__`） |

### 5.10 流管参数（`config.TUBE_TRACER` / `config.TUBE_3D`）

| 键 | TUBE_TRACER | TUBE_3D | 说明 |
|----|-------------|---------|------|
| `delta_beta_deg` | 0.5 | 0.5 | 仰角步长 [°] |
| `delta_az_deg` | — | 0.5 | 方位扰动步长 [°]（三维流管） |
| `n_tube_rays` | 80 | 80 | 最大射线数 |
| `x_tgt_tol_km` | 80.0 | 80.0 | 目标落点搜索窗口 [km] |
| `T_pulse_ms` | 0.5 | 0.5 | 雷达脉冲宽度 [ms] |
| `L_cross_km` | 100.0 | 100.0 | 方位向波束足迹 [km] |
| `newton_tol_km` | 1.0 | — | Newton 精化收敛 [km] |
| `newton_max_iter` | 5 | — | Newton 最大迭代次数 |

### 5.11 散射参数（`config.SCATTER`，Phase 6）

| 键 | 默认值 | 说明 |
|----|--------|------|
| `Cs_rel` | 0.01 | 相对 RMS 起伏幅度 dNe/Ne（无量纲） |
| `p` | 3.0 | 三维 von Karman 谱指数（F 层典型 2.5–4.0） |
| `L_outer_km` | 10.0 | 外尺度（相关长度）[km] |
| `L_inner_m` | 0.1 | 内尺度截断 [m] |
| `DeltaL_km` | 100.0 | 散射层路径厚度 [km] |
| `z_eff_km` | 300.0 | Rytov Fresnel 滤波器有效观测距离 [km] |

### 5.12 相位屏参数（`config.PHASE_SCREEN`，Phase 7）

| 键 | 默认值 | 说明 |
|----|--------|------|
| `N_screen` | 10 | MPS 相位屏数量 |
| `n_pts` | 512 | 横向网格点数（n_pts × n_pts） |
| `dx_m` | 200.0 | 横向网格间距 [m] |
| `seed` | None | 随机种子（None=随机；设整数以复现） |

### 5.13 地磁参数（`config.GEOMAG`）

| 键 | 默认值 | 说明 |
|----|--------|------|
| `fH_MHz` | 1.197 | 回旋频率 [MHz]（IGRF-14，32.5N 120E 300km） |
| `dip_deg` | 48.7 | 地磁倾角 [°]（正下倾） |
| `decl_deg` | -5.5 | 地磁偏角 [°]（负=偏西） |
| `enable_OX` | False | O/X 磁离子分裂总开关 |

> 更新地磁参数：`GEOMAG.update(get_geomag(IRI_LAT, IRI_LON, alt_km=300, dt=IRI_DT))`

### 5.14 其他参数

**D 层吸收（`config.ABSORPTION`）**：

| 键 | 默认值 | 说明 |
|----|--------|------|
| `enable` | False | 开关 |
| `A0` | 500.0 | 吸收系数 [dB·MHz²]（Pederick & Cervera 2014） |
| `chi_deg` | 60.0 | 太阳天顶角 [°]（60=白天，90=夜间=0 dB） |

**Spread-F（`config.SPREAD_F`）**：

| 键 | 默认值 | 说明 |
|----|--------|------|
| `enable` | False | 开关 |
| `Cs` | 1e-3 | 谱强度 |
| `p` | 3.0 | 幂律谱指数 |
| `h_screen_km` | 300.0 | 相位屏中心高度 [km] |
| `L0_km` | 50.0 | 外尺度 [km] |

**PE/SSF（`config.PE`）**：

| 键 | 默认值 | 说明 |
|----|--------|------|
| `dx_km` | 0.5 | 传播步长 [km] |
| `dz_m` | λ/4 = 7.5 m | 垂直采样（@10 MHz） |
| `n_pml` | 60 | PML 吸收层厚度 [格点] |
| `sigma_pml` | 0.4 | PML 最大衰减系数 |
| `w0_km` | 20.0 | Gaussian 波束腰 [km] |
| `z_pe_min/max_km` | 200 / 500 | PE 域高度范围 [km] |
| `store_history` | False | 存储所有 x 截面（调试，~GB） |
| `earth_flat` | True | n_eff = n*(1+z/R_E) 修正 |

---

## 6. 输出格式

### 6.1 mode_results 字典键

| 键 | 单位 | 说明 | 可用路径 |
|----|------|------|---------|
| `label` | — | 模式标签（`1F_low`, `2F_O`, `Es`, …） | 全部 |
| `tau_ms` | ms | 单程群时延 | 全部 |
| `tau_2way_ms` | ms | 双程时延（雷达/流管） | 雷达/流管 |
| `delta_tau_ms` | ms | Es 或 PE 引入的时延扩展 | P2P |
| `tau_spread_ms` | ms | 管内时延扩展（相邻射线时延差） | 流管 |
| `Pr_W` | W | 接收功率（线性） | 全部 |
| `Pr_dBW` | dBW | 接收功率（对数） | 全部 |
| `h_reflect_km` | km | 反射点高度 | 全部 |
| `group_path_km` | km | 单程群路径 | 全部 |
| `geom_path_km` | km | 几何射线路径（区别于群路径） | 射线追踪 |
| `beta_deg` | ° | 出发仰角 | 全部 |
| `phi_deg` | ° | 链路方位角 | 全部 |
| `wave_mode` | — | `'O'`/`'X'`/`'iso'` | 全部 |
| `F_focus` | — | 聚焦因子 | 流管 |
| `F_focus_el` | — | 仰角平面聚焦因子 | 三维流管 |
| `F_focus_az` | — | 方位平面聚焦因子 | 三维流管 |
| `F_focus_3d` | — | 三维几何平均聚焦因子 | 三维流管 |
| `A_tube_km2` | km² | 流管地面投影面积 | 流管 |
| `abs_dB` | dB | D 层单程吸收诊断 | 吸收开启时/3D 功率链 |
| `abs_total_dB` | dB | D 层总吸收（通信 1x，雷达 2x） | 吸收开启时/3D 功率链 |
| `y_land_km` | km | 落地横向偏移 | 三维 |
| `azimuth_deflect_deg` | ° | 方位偏转角 arctan(y/x) | 三维 |
| `points` | km | 控制点数组 (n_ctrl+2,2) | P2P |

### 6.2 mode_summary 字典（`model.mode_summary`）

| 键 | 类型 | 说明 |
|----|------|------|
| `n_modes` | int | 传播模式总数 |
| `main_label` | str | 主模式标签（P-D 谱峰功率对应） |
| `main_tau_ms` | float | 主模式单程时延 [ms] |
| `main_Pr_dBW` | float | 主模式功率 [dBW] |
| `main_F_focus` | float | 主模式聚焦因子（P2P 路径时为 1.0） |
| `tau_spread_main` | float | 主模式时延扩展 [ms] |
| `mode_pairs` | list | O/X 配对列表 |

### 6.3 三维模式额外输出字段

三维 P2P 和三维流管返回的 ray dict 中额外包含：

```python
{
    'x_land_km'          : float,    # 落地 x [km]
    'y_land_km'          : float,    # 落地横向偏移 [km]（沿链路=x，横向=y）
    'azimuth_deflect_deg': float,    # arctan(y_land / x_land) [°]
    'beta_deg_tx'        : float,    # 发射仰角 [°]
    'az_deg_tx'          : float,    # 发射方位偏转 [°]（0=沿链路）
    'beta_deg_rx'        : float,    # 到达仰角 [°]
    'az_deg_rx'          : float,    # 到达方位偏转 [°]
    'h_reflect_km'       : float,    # 反射点物理高度（含展平修正）[km]
    'geom_path_km'        : float,    # 几何路径 integral(ds) [km]
    'group_path_km'       : float,    # 群路径 integral(ds/n) [km]
    'trajectory_3d'      : list,     # [(x,y,z,kx,ky,kz), ...] 全轨迹
}
```

### 6.4 Born/Rytov 额外输出（Phase 6）

三维主流程通过 `models/scatter_coupler.py` 将散射 regime 诊断挂到 mode dict 上，默认不直接改写 `Pr_W`：

```python
{
    'scatter_method'    : str,    # 'Born' / 'Rytov' / 'MPS_required'
    'sigma_phi_sq'      : float,  # 相位方差 [rad^2]
    'sigma_phi_rad'     : float,  # RMS 相位 [rad]
    'scatter_Ne0_m3'    : float,  # 沿三维轨迹估计的代表背景 Ne
    'scatter_Cs_rel'    : float,
    'scatter_L_outer_km': float,
    'scatter_DeltaL_km' : float,
    'mps_required'      : bool,
}
```

```python
# scatter_rytov.rytov_full() 返回
{
    'S4'            : float,   # 闪烁指数（0–1 弱散射，>0.6 强散射）
    'sigma_phi_rad' : float,   # RMS 相位抖动 [rad]
    'sigma_tau_ms'  : float,   # RMS 时延抖动 [ms]
    'fresnel_r_km'  : float,   # Fresnel 尺度 [km]
}

# scatter_born.born_sigma_v() 返回
sigma_v  # float, 体散射截面 [m^-1]
```

---

## 7. 场景运行示例

### 7.1 main.py 中的 9 个场景

| 函数 | 电离层 | 特殊功能 | 输出文件前缀 |
|------|--------|----------|-------------|
| `run_baseline()` | IRI 背景 | — | `ray_fan_baseline`, `pd_baseline` |
| `run_with_tid()` | IRI + TID | 多方向叠加 | `ray_fan_tid`, `pd_tid` |
| `run_with_es()` | IRI + Es | Hao 三段式 | `ray_fan_es`, `pd_es` |
| `run_with_bubble()` | IRI + 3-D 场向泡 | Gaussian 磁场对齐耗空 | `ray_fan_bubble`, `pd_bubble` |
| `run_full()` | IRI + TID + Es + 泡 | 全特效 | `ray_fan_full`, `pd_full` |
| `run_with_OX()` | IRI + TID | O/X 磁离子分裂 | `ray_fan_OX`, `pd_OX` |
| `run_radar_baseline()` | IRI | 雷达方程 | `ray_fan_radar`, `pd_radar` |
| `run_with_spreadf()` | IRI + TID + Spread-F | 幂律相位屏 | `ray_fan_spreadf`, `pd_spreadf` |
| `run_tube_radar()` | IRI | Coleman 流管 | `pd_tube_radar` |

### 7.2 代码示例

```python
import config as cfg
from legacy.models.hybrid_model import HybridPropagationModel

# ── 最简（IRI 背景，通信模式）────────────────────────────────────────────────
model = HybridPropagationModel(
    iono_params  = {'iri_params': {'dt': cfg.IRI_DT,
                                    'lat': cfg.IRI_LAT,
                                    'lon': cfg.IRI_LON}},
    radar_params = {'freq_MHz': cfg.FREQ_MHZ, 'Pt_W': cfg.PT_W,
                    'Gt': cfg.GT, 'Gr': cfg.GR},
)
modes, tau_ax, pd_W, main = model.compute(cfg.TX_POS, cfg.RX_POS)

# ── 三维 P2P 直接调用 ─────────────────────────────────────────────────────────
from models.ionosphere_model import IonosphereModel
from legacy.models.ray_tracer_3d import RefractiveIndex3D
from legacy.models.point_to_point_3d import find_all_rays_3d

iono = IonosphereModel(tid_params={**cfg.TID, 'enable': True})
Ne, _ = iono.build_Ne_field(cfg.BG_X, cfg.BG_Z)
n3d   = RefractiveIndex3D(Ne, cfg.BG_X, cfg.BG_Z, cfg.FREQ_MHZ,
                           tid_params={**cfg.TID, 'enable': True},
                           earth_flat=True)
modes3d = find_all_rays_3d(cfg.TX_POS, cfg.RX_POS, n3d, cfg.FREQ_MHZ,
                            p2p_params=cfg.P2P_3D)
for r in modes3d:
    print("{} tau={:.3f}ms h={:.0f}km az_defl={:.2f}deg".format(
        r['label'], r['tau_ms'], r['h_reflect_km'], r['azimuth_deflect_deg']))

# ── 三维场向泡：n2 对比 ───────────────────────────────────────────────────────
bub_on  = {**cfg.BUBBLE_3D, 'enable': True}
n3d_bub = RefractiveIndex3D(Ne, cfg.BG_X, cfg.BG_Z, cfg.FREQ_MHZ,
                              bubble_3d_params=bub_on, earth_flat=True)
x_c, z_phys = cfg.BUBBLE_3D['x0_km'], cfg.BUBBLE_3D['z0_km']
z_cart = z_phys + x_c**2 / (2 * cfg.RE_KM)
print("n2 off={:.4f} on={:.4f} delta={:.5f}".format(
    n3d.n2(x_c, 0, z_cart),
    n3d_bub.n2(x_c, 0, z_cart),
    n3d_bub.n2(x_c, 0, z_cart) - n3d.n2(x_c, 0, z_cart)))

# ── Born/Rytov 散射快速评估 ───────────────────────────────────────────────────
from models.scatter_selector import scatter_phase_variance, select_scatter_method
from models.scatter_born import born_sigma_v
from models.scatter_rytov import rytov_full

Ne0 = 5e10   # F 层电子密度 [m^-3]
sp  = scatter_phase_variance(Ne0, cfg.SCATTER['Cs_rel'],
                              cfg.SCATTER['DeltaL_km'],
                              cfg.SCATTER['L_outer_km'], cfg.FREQ_MHZ)
print("sigma_phi^2={:.3f}  method={}".format(sp, select_scatter_method(sp)))

ryt = rytov_full(cfg.FREQ_MHZ, cfg.SCATTER['Cs_rel'], cfg.SCATTER['p'],
                  cfg.SCATTER['L_outer_km'], Ne0,
                  cfg.SCATTER['z_eff_km'], cfg.SCATTER['DeltaL_km'])
print("S4={:.4f}  sigma_phi={:.3f}rad  sigma_tau={:.2e}ms".format(
    ryt['S4'], ryt['sigma_phi_rad'], ryt['sigma_tau_ms']))

# ── MPS 强散射（等离子体泡） ──────────────────────────────────────────────────
from models.scatter_phase_screen import MultiPhaseScreen
mps = MultiPhaseScreen(freq_MHz=cfg.FREQ_MHZ, Cs_rel=0.30,
                        p=cfg.SCATTER['p'], L_outer_km=cfg.SCATTER['L_outer_km'],
                        Ne_m3=Ne0, DeltaL_km=cfg.SCATTER['DeltaL_km'],
                        N_screen=cfg.PHASE_SCREEN['N_screen'],
                        n_pts=128, dx_m=200.0, seed=0)
res = mps.propagate()
print("MPS S4={:.4f}  Pr_norm={:.3f}".format(res['S4'], res['Pr_norm']))
```

---

## 8. 验证脚本汇总

全部应输出 `0 fail(s)`。快速验证顺序：

```bash
# 基础（Phase 1-4，按顺序）
conda run -n pytorch_cpu python tests/_verify_part0.py
conda run -n pytorch_cpu python tests/_verify_part1.py
conda run -n pytorch_cpu python tests/_verify_part3.py
conda run -n pytorch_cpu python tests/_verify_part6.py
conda run -n pytorch_cpu python tests/_verify_radar.py
conda run -n pytorch_cpu python tests/_verify_OX.py
conda run -n pytorch_cpu python tests/_verify_absorption.py
conda run -n pytorch_cpu python tests/_verify_absorption_3d.py
conda run -n pytorch_cpu python tests/_verify_group_path.py
conda run -n pytorch_cpu python tests/_verify_p2p_jacobian.py
conda run -n pytorch_cpu python tests/_verify_scatter_coupling.py
conda run -n pytorch_cpu python tests/_verify_spreadf.py
conda run -n pytorch_cpu python tests/_verify_tube.py

# 高级（Phase 5-7）
conda run -n pytorch_cpu python tests/_verify_phase5.py
conda run -n pytorch_cpu python tests/_verify_phase6.py
conda run -n pytorch_cpu python tests/_verify_phase7.py
```

**关键验证数值汇总**：

| 脚本 | 关键指标 | 期望值 |
|------|---------|--------|
| `_verify_part1.py` | IRI Ne 峰值，TID 振幅，泡耗散 | 定量断言通过 |
| `_verify_group_path.py` | `group_path=integral(ds/n)`，`tau=group_path/c` | 0 fail(s) |
| `_verify_absorption_3d.py` | 三维通信 1x / 雷达 2x D 层吸收 | 0 fail(s) |
| `_verify_scatter_coupling.py` | Born/Rytov/MPS regime 选择与字段输出 | 0 fail(s) |
| `_verify_p2p_jacobian.py` | forward vs central Jacobian 主模式一致性 | dtau < 0.2 ms |
| `_verify_tube.py` | 流管 tau vs P2P tau 差值 | < 0.05 ms |
| `_verify_tube.py` | F_focus 范围 | (0.1, 10.0) |
| `_verify_phase5.py` | 三维 TID az=30° 横向偏移 | > 0.05 km |
| `_verify_phase6.py` | Check 1: 三维射线 tau vs 二维差 | < 0.1 ms |
| `_verify_phase6.py` | Check 3: Born sigma_v 范围 | [1e-20, 1e-5] m^-1 |
| `_verify_phase6.py` | Check 5: Rytov S4 | [0, 0.6] |
| `_verify_phase7.py` | Check 1: 泡中心 delta_n2 | > 0.001 |
| `_verify_phase7.py` | Check 2: 三维流管模式数 | >= 1 |
| `_verify_phase7.py` | Check 3: BG sigma_v(asp=0) | [1e-30, 1.0] m^-1 |
| `_verify_phase7.py` | Check 4: Rino 屏 ratio | [0.1, 10.0] |
| `_verify_phase7.py` | Check 5: MPS S4 单调性 | S4(Cs=0.10) > S4(Cs=0.005) |

---

## 9. 常见修改方法

### 9.1 更换链路（TX/RX 位置和距离）

```python
# config.py 中修改
TX_LAT, TX_LON = 25.0, 105.0      # 新发射机位置
RX_RANGE = 800.0                   # 新目标距离
RX_POS   = (800.0, 0.0)
RADAR['target_range_km'] = 800.0
IRI_LAT  = 27.0                    # 新路径中点纬度
BG_X_MAX = 1000.0                  # 须大于 RX_RANGE + ~200
BG_X = np.arange(BG_X_MIN, BG_X_MAX + BG_DX, BG_DX)
# 更新 GEOMAG:
# from utils import get_geomag
# GEOMAG.update(get_geomag(IRI_LAT, IRI_LON, alt_km=300, dt=IRI_DT))
```

### 9.2 更换频率

```python
# config.py
FREQ_MHZ = 15.0
# PE['dz_m'] 随 _LAM_M/4 自动更新
# 若使用 O/X，更新 GEOMAG['fH_MHz']（参见 get_geomag）
```

### 9.3 TID 多方向叠加（Phase 5）

```python
# config.py 中设置两个方向的 MSTID：
TID = {
    **TID,
    'enable':           True,
    'n_components':     2,
    'az_deg_list':      [0.0, 45.0],       # 两个分量方向（deg 从正北）
    'amplitude_list':   [0.10, 0.05],
    'period_s_list':    [2400.0, 1800.0],
    'lambda_h_km_list': [300.0, 200.0],
}
```

### 9.4 开启三维场向等离子体泡

```python
# config.py
BUBBLE_3D = {**BUBBLE_3D, 'enable': True, 'delta_max': 0.8,
             'sigma_perp_km': 40.0, 'sigma_para_km': 600.0}

# 在 RefractiveIndex3D 中启用
n3d = RefractiveIndex3D(Ne, BG_X, BG_Z, FREQ_MHZ,
                         bubble_3d_params=BUBBLE_3D, earth_flat=True)
```

### 9.5 调整散射强度并分析方法选择

```python
from models.scatter_selector import scatter_phase_variance, select_scatter_method

for Cs in [0.001, 0.01, 0.05, 0.10, 0.30]:
    sp = scatter_phase_variance(5e10, Cs, 100.0, 10.0, 10.0)
    print("Cs={:.3f}: sigma_phi^2={:.2e}  -> {}".format(
        Cs, sp, select_scatter_method(sp)))
```

### 9.6 Booker-Gordon Es 方位角灵敏度分析

```python
from models.es_model import booker_gordon_sigma_v, es_scatter_valid
import numpy as np

L_para = 10000.0  # 10 km 场向尺度
for asp in [0.0, 0.01, 0.05, 0.1, 1.0, 5.0, 90.0]:
    sv = booker_gordon_sigma_v(10.0, 0.1, 2e10, 300.0, L_para, 1.5, asp)
    ok = es_scatter_valid(asp, L_para, 10.0)
    print("aspect={:6.2f}deg  sigma_v={:.2e}  valid={}".format(asp, sv, ok))
```

### 9.7 MPS 参数扫描（强散射分析）

```python
from models.scatter_phase_screen import MultiPhaseScreen

for Cs in [0.01, 0.05, 0.10, 0.20, 0.30]:
    mps = MultiPhaseScreen(freq_MHz=10.0, Cs_rel=Cs, p=3.0,
                            L_outer_km=10.0, Ne_m3=5e10,
                            DeltaL_km=100.0, N_screen=10,
                            n_pts=128, dx_m=200.0, seed=42)
    res = mps.propagate()
    print("Cs={:.2f}  S4={:.4f}  Pr_norm={:.3f}".format(
        Cs, res['S4'], res['Pr_norm']))
```

### 9.8 加速技巧

```python
# P2P 快速模式（减少初始路径数和迭代次数）
p2p_fast = {**cfg.P2P, 'n_init': 6, 'max_iter': 100}
modes, *_ = model.compute(p2p_params=p2p_fast)

# P2P 并行加速（Windows 必须有 __main__ 保护）
if __name__ == '__main__':
    modes, *_ = model.compute(p2p_params={**cfg.P2P, 'n_workers': 0})

# 减小 MPS 网格（测试用）
mps_fast = MultiPhaseScreen(..., n_pts=64, N_screen=5)

# 减少三维流管射线数
tube3d_fast = {**cfg.TUBE_3D, 'n_tube_rays': 40, 'delta_beta_deg': 1.0}
```

### 9.9 地磁参数更新

```python
# 针对新链路重算 IGRF-14 地磁参数（需 ppigrf 已安装）
from utils import get_geomag
import config as cfg

new_geomag = get_geomag(lat=cfg.IRI_LAT, lon=cfg.IRI_LON,
                         alt_km=300, dt=cfg.IRI_DT)
cfg.GEOMAG.update(new_geomag)
print(cfg.GEOMAG)
# {'fH_MHz': ..., 'dip_deg': ..., 'decl_deg': ..., 'enable_OX': False}
```

---

## 10. 性能参考

测试环境：Windows 11，单线程，pytorch_cpu conda 环境（_bench.py 实测）

### 10.1 实测基准（_bench.py）

```
射线扇面（33 条，max_steps=4000）    :  ~4.5 s
3-D P2P（n_init=6，fan 热启动）      :  ~9.4 s
场景 0 合计（扇面 + P2P）            : ~14.0 s
全部 9 个场景                        :  ~3–5 min
```

### 10.2 各操作耗时

| 操作 | 典型耗时 | 快速替代 |
|------|---------|---------|
| M1: IRI 背景 | ~1 s | — |
| M1: IRI + 烘焙 TID | ~1.5 s | — |
| M2b: 2-D P2P（n_init=18，iter=500） | 30–60 s | n_init=6, iter=100: ~5 s |
| M2d: **3-D P2P（n_init=6，fan 热启动）** | **~9 s** | — |
| M2d: 3-D P2P（n_init=18，无热启动，旧版） | 3–10 min | 勿用 |
| M2c: 2-D 流管（80 射线，Newton=True） | 10–30 s | n_tube_rays=40: ~5 s |
| A3b: 3-D 流管（80 射线 + az 扰动） | 20–60 s | n_tube_rays=40 |
| C1/C2: Born/Rytov（单点） | < 0.1 s | — |
| C5: MPS（n_pts=512，N_screen=10） | 5–20 s | n_pts=64, N_screen=5: ~0.5 s |
| M4: PE/SSF（100 km 域，dz=7.5 m） | 10–100 s | — |
| 完整 run_tube_radar() | ~30 s | — |
| 完整 run_full()（TID + Es + 泡） | ~25 s | — |

### 10.3 关键性能优化（已实现）

| 优化 | 加速比 | 说明 |
|------|--------|------|
| `_bilin2` 快速双线性插值 | ~15x | 取代 scipy RGI，O(1) 直接数组索引，避免 scipy 开销 |
| 预计算 Cartesian n² 梯度 | ~7x | `__init__` 时计算 `_dn2_dx_arr/_dn2_dz_arr`，`grad_n2()` 直接查表 |
| 烘焙 TID（baked TID） | ~5x | TID 预合并入 Ne_2d，`RefractiveIndex3D` 不传 `tid_params`，避免每步 4 次 RGI |
| 单侧 Jacobian | ~1.4x | 3 条射线/迭代（vs 中心差分 5 条）：P2P_3D 节省 40% 射线追踪 |
| 早退出 | ~2x | 第 3 次迭代后误差不减则放弃该种子 |
| Fan 热启动 | 总计 **~23x** | P2P 从 221 s 降至 9.4 s；fan 按 `|x_land - x_rx|` 排序取最近 n_init 条为种子 |

> **烘焙 TID 用法**（main.py 中 TID 场景的标准做法）：
> ```python
> # 正确：TID 预合并进 Ne_2d，3-D RT 不感知 TID，走快速路径
> iono  = IonosphereModel(tid_params={**cfg.TID_3D, 'enable': True})
> Ne_2d, _ = iono.build_Ne_field(cfg.BG_X, cfg.BG_Z)
> n3d   = RefractiveIndex3D(Ne_2d, ...)          # 不传 tid_params
>
> # 错误（卡顿）：每步 n2() 调用都做 4 次 RGI，33 条射线 × 4000 步 = 5.3 万次 RGI
> n3d   = RefractiveIndex3D(Ne_2d, ..., tid_params={**cfg.TID_3D, 'enable': True})
> ```

---

## 11. 参考文献

| # | 文献 | 对应模块 |
|---|------|---------|
| [1] | Hao, Y. et al. (2017). Sporadic-E layer scintillation. *Radio Science* | M3 Es 三段式 |
| [2] | Hooke, W.H. (1968). Ionospheric irregularities produced by internal atmospheric gravity waves. *J. Atm. Terr. Phys.*, 30, 795–823 | M1 TID |
| [3] | Carrano, C. et al. (2020). Wide-angle PE propagation. *Radio Science* | M4 PE/SSF |
| [4] | Nosikov, I.A. et al. (2020). Variational P2P solver. *Radio Science*, 55 | M2b P2P |
| [5] | Budden, K.G. (1961). *Radio Waves in the Ionosphere*. Cambridge | M2a Appleton-Hartree |
| [6] | Pederick, L.H. & Cervera, M.A. (2014). HF absorption. *Radio Science*, 49, 81–93 | D 层吸收 |
| [7] | Rino, C.L. (1979). Power law phase screen. *Radio Science*, 14(6), 1135–1145 (Parts 1 & 2) | C3 Rino 屏 |
| [8] | Jones, R.M. & Stephenson, J.J. (1975). A versatile 3-D ray tracing program. OT Report 75-76 | M2d 地球展平 |
| [9] | Cervera, M.A. & Harris, T.J. (2014). Modeling ionospheric disturbance features. *JGR*, 119, 431–440 | M2d Haselgrove-3D |
| [10] | Coleman, C.J. (1997). A ray tracing formulation for OTH radar. *Radio Science*, 32(1) | A3 流管 |
| [11] | Coleman, C.J. (1998). A model of HF sky wave radar clutter. *Radio Science*, 33(4) | A3 流管功率 |
| [12] | Galushko, V.G. et al. (2013). Born approximation in HF scattering. *Radio Science*, 48, 577–586 | C1 Born |
| [13] | Yeh, K.C. & Liu, C.H. (1982). Radio wave scintillations in the ionosphere. *Proc. IEEE*, 70(4) | C2 Rytov |
| [14] | Knepp, D.L. (1983). Multiple phase-screen calculation. *Proc. IEEE*, 71(6), 722–737 | C5 MPS |
| [15] | Booker, H.G. (1956). Theory of scattering by nonisotropic irregularities (aurora). *J. Atm. Terr. Phys.*, 8, 204–221 | C4 Booker-Gordon |
| [16] | Booker, H.G. & Gordon, W.E. (1950). Theory of radio scattering in troposphere. *Proc. IRE*, 38 | C4 BG 源头 |
| [17] | Ma, G. et al. (2023). Three-dimensional ray tracing through equatorial plasma bubbles. *GPS Solutions*, 27, 45 | B4 场向泡 |
| [18] | Martinis, C. (2023). Equatorial plasma bubbles: 3-D modeling. *JGR*, 128, e2023JA031820 | B4 场向泡 |
| [19] | Tatarski, V.I. (1961). *Wave Propagation in a Turbulent Medium*. McGraw-Hill | C1/C2 湍流理论 |
| [20] | Jiang, C. et al. (2020). Plasma bubble modeling. | M1 等离子体泡 |
