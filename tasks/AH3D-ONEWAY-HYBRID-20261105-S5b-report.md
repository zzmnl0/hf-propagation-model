# AH3D 单程混合传播 S5b 实施报告

任务 `AH3D-ONEWAY-HYBRID-20261105`；S5b 细案 v1.0；执行授权为用户要求继续完善单程、单程完成后再转双程。工作分支为 `codex/ah-oneway-reflection-scattering`，实施起点与当前 HEAD 为 `97d2708`；本轮未提交或推送。工作区原有修改与成果均保留。本阶段为单程 O 模新增一个参数化 bubble 背景的实施与自检，是否通过阶段独立审查由 Reviewer 判定，不能据此宣布单程全部完成。

## 实施内容

- 基于已有 `GeocentricParameterizedIonosphere3DProvider` 和 `Bubble3DComponent` 构建静态耗减场，复用已接受 smooth 射线顶点确定中心。`delta_max=0.05`，横向／平行高斯标准差分别为 50／150 km，底侧门高度／过渡尺度为 200／20 km；中心实际密度比 smooth 为 0.9500481524。中心经 ECEF→链路坐标雅可比映射的磁轴为 `[0.70422403, 0.0000000688, -0.70997783]`，沿既有组件定义固定在链路坐标中。它是**中心局域磁场对齐的参数化结构**，并非全域真实磁力线跟随的动力学 bubble。局域散射增量保持原先以相同位置 smooth 密度归一的高斯结构，区别于此大尺度耗减背景。
- 以相同地面物理源及固定 RX 面，新算 9 条从地面源至 RX 面的完整 O 模介质射线、有限束、`101×101`／480 层局域磁化 Maxwell 窗及固定端口相干积分；9 条均实际进入耗减场。未使用低层直线接续。bubble 中心射线几何路长为 588.482840 km，顶高 271.202070 km，群时延 2.156211 ms；相应 smooth 为 583.428124 km、269.444439 km、2.127199 ms。
- 在原完整路径入口中增加显式数据目录和模型工厂参数，不修改原三背景集合或原 AH 默认入口；`_batch_ne` 增加与现有 bubble 组件同公式、同坐标和时间的向量实现。正式主窗已由 `python -m ray_wave_oneway --case fullpath-bubble --window` 实际运行，输出隔离于 `output2/ray_wave_oneway/s5/s5b_backgrounds/`。
- 使用独立新生成的 bubble Ne 全高度网格进行 PHaRLAP O 模实际对照。两边共同使用 8 MHz、6371 km 球地半径、同一地面初始位置和完整初始波矢、同一固定 RX 面、相同碰撞频率与磁场，PH 等离子体与磁旋常数沿用 S4y 匹配值。PH 连续背景通过 `121×17×401`、高度 0–300 km／0.75 km 网格采样，故对照误差包含网格插值和求解差异。

## 固定模拟接收端结果

输入为相同 1 W 模拟物理源和相同固定接收模态，功率并非实测天线功率。结果保存在 [summary.json](../output2/ray_wave_oneway/s5/s5b_backgrounds/summary.json)。

| 参数 | smooth | bubble |
|---|---:|---:|
| RX 面交点距固定中心 / km | 0.024339 | 3.527120 |
| 背景功率 / W | 0.157485014 | 0.0941678367 |
| 散射增量复幅模 / W^0.5 | 0.000630437 | 0.000414031 |
| 相干交叉功率 / W | -0.000188287 | -0.0000915437 |
| 总功率 / W | 0.157297124 | 0.0940764644 |
| 散射有效损耗 / dB | +0.005185 | +0.004216 |
| 总有效损耗 / dB | 8.032792 | 10.265190 |

`L_sc,eff = -10 log10(P_total/P_bg)` 含相干交叉项，`L_total = L_bg + L_sc,eff`；bubble 案例损耗闭合残差为 `-1.30e-15 dB`。与 smooth 的对照复用已接受 S4y 同源主例，bubble 射线、有限束、散射窗和固定端口积分均为本轮新算。

## 检查结果

| 检查 | 结果 |
|---|---|
| 603 个源、RX、沿程、窗口、底侧与三维点的 bubble 标量／批量 Ne | 最大绝对差 / 背景峰值 `7.64e-16`，PASS（阈值 `1e-10`） |
| 零耗减密度／新算完整中心射线退化 | 取样 Ne、共同路程位置、终点、几何路长和群时延差均为 0，PASS |
| 同源 | smooth 与 bubble 的源面坐标、E、H 逐点差均为 0，PASS |
| 零局域散射控制 | `S-S0`、接收增量和背景复幅差均为 0，PASS |
| 散射矩阵及 RX 积分重建 | 窗入口重建最大差 `1.12e-19`；差分场及固定 RX 增量重建差为 0，PASS |
| 背景复幅误差预算 | `2.362e-5 ≤ 1.534e-2` W^0.5，PASS |
| 散射增量复幅误差预算 | `5.918e-7 ≤ 2.070e-5` W^0.5，PASS |
| 总复幅误差预算 | `2.421e-5 ≤ 1.534e-2` W^0.5，PASS |

误差预算沿用 S4y 的项和线性求和，包含横向 `51→101`、纵向 `240→480`／`480→960`、纵向覆盖 `6→8σ`、源面 `31→51`、束截面 `200→100 m`、分裂窗和未保留通道估计；没有以改变判据或 RX 位置代替复算。以上是指定算例的有限采样估计，不代表任意背景或真实天线的全局误差上界。

PHaRLAP 返回 label 1；完整路径位置 RMS **0.339151 m**、最大 **1.066249 m**（小于既有 5 m 路径最大差判据），RX 面交点差 **0.736458 m**、群时延差 **0.004617737 μs**（4.617737 ns）、几何路长差 **0.400776 m**、顶高差 **-0.184887 m**、相位来波方位／仰角差 `5.19e-7° / -1.33146e-4°`。原生输出、输入及可重建比较保存于 [PHaRLAP 目录](../output2/ray_wave_oneway/s5/s5b_backgrounds/pharlap/)。

`tests/_verify_oneway_s5b.py` 实际输出 `S5B_CHECKS PASS; PHARLAP PASS`，额外在 PH 网格抽取 24 个新点对照同一 Provider，检查 B、源初态及全程端点，并回归 TID 标量／批量密度；`compileall` 通过。Root 另执行现有 S5a 统一入口和路线隔离检查，结果 PASS。前两次 MATLAB 启动因沙箱内 MathWorks 服务通信错误 5201 退出；Root 随后在授权的常规用户环境成功运行同一输入并生成本轮 PH 原生输出，未改变物理设置。

## 产物、复现与来源

- 主要实现：`ray_wave_oneway/s5b_background.py`、`s5b_pharlap.py`、`s5b_results.py`、`matlab/oneway_s5b_pharlap.m`；扩展 `s4y_fullpath.py`、`ecef_tid05_corrected.py` 和 `__main__.py`。新增专项验证 `tests/_verify_oneway_s5b.py`；修改 README。已有未跟踪的 S4y 实现为先前工作，本轮在其上按兼容接口扩展。
- [路径背景对比图](../output2/ray_wave_oneway/s5/s5b_backgrounds/fig_s5b_fullpath_backgrounds.png)、[传播参数图表](../output2/ray_wave_oneway/s5/s5b_backgrounds/fig_s5b_parameter_table.png)、[PHaRLAP 对比图](../output2/ray_wave_oneway/s5/s5b_backgrounds/fig_s5b_pharlap_comparison.png)及 [数据表](../output2/ray_wave_oneway/s5/s5b_backgrounds/table_s5b_comparison.md) 由 `python viz/plot_oneway_s5b.py` 从已保存结果生成。
- 从零重跑而保留当前证据：选取新目录并为背景编排、PH、汇总及测试各命令传递相同的 `--output-dir`；完整顺序和命令见 [README](../README.md)。当前成果目录中前六条旧格式数据缺逐文件物理元数据，直接在该目录运行 `--all` 将拒绝复用，不能把它当作可重复运行的缓存。设 `OPENBLAS_NUM_THREADS=1`、`OMP_NUM_THREADS=1` 可避免子进程超额占用线程。已在独立 `s5b_dir_smoke` 目录实际运行密度检查，以及复制有限束和射线后的 `5×5` 零散射窗口调用，确认正常入口将数据读写限定于显式新目录；这个小网格只用于接口隔离，不作为科学收敛证据。
- 本轮启动时目录中没有射线 NPZ；前 0–5 号为逐文件元数据字段加入前已启动的新算，模型清单在启动前写入，且各自保留完成日志、源／RX／步长和新轨迹；6–8 号及零耗减控制包含逐文件物理元数据。为本轮汇总，`--assemble --allow-fresh-legacy-parts` 只对有同轮清单／时间顺序及完成日志的 0–5 号开放；未来 `--all` 缺少或不匹配物理元数据的缓存会拒绝复用。完整新算会把元数据写入每条射线。

后续仍在单程主线：扩展更广的背景与传播分支、覆盖真实输入和观测验证，并由总体计划按已批准顺序推进；不启动双程。当前结果以指定静态参数化背景、8 MHz、O 模及固定模拟端口为适用域。

状态：独立审查 ACCEPT，2026-11-11。[S5b 审查记录](AH3D-ONEWAY-HYBRID-20261105-S5b-review.md)。
