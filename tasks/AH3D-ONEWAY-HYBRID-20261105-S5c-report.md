# AH3D 单程混合传播 S5c 实施报告

后续[独立审查](AH3D-ONEWAY-HYBRID-20261105-S5c-review.md)决定为 **ACCEPT**，适用于本次 8 MHz、smooth Chapman 背景的单程 X 入射与 X 同模接收主例。其他背景、一般跨模接收和单程整体完成情况不在该结论范围内；缓存复用的延期事项详见审查记录。本报告末尾的 `READY_FOR_REVIEW` 保留实施交付时的原始状态。

任务 `AH3D-ONEWAY-HYBRID-20261105`，细案 v1.0；用户授权继续单程主线。工作分支为 `codex/ah-oneway-reflection-scattering`，实施期间未提交或推送。S5c 为 smooth Chapman、8 MHz 的单程 **X 入射→X 接收**案例；不代表单程全部能力完成，双程未启动。物理实现沿用既有 AH 射线与磁化 Maxwell 模态框架，局部矢量传播参考 Rino and Carrano (2021), *A vector theory for forward propagation in a structured ionosphere*, [DOI: 10.1016/j.jastp.2021.105558](https://doi.org/10.1016/j.jastp.2021.105558)。

## 新增能力与主例

在 `ray_wave_oneway` 独立路线中增加真实 X 模源、完整 X 射线／有限束、X 局域激励与同模接收；原 AH 默认路线保持不变。O/X 两例具有相同源位置与标量波前、1 W 总源功率、RX 中心／平面／半径及空间载波，各自采用 O 或 X 源与接收偏振。X 源分解为 X `0.999999999999991 W`、O `8.95e-15 W`。地面物理 Ne 近零，建立 X 源谱连续规范时以 `Ne=1e6 m^-3` 构造低密度极化参考；真实射线与 Maxwell 窗始终使用原 Chapman Provider，未把参考密度注入介质。固定 X 接收模板法向通量为 1 W，与非简并 X 极化重叠 `0.999999999999966`。

9 条 X 射线均从地面源经真实介质积分到原固定 RX 面，无低层直线接续。中心 X 路径长 **567.834064 km**、反射顶高 **262.866554 km**、群时延 **2.064376 ms**，RX 面交点距固定中心 **8.465394 km**；相位来波方位／仰角为 **180.000339°／69.995664°**。局域结构未移动，中心射线距结构最近约 8.272 km。

上行、转向及下行非简并点的原生 X 色散归一残差最大 `8.33e-16`，同状态 O 残差最小 `5.86e-3`；有限束 X 电场与非简并 Maxwell X 端口重叠至少 `0.9999999999999998`，抽样 Maxwell 归一残差最大 `2.48e-9`。200 m 截面束的 `beam_power_W` 为约 `1.000000–1.000854 W`，截面从 200 m 加密至 100 m 的影响计入下述误差预算。

## 窗口、功率与误差

局部窗口保留 O/X 全模态矩阵，输入及固定 RX 投影均选 X；散射矩阵重建的 X 差分场和 RX 复幅误差为 0，零局域结构时 `S-S0`、`ΔH` 均为 0。主例的固定模拟 RX 背景功率为 `4.02417469e-4 W`，总功率计算值为 `4.02432957e-4 W`。局域窗前向 O 出口为 `3.14e-20 W`，反向出口为 `1.06e-22 W`；它们作为遗漏通道预算，**不是**已输运到 RX 的 O 模接收功率。

| 复幅 | 估计误差 / W^0.5 | 既定阈值 / W^0.5 | 自检 |
|---|---:|---:|---|
| 背景 `H_bg` | 4.9346e-6 | 1.0030e-3 | PASS |
| 散射增量 `ΔH` | 4.1685e-7 | 5e-6 | PASS，低功率绝对判据 |
| 总复幅 `H_total` | 5.3514e-6 | 1.0030e-3 | PASS |

预算沿用 S4y 的横向、纵向、源采样、窗跨度、分裂窗、束截面细化及其他模／反向通道逐项线性求和。该案例计算出的功率变化为 `+1.5488e-8 W`，保守绝对误差界为 `1.6735e-8 W`，因此**变化方向在本次数值预算下未分辨**；相应微小有效散射损耗的正负也不作为已分辨物理结论。以上为指定静态案例的有限采样估计，Doppler 谱未在 S5c 计算。

## 同参数 PHaRLAP 与回归

PHaRLAP 使用 X 模 `OX_mode=-1`，从实际 X 源位置与波矢／`k0` 启动，使用与 AH 相同的 6371 km 半径、8 MHz、Chapman Ne、B、物理常数约定、零碰撞和固定 RX 面。实际返回 label 1；完整路径 RMS **0.302739 m**、最大差 **2.437687 m**（小于原 5 m 判据）、RX 面交点差 **0.249463 m**、群时延差 **3.706534 ns**、几何路长差 **0.262883 m**、顶高差 **0.089324 m**。PH 背景为完整 0–300 km 网格，其插值与求解差异包含在上述误差中。

共享接口的 O 默认分支进行了 smooth `31×31`／40 层小窗实际复算：`H_bg`、`ΔH`、`H_total`、`S`、`S0`、入射场及差分场与既有结果逐项最大差均为 0。`tests/_verify_oneway_s5c.py` 实际输出 `S5C_CHECKS PASS; X_PHARLAP PASS; O_REGRESSION PASS; POWER_CHANGE_SIGN UNRESOLVED`；检查覆盖源／固定模板、9 射线、X 模色散和 Maxwell 极化、窗重建、零结构、功率闭合、PH 实际 X 初态及 O 回归。上述自检不是独立 ACCEPT。

## 文件与复现

主要实现为 `ray_wave_oneway/s5c_modes.py`、`s5c_results.py`，PH 独立封装为 `s5c_pharlap.py` 与 `matlab/oneway_s5c_pharlap.m`；小幅扩展 `ecef_ground_source_design.py`、`ecef_actual_field_integral.py`、`ecef_tid05_corrected.py`、`s4y_fullpath.py`、`s4y_receiver.py` 和正常入口，默认均保留 O 行为。新增 `tests/_verify_oneway_s5c.py`。主例目录为 [s5c_modes](../output2/ray_wave_oneway/s5/s5c_modes/)，其中 [summary.json](../output2/ray_wave_oneway/s5/s5c_modes/summary.json) 和 [observables.csv](../output2/ray_wave_oneway/s5/s5c_modes/observables.csv) 保存复幅、误差、可分辨性和传播参数。[O/X 完整路径图](../output2/ray_wave_oneway/s5/s5c_modes/fig_s5c_ox_fullpaths.png)、[参数对比图](../output2/ray_wave_oneway/s5/s5c_modes/fig_s5c_ox_parameters.png)及 [X 模 PH 对比图](../output2/ray_wave_oneway/s5/s5c_modes/fig_s5c_x_pharlap.png) 由 `python viz/plot_oneway_s5c.py` 使用已保存结果绘制。

复算顺序、正常入口和 `--output-dir` 用法见 [README](../README.md)。已在独立目录以复制的射线／束执行低分辨率零结构窗口，确认参数入口的数据读写路径；该小网格只检查接口隔离，不作为物理收敛证据。PH 输入、原生 MAT 和比较结果均为本轮实际 X 计算，MATLAB 由 Root 在已授权常规用户环境运行。

状态：READY_FOR_REVIEW。
