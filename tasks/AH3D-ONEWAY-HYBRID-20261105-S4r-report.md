# S4r-a 球地心 AH 穿焦近轴复场输运实施报告

| 项目 | 记录 |
|---|---|
| Task ID | AH3D-ONEWAY-HYBRID-20261105 |
| 日期 | 2026-11-08 |
| 实施依据 | 总体计划 v1.31、S4r 细案 v1.2、用户继续实施授权 |
| 当前状态 | ACCEPT，限定 S4r-a 局域近轴输运核及受控 1D O/TE Airy 相位对照 |
| 实际协作 | Planner 提供物理与接口分析，Worker 实施和自检，Reviewer 独立审查，Root 协调及归档 |
| 代码状态 | codex/ah-oneway-reflection-scattering 分支的未提交工作树 |

## 1. 本轮实现

球地心 AH 斜入射中心轨迹在径向顶点仍可传播，实际有限射线束存在焦散。当前实现采用九条实际 AH 射线建立正则平面映射，传播复 Gaussian 曲率并连续跟踪行列式相位，携带作用量、功率和 E/H 规范跨过焦散。

| 文件 | 作用 |
|---|---|
| `ray_wave_oneway/ecef_selected_mode.py` | 从真实介电张量及 AH 波矢提取所选传播模的 E/H，支持另一模为倏逝模的沿程位置 |
| `ray_wave_oneway/ecef_natural_gaussian.py` | 自然横截面的九射线相空间映射、复曲率、连续相位及物理场 |
| `ray_wave_oneway/ecef_natural_case.py` | 共同球地心 Chapman/B 下的单频 O 模主算例与证据保存 |
| `ray_wave_oneway/ray_bundle_transport.py` | 共用物理法向 Poynting 通量计算 |
| `ray_wave_oneway/ecef_gaussian.py`、`ecef_gaussian_case.py` | 固定平行截面的控制与历史诊断 |
| `ray_wave_oneway/__main__.py` | 独立单程入口及自然截面算例调度 |
| `tests/_verify_oneway_natural_*_s4r.py`、`tests/_probe_oneway_natural_*_s4r.py` | 合同、均匀及聚焦控制、真实有限偏移和独立反射参考 |

输入、输出及沿程截面以实际中心群流方向为法向。正则变量采用米和 rad/m，映射分块为 A、B、C、D。以源曲率 Z0 构成 Q=A+B Z0、P=C+D Z0，复曲率为 \(Z=P Q^{-1}\)，连续的复行列式因子携带 Gouy 相位。

## 2. 共同算例与结果

背景采用球对称 Chapman，foF2=9.5 MHz、hmF2=300 km、ymF2=30 km，地球半径为 6371 km。磁场强度为 45 μT，中心传播平面内倾角为 45°。频率为 8 MHz，参考地面射线仰角为 70°。该参考射线返回地面，顶点为 269.451973 km，总群时延为 2.127215 ms。

本轮有限源定义在上行局部截面，源高 230.837683 km，1/e 场半径为 1 km，功率为 1 W。输出截面位于下行 200.388458 km。背景中心轨迹、射线历史、自然基底及实际复场保存在同一算例目录中。

| 项目 | 最终数值 |
|---|---|
| 实位置束焦散过零 | 1 次 |
| 动量差分步长 | 2e-5 rad/m |
| 沿程功率 | 0.996738–1.002399 W |
| 最大无量纲辛残差 | 0.0130661 |
| 最大原始射线色散壳残差 | 9.83e-11 |
| 最窄场半径 | 194.16 m |
| 全程最小局地 k·w | 12.4773 |
| 559→1116 截面出口复幅变化 | 0.011396% |
| 动量步长 1e-5→2e-5 的出口复 E/H 变化 | 0.0834%，相位 0.000822 rad |
| 径向主轴 ±2 km 真实射线落点误差 | 0.2885%／0.3004% |
| 径向主轴 ±2 km 二次波前误差 | −0.005226／0.005372 rad |
| 另一横向主轴 +1 km 真实射线落点／波前误差 | 0.0070%／3.77e-6 rad |

旧固定顶点法向的 8 km／2 km 整束近似在实际有限偏移对照中失效，原结果保留为诊断。当前自然截面及 1 km 束宽依据实际波前、近轴尺度与数值对照选取。结果适用于当前无耗、孤立 O 模和规定局域束合同。

## 3. 独立控制与运行证据

| 控制 | 结果 |
|---|---|
| 均匀介质独立角谱 | 复幅相对差 1.913e-5，最大功率误差 2.006e-8 |
| 低磁场各向同性极限的解析聚焦 | 穿焦复幅差 1.872e-8，相位差 3.978e-9 rad，连续 det(Q) 相位跨过 π |
| 受控分层 1D O/TE 有限 Gaussian Airy 角谱 | 7→15 阶变化 9.373e-5，输运复响应差 0.340163%，相位差 −0.002491 rad |
| 上述分层控制的真实焦散与功率 | 过零 1 次，0.999747–1.000339 W |
| 自然截面合同自检 | 21／21 |
| Root 定向检查 | 最终 S4r 相关 20 个 Python 文件 AST 及尾部空白检查通过，路由隔离输出 Isolation PASS |

一维 Airy 参考的焦散方向场半径为 500 m，面外取宽束极限。两种算法使用同一有限物理源、固定输出及绝对相位，检验焦散主方向的反射相位合同。参考系数包含上下行传播与反射相位，比较过程中保持共同 E/H 及功率规范。其物理控制范围为受控平层 2.5D。

Reviewer 使用独立 TE 常微分方程及衰减 Airy 解重算参考，15→31 阶变化约为 5.2e-8。以严格标量电场源代替模式归一谱权重的参考变化约为 5.29e-5。参考与交付算法共用源模式提取组件，物理相位证据限定于当前受控平层合同。冻结九射线的模式规范连续，代表截面同点波矢误差／模间距最大为 2.71e-5。

通量接口已修正为单位归一模态的物理 `normal_flux`，定义为 0.5 Re(E×H*) 沿截面法向的分量，单位为 W/m²。输运方程原有双线性量独立返回为 `maxwell_bilinear_flux`。主粗／细 NPZ 已由冻结轨迹刷新，当前模态物理通量为 1±7e-16 W/m²。早期诊断 NPZ 的同名旧字段采用原双线性约定，读取历史文件时按 `poynting_refresh.json` 的记录解释。

正常入口在 `code/` 下运行。

```powershell
& 'C:\Users\12238\.conda\envs\pytorch_cpu\python.exe' -B -m ray_wave_oneway --case ecef-ah-gaussian
& 'C:\Users\12238\.conda\envs\pytorch_cpu\python.exe' -B tests/_verify_oneway_natural_contract_s4r.py
& 'C:\Users\12238\.conda\envs\pytorch_cpu\python.exe' -B tests/_verify_oneway_natural_gaussian_s4r.py
```

冷启动入口退出 0，保存场与此前最终 1 km 候选一致。冷启动开始后曾增加入参检查及受控聚焦所需的可选椭圆曲率接口，最终代码已重跑均匀和聚焦控制。运行记录见 `output2/ray_wave_oneway/s4/s4r_ecef_natural/cli_session_log.txt`。

主要产物位于 `output2/ray_wave_oneway/s4/s4r_ecef_natural/`，包括 `summary.json`、`natural_raw_rays.npz`、`natural_beam.npz`、两横向有限偏移 JSON/NPZ 和 `uniform_focus_control.json`。独立参考见 `output2/ray_wave_oneway/s4/s4r_fullwave_turn/airy_1d_summary.json`。

## 4. 当前范围与后续主线

本轮交付为 S4r-a 局部近轴输运工程核及受控反射相位证据。实际 Chapman 背景下与完整二维磁化 Maxwell 复场的 5% 等价性继续待验。二维 full-B 角谱 15→21 阶仍变化 13.2%，该结果保留为未收敛参考。

S4r 后续接续包括共同地面有限源、实际不规则体局部波动窗、散射生成模式、固定地面 RX，以及 H_bg、H_total、DeltaH 和相干功率。总体计划原有三响应验收标准继续适用。双程扩展仍按单程主链验收后的路线推进。

参考路线沿用总体计划第 8–10 节，焦散数值方法补充 M1 基础文献。实际网页 ChatGPT 本轮调用为零，当前工作采用内部 Planner、Worker、Reviewer 协作。[总体计划](AH3D-ONEWAY-HYBRID-20261105-plan.md) [S4r 细案](AH3D-ONEWAY-HYBRID-20261105-S4r-plan.md) [独立审查](AH3D-ONEWAY-HYBRID-20261105-S4r-review.md)
