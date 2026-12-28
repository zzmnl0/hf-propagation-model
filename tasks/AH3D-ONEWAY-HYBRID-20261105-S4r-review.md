# S4r-a 独立审查记录

| 项目 | 记录 |
|---|---|
| Task ID | AH3D-ONEWAY-HYBRID-20261105 |
| 日期 | 2026-11-08 |
| 审查人 | 独立 Reviewer，/root/s4_observables_review |
| 依据 | 总体计划 v1.31、S4r 细案 v1.2、S4r-a 实施报告及冻结源码／结果 |
| 决定 | ACCEPT，限定局域近轴输运核及受控 1D O/TE 有限 Gaussian Airy 穿焦相位对照 |
| 归档 | Root 根据 Reviewer 正式正文归档 |

## 1. 对象与接受范围

项目目录为 `D:\code11\IRI01\IRI03\TID\code`，分支为 `codex/ah-oneway-reflection-scattering`。审查绑定当前未提交工作树中冻结的 S4r-a 源码、测试及通量修正后主粗／细 NPZ。

主要源码为 `ray_wave_oneway/ecef_natural_gaussian.py`、`ecef_selected_mode.py`、`ecef_natural_case.py`、`ecef_gaussian.py` 和 `ray_bundle_transport.py`。主要产物位于 `output2/ray_wave_oneway/s4/s4r_ecef_natural/`，参考位于 `s4r_fullwave_turn/airy_1d_summary.json`。

当前接受范围包括实际球地心 AH O 波轨迹上的局域近轴复场输运、选定 1 km／1 W 源的数值控制，以及受控平层 1D O/TE 穿焦相位合同。S4r 总阶段保持实施中，后续验收覆盖地面源、实际散射窗、生成模式、固定地面 RX 和三项接收响应。

## 2. 独立复算

| 核验 | 独立结果 |
|---|---|
| 冻结曲率与场 | Q／Z 最大重算差约 2.1e-12／5.8e-17，出口复场逐分量一致 |
| 连续相位 | det(Q) 最大步长约 0.01499 rad，实射线映射经过 1 次焦散 |
| 实际束功率 | 由曲率与振幅独立积分，0.996738–1.002399 W |
| 数值裕度 | 最大辛残差约 0.01307，最小 k·w 约 12.48 |
| 截面加密 | 粗／细复场差约 0.01140%，相位差 −0.0001116 rad |
| 动量差分 | 2e-5 相对 1e-5 rad/m，复场差约 0.08345%，相位差 −0.0008220 rad |
| 中心模式 | 全部 1116 面的同点波矢误差／模间距最大约 1.86e-5，最小间距点的误差约 4.12e-13 rad/m |
| 九射线模式 | 相邻 E/H 归一重叠最低约 0.999873，代表截面同点误差／模间距最大约 2.71e-5 |
| 径向有限偏移 | 最终截面上 ±2 km 的位置误差约 0.2896%／0.2998%，相位误差 −0.005226／0.005371 rad |
| 另一横向偏移 | +1 km 的位置误差约 0.0070%，相位误差约 3.77e-6 rad |

模式按 AH 色散分支识别，同点误差核对与规范连续性支持当前中心支和九射线抽查范围。

Reviewer 独立使用线性段衰减 Airy Ai 解与 TE 常微分方程接续，再积分固定出口的有限 Gaussian 角谱。15 阶复响应约为 `0.4755021841 + 0.8431195014i`，31 阶约为 `0.4755022035 + 0.8431195476i`，加密变化约 5.2e-8。交付算法与参考的复响应差约 0.340%，相位差约 −0.00249 rad。严格标量电场源与模式归一谱权重的参考差约为 5.29e-5。

该物理参考与交付算法共用源模式提取组件，支持受控平层 O/TE 近轴合同。实际 Chapman 二维磁化介质的全波等价性需要相应收敛参考。

## 3. 通量接口返工与复核

原 `normal_flux` 字段保存 Maxwell 导数双线性量，约为物理 Poynting 通量的 −4 倍。Worker 已将当前自然面和平行面返回值修正为物理法向 Poynting 通量，原内部量独立返回为 `maxwell_bilinear_flux`。

Reviewer 独立重跑合同检查为 21／21。主粗／细 NPZ 的其余共同字段逐项一致，旧 `normal_flux` 等于新 `maxwell_bilinear_flux`。由 E/H 重新计算的物理 Poynting 与新字段一致，`bilinear + 4*Poynting` 最大误差约 1.78e-15。历史约定记录在 `poynting_refresh.json`。

## 4. 路线隔离与运行证据

新路径采用独立 `ray_wave_oneway` 入口、配置和输出，复用已有 AH 物理内核。Reviewer 检查了调用关系及原 AH 入口、配置和射线文件。Root 最终定向检查显示原 `config.py`、`main.py`、`main2.py`、`models/`、`legacy/` 状态为空，最终路线隔离输出为 Isolation PASS。隔离脚本由 Root 运行，Reviewer 检视其结果和相关调用。

Root 对最终 20 个相关 Python 文件完成 AST 与尾部空白检查。当前范围内的阻塞项已解决。

## 5. 延期事项与后续要求

| 事项 | 状态与处置 |
|---|---|
| 最终源码完整冷启动 | MINOR／DEFERABLE。已有冷启动早于后加参数、历史校验及通量字段修正，最终源码通过定向调用和合同检查。在 S4r 整链正常入口验收时补跑完整 CLI |
| 历史 NPZ 的字段约定 | MINOR／DEFERABLE。早期诊断及 Airy NPZ 的 `normal_flux` 保留原双线性含义。用于接窗或物理功率计算前，按刷新记录解释或转换 |
| 实际二维 Chapman 全波与地面整链 | S4r 后续主线。二维 full-B 角谱 15→21 阶仍变化约 13.2%，需先解决参考收敛，再验证相应全波复场及完整接收响应 |

后续继续执行总体计划中共同源、固定 RX、H_bg、H_total、DeltaH 及复幅判据。当前 ACCEPT 绑定本记录的局部子阶段及适用范围。[实施报告](AH3D-ONEWAY-HYBRID-20261105-S4r-report.md) [细化方案](AH3D-ONEWAY-HYBRID-20261105-S4r-plan.md) [总体计划](AH3D-ONEWAY-HYBRID-20261105-plan.md)
