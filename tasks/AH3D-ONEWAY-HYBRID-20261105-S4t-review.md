# S4t 实际移动不规则体联合产品独立审查

| 项目 | 记录 |
|---|---|
| Task ID | AH3D-ONEWAY-HYBRID-20261105 |
| 日期 | 2026-11-09 |
| 独立角色 | Reviewer，`/root/s4_observables_review` |
| 依据 | S4t 细案 v1.1、总体计划 v1.37，最终冻结源码及资产 |
| 项目与分支 | `code/`，`codex/ah-oneway-reflection-scattering` |
| 审查绑定 | HEAD `97d2708` 上当前未提交工作区，最终 CLI 后的 S4t 源码／测试和 `s4t-ecef-frozen-gaussian-v1` 资产 |
| 决定 | **ACCEPT**，当前正式范围内无实质阻塞 |
| 记录方式 | Root 根据 Reviewer 的实际独立复算、审查消息和正式决定持久化 |

## 1. 接受范围

接受 S4t v1.1 的受控单程算例。物理合同为固定等效源与 RX、静止 Chapman 背景、实际移动有限局域扰动、单 O 近轴外段，以及采用 Hann 频窗和两种慢时窗的正式联合时延—Doppler 与相干 P-D。[S4t 细案](AH3D-ONEWAY-HYBRID-20261105-S4t-plan.md) [实施报告](AH3D-ONEWAY-HYBRID-20261105-S4t-report.md)

v1.0 的矩形频窗远时延旁瓣存在明确逐格采样失配。Planner 和 Root 依据实际结果及用户持续授权将 v1.1 的正式定量范围限定为 Hann 频窗，同时保留 5% 标准、原始三路响应和矩形失败数据。矩形频窗属于未收敛诊断，验收决定按正式窗口范围解释。

## 2. 独立审查证据

### 2.1 固定几何与真实漂移

独立核查五频五时的两种空间网格实际点，共 50 个结果。体中心满足沿固定 ECEF 短横轴 60 m/s 平移，背景响应和 RX 偏移在慢时方向不变，源功率偏差小于 9.55×10⁻¹⁴ W。实际 `H_total-H_bg-DeltaH` 最大绝对残差为 2.85×10⁻¹⁷。

独立由三个频率锚点解复插值，在正负 4 kHz 的实际保留点比较。差分最大复幅相对偏差为 0.15455%，51×5 对 101×9 的差分最大变化为 0.21036%。

三个 8 MHz、−20／0／20 s 的 101×9 原始窗经 ECEF 轨迹、Gaussian 体形、S−S0 差分场和 RX 核独立重建，误差为零或约 10⁻¹⁷。中心实际差分响应约为 `0.0006277+0.0000586i`。[原始窗审计](../output2/ray_wave_oneway/s4/s4t_delay_doppler/raw_window_audit.json)

### 2.2 联合变换与归一

独立从保存的原始频率—慢时三路复响应，对 32×32 四种窗组合和 64×32 两种正式组合执行直接二维 DFT，最大绝对差小于 9×10⁻¹⁶。二维 Parseval、复场闭合和相干功率分解均达到浮点舍入量级。

时间 IFFT 的 `exp(+i2 pi nu t_start)` 因子与真实时间正指数 DFT 一致。各响应共享一次固定参考时延，零频背景及窗增益按实际窗口保存。32 个时刻为 −20 至 18.75 s，观测周期参数为 40 s，Doppler 格距为 0.025 Hz。

### 2.3 正式逐格采样

独立比较 16×16→16×32→32×32→64×32 正式 Hann 频窗产品。三个细化步骤在公共轴可报告格上的最大功率差分别为 0.1195%、0.0741%、0.00412%，均低于 5%。细网格新增轴外格均低于 1e-8 W 可报告阈值。较弱格的源归一绝对差另行检查。[采样与窗口证据](../output2/ray_wave_oneway/s4/s4t_delay_doppler/sampling_convergence.json)

摘要显式保留 `formal_hann_pass=true`、`rectangular_diagnostic_pass=false` 与 `all_pass=false`，分别表示正式窗口通过和全窗条件尚有诊断失配。正常 CLI 的完成状态与独立验收分别记录。

### 2.4 含轴外谱尾的物理组合预算

Reviewer 发现初版预算遗漏细网格在粗格范围外的谱尾，并反馈最小修正。Worker 补算后，独立核对每个细化轴的共轴复差与轴外复场 L2 平方和，再与有限物理样本、动态保留误差和域检查组合。

最终 32×32 差分联合 L2 估计为 Hann 频窗／矩形慢时 4.0221%、双 Hann 3.4156%，达到当前 5% 目标。32→64 频率参考下的同构估计约为 4.0212%／3.4146%。这些量是有限频时样本、插值及部分继承中心指标下的受控估计。[逐项预算](../output2/ray_wave_oneway/s4/s4t_delay_doppler/physical_error_estimates.json)

### 2.5 最终正常入口与边界控制来源

Worker 最终运行 `python -B -m ray_wave_oneway --case ecef-ah-ground-delay-doppler`，正常 CLI 完成并退出 0，使用缓存约 14.5 s。运动、原始窗、扩域、采样、预算、S4s 回归及编译日志均完成。

零扰动、零漂移、反向速度、源缩放及正负时延／Doppler 控制由 Worker 的验证日志报告通过。Reviewer 独立复算了前述实际点、原始窗、正式变换、逐格细化和预算，全部边界控制的执行来源按 Worker 日志记录。[最终 CLI](../output2/ray_wave_oneway/s4/s4t_delay_doppler/cli_final.log) [运行摘要](../output2/ray_wave_oneway/s4/s4t_delay_doppler/run_summary.json) [边界摘要](../output2/ray_wave_oneway/s4/s4t_delay_doppler/verification_summary.json)

## 3. 路线分离与底层复用

当前本任务定向检查覆盖原 `models/`、`config.py`、`main.py` 等路径。单程路线独立使用入口、配置和输出，通过适配器复用既有 AH／ECEF、介质和矢量物理内核。仓库还提供此前已有的兼容导出别名，当前分离按运行入口、配置和输出边界表述。

Root 在最后源码冻结后完成 10 个相关 Python 文件的 AST、运行路线隔离及原 AH 定向状态检查，并对最终文档链接与空白作一次收尾检查。

## 4. 延期事项

| 事项 | 结论与后续条件 |
|---|---|
| 矩形频窗远旁瓣 | CONFIRMED／MAJOR／DEFERABLE。16→32 局部复幅差最高约 45.3%、功率差约 96.3%，32→64 仍有失配。若后续将这些旁瓣用于定量结论，需完成对应积分与采样验证。 |
| 连续域误差与混叠界 | UNVERIFIED／MINOR／DEFERABLE。当前有限采样预算、谱边缘及时间加密为受控数值证据。推广速度、尺度或背景后按新案例重查。 |
| 正式产品引用范围 | REQUIRED。后续引用需携带 Hann 正式范围、矩形诊断状态、实际窗宽／窗增益和有限采样预算。 |

## 5. Planner 反馈

下一主线建议共享 NeProvider 的横向非均匀代表场景。先在单频固定源／RX 下检验实际背景空间变化的复场接续、接收方向和三响应，形成总体代表案例与适用域的下一份证据。该扩展依据新的实际计算和独立验证验收。[总体计划](AH3D-ONEWAY-HYBRID-20261105-plan.md)
