# AH 单程参数化 O 模版本 v0.1：S5 验收与接口合同

| 项目 | 内容 |
|---|---|
| Task ID | AH3D-ONEWAY-HYBRID-20261105 |
| 日期 | 2026-11-11 |
| 状态 | ACCEPT；S5a 实施与声明适用域的 S5 单程版本均已独立接受 |
| 版本对象 | AH 单程反射—散射参数化 O 模版本 v0.1 |
| 依据 | 总体计划 v1.47 第 1、3、9 节；S5a 细案 v1.1；S4y 独立 ACCEPT |
| 当前独立审查 | [S5a 与 S5 v0.1 独立审查](AH3D-ONEWAY-HYBRID-20261105-S5a-review.md)，2026-11-11 |

## 1. 版本目标与适用域

本版本将完整背景传播、局域反射／散射变化和固定接收端相干积分连接起来，提供可统一运行的单程参数化传播产品。验收对象为声明适用域中的计算实现、数值证据和产品接口。

- 球地半径 6371 km；共同 8 MHz、地面 1 W 模拟矢量源；固定位置、方向和偏振、半径参数 5 km 的单位功率高斯接收模态。
- 平滑 Chapman、TID 1%、TID 5% 三背景；使用已接受的参数、介质时刻、磁场与碰撞频率设置。
- 完整 AH O 模主支／九射线有限束及近轴输运；局域磁化分层 Maxwell 窗；固定 RX 空间相干积分。
- 规定的各向异性高斯电子密度增量。结构尺度、幅度和漂移为数值案例设定；背景 TID 与局域密度增量分别定义。
- 单频三背景主例由 S5a 正常入口实际重算窗口及接收积分；完整路径、有限束和源合同显式复用 S4y 输入。静态宽带与漂移谱作为已接受的扩展产品证据关联，标明原运行阶段。

真实天线标定和实测符合程度单列状态；本版本的端口功率指规定模拟收发端口下的耦合功率。

## 2. 正常运行入口

在 `code/` 运行：

```powershell
& 'C:\Users\12238\.conda\envs\pytorch_cpu\python.exe' -B -u -m ray_wave_oneway --case fullpath-oneway --background all --output-dir output2/ray_wave_oneway/s5/s5a_fullpath
```

单背景用 `--background smooth`、`tid01` 或 `tid05`。读取已有 S4y 原生结果使用显式 `--reuse-results`，输出必须保留该执行模式。默认运行重新求解局域窗口与固定接收积分，并使用现有完整路径输入。

本版本保留现有输入依赖，包括完整射线／有限束、源／接收／局部结构合同及已接受的参考结果。输入文件清单记录在统一结果的 `provenance` 中；源合同及路径的生成入口见 S4y 细案和实施报告。它是以已接受完整路径资产为输入的运行接口。

## 3. 冻结的产品合同

机器产品格式标识为 `ah3d-oneway-fixed-rx-v1`，模型版本名称为参数化 O 模 v0.1。两者分别标记数据格式与本次声明的模型适用域。

| 产品 | 约定 |
|---|---|
| `case_{background}_g101_s480_src51.json/.npz` | 原生求解结果；保存源面至 RX 面的全程路径、复场、局部窗响应及接收积分所需数组 |
| `summary.json` | 格式、执行模式、适用域、各背景观测量、损耗预算和输入／证据来源 |
| `observables.csv` | 各背景一行；列名注明单位；复数拆为实部和虚部 |
| `results.md` | 可直接阅读的三背景传播与损耗对照表 |
| `execution.log` | 本轮正常入口的实际新算日志 |

复数 JSON 采用 `[real, imag]`。接收复响应以 \(\mathrm{W}^{1/2}\) 为单位，功率以 W 为单位；统一结果的路长与高度为 km，群时延为 ms，频率为 MHz，来波角为度。NPZ 各数组单位依字段名及原生定义保存，不能把统一表单位反套到全部原生字段。

`group_delay_ms` 明确定义为完整 AH 中心射线由源面至固定 RX 面的群时延，来自原生数组 `path_group_time_s[-1]` 乘以 1000。接收总复响应的频率相位斜率所定义的相干群时延属于另一项观测量，需要使用多频 `H_total(f)` 计算并另行命名；本列不承载该值。

高度是相对 6371 km 球面的高度；反射顶高是完整中心路径的最大高度，局域结构中心高度单独记录。来波角按接收端相位方向 \(-\mathbf k\) 定义，以北为 0°、向东递增，仰角向上为正。接收面偏移是固定 RX 切平面中相对接收中心的距离。

功率由复场相干合成：

\[
H_{\rm total}=H_{\rm bg}+\Delta H,\qquad
P_{\rm total}=|H_{\rm bg}|^2+|\Delta H|^2+
2\operatorname{Re}(H_{\rm bg}^*\Delta H).
\]

在同一源功率 \(P_{\rm TX}\) 下，冻结损耗定义为

\[
L_{\rm total}=-10\log_{10}\frac{P_{\rm total}}{P_{\rm TX}},\quad
L_{\rm bg}=-10\log_{10}\frac{P_{\rm bg}}{P_{\rm TX}},\quad
L_{\rm sc,eff}=-10\log_{10}\frac{P_{\rm total}}{P_{\rm bg}}.
\]

由此保存 `L_total_dB`、`L_bg_dB`、`L_sc_eff_dB` 和闭合残差。有效散射附加项包含相干干涉与固定端口耦合，允许为负。结果携带已有有限采样组合估计与调制符号的可分辨状态；TID 5% 不据当前微弱调制的符号形成新物理结论。

接口的后续兼容扩展保留上述单位、复数表示和损耗语义；改变这些语义时使用新的格式标识。O/X 多分支、更多场景与实际端口扩展按后续适用域另行验收。

## 4. S5 最小验收的证据映射

总体计划允许复用既有局部接受证据，新增验证集中在新链路与新观测量。以下映射用于本次版本审查。

| S5 要求 | 直接实物与独立记录 | 本轮处理及证据含义 |
|---|---|---|
| 同介质替换与零结构恢复 | [S4y 零扰动主链控制](../output2/ray_wave_oneway/s4/s4y_fullpath/case_smooth_g31_s40_src51_strength0.json)；[S2 审查](AH3D-ONEWAY-HYBRID-20261105-S2-review.md)；[S3 审查](AH3D-ONEWAY-HYBRID-20261105-S3-review.md) | 复用已接受结果；零结构的差分接收复幅约为 \(4.19\times10^{-17}\,\mathrm{W}^{1/2}\) |
| 横向不规则体 | S4y 两横向网格上的各向异性高斯窗口；[S4y 审查](AH3D-ONEWAY-HYBRID-20261105-S4y-review.md)逐格重建差分场及固定 RX 复幅 | S5a 三背景重新求解同设定窗口与接收积分，独立核对原生数组及相干关系 |
| 局部方法独立规范对照 | [S3 指标](../output2/oneway_hybrid_20261105/s3/metrics.json)、[代表场](../output2/oneway_hybrid_20261105/s3/representative_fields.npz)及 [S3 独立审查](AH3D-ONEWAY-HYBRID-20261105-S3-review.md) | 两横向周期 Maxwell、新侧带及弱扰动 Born 对照；范围为对应局部规范题，不作为 S4y 全链路误差的上界 |
| 三维磁化完整背景 | S4y 三背景完整九射线束、固定 RX；[完整路径 PHaRLAP 对照](../output2/ray_wave_oneway/s4/s4y_fullpath/pharlap/summary.json)；[S4y 审查](AH3D-ONEWAY-HYBRID-20261105-S4y-review.md) | 复用已接受完整路径；PH 对照验证 O 模中心射线，接收复场由窗口与积分证据支持 |
| 正常入口与统一产品 | [S5a 方案](AH3D-ONEWAY-HYBRID-20261105-S5a-plan.md)；新入口、三背景原生结果及统一表 | 本轮实际 fresh solve 和针对性检查；最终审查须读取本轮完整产物 |
| 宽带与时间变化产品 | [S4y 动态谱](../output2/ray_wave_oneway/s4/s4y_fullpath/dynamic/summary.json)；[S4y 报告](AH3D-ONEWAY-HYBRID-20261105-S4y-report.md) | 复用既有静态宽带及漂移谱，不声明本轮重新计算频率—时间网格 |

历史生成结果中的 `READY_FOR_REVIEW` 等字段保留其生成时含义。后续独立接受状态由实际审查文件给出，不将历史数值结果的状态字段改写为审查结论。

## 5. 接受条件与后续路线

本轮完整三背景新算、统一入口、产品与损耗定义、执行来源和上述证据映射已通过独立 Reviewer 审查。S5 按“声明适用域的参数化 O 模单程版本验收完成”记录，接受范围对应本合同第 1 节。[独立审查](AH3D-ONEWAY-HYBRID-20261105-S5a-review.md)

2026-11-11 用户明确要求先完成单程全部工作。v0.1 保留为限定范围的阶段验收；当前继续完善单程背景、全程模式、统一观测量和完整运行链路，单程总体完成后再转双程。该优先级调整不改变本合同已接受的接口和结果范围。[总体计划当前主线](AH3D-ONEWAY-HYBRID-20261105-plan.md)

## 6. 单程完善的后续阶段记录

S5b 已获独立 ACCEPT：新增指定静态参数化 bubble 背景的 8 MHz O 模完整九射线、有限束、局域散射窗及固定 RX 相干积分，实际完成同参数 PHaRLAP 对照。路径 RMS 差为 0.339 m，固定 RX 面交点差为 0.736 m；零耗减、零散射和复幅预算通过。[S5b 实施报告](AH3D-ONEWAY-HYBRID-20261105-S5b-report.md)；[S5b 独立审查](AH3D-ONEWAY-HYBRID-20261105-S5b-review.md)。

S5c 已获独立 ACCEPT：smooth／8 MHz 真实 1 W X 模源、完整九射线与有限束、局域同模交接和固定 X 接收实际新算，完成 O 小窗回归及 PHaRLAP 实际 X 模对照。全程路径 RMS 差为 0.302739 m、最大差为 2.437687 m；三项复幅预算通过，局域微小功率变化的方向未分辨。[S5c 实施报告](AH3D-ONEWAY-HYBRID-20261105-S5c-report.md)；[S5c 独立审查](AH3D-ONEWAY-HYBRID-20261105-S5c-review.md)。

S5d 已获独立 ACCEPT：tid05／bubble05 两背景各自完成九条完整 X 射线、有限束、局域窗口、固定 X 接收和数值预算。PH 全程 RMS 差为 0.529188／0.273408 m，最大差为 2.659268／1.932065 m；三项复幅预算均通过，X 微小功率变化方向在本次有限采样预算下分别未分辨／已分辨。三类代表背景六组 O/X 产品已更新图稿。[实施报告](AH3D-ONEWAY-HYBRID-20261105-S5d-worker-report.md)；[独立审查](AH3D-ONEWAY-HYBRID-20261105-S5d-review.md)。

上述阶段扩大了已有背景与全程模式的案例证据，不追溯修改 v0.1 合同。单程整体继续推进统一 NeProvider／spread-F、明确的跨模接续、完整运行链和统一观测产品；当前不进入双程。
