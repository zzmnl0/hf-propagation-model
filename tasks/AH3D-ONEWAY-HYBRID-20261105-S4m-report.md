# S4m 一般三维 AH 射线束复场输运实施报告

| 项目 | 当前记录 |
|---|---|
| Task ID | AH3D-ONEWAY-HYBRID-20261105 |
| 日期 | 2026-11-07 |
| 实施依据 | S4m 细案 v1.2，用户本轮继续实施授权 |
| 状态 | 300 m 与 1 km 的 O/X 均获限定范围独立 ACCEPT，共 648 束九点输运 |
| 路线 | `codex/ah-oneway-reflection-scattering` 工作树中的独立 `ray_wave_oneway/` 包 |
| 归一 | 300000 m² 上 1 W 参考照明，单频、固定有限 E/H 接收模板 |

## 1. 已实现的主链

散射窗口出口复场已接入实际三维 AH 射线束，输运至共同物理接收面。新增六分量 Maxwell 一阶 WKB 输运，包含束面积 Jacobian、波前混合 Hessian、完整空间偏振导数和偏振相位。完整 N9 角谱有 81 个横向 bin，每个 bin 双模出射，共 162 束，每束由九条实际空间射线恢复局部复场。

主交付独立验收覆盖 300 m O/X 和 1 km O，共 486 束。精确内部场驱动的输运对照与自主前向近似链路分别保存，均通过细案的有限模板接收判据。[独立审查](AH3D-ONEWAY-HYBRID-20261105-S4m-review.md)

## 2. 方程与接口

采用 `exp(iθ − iωt)`，六分量状态为 `Psi = (E, H)`，材料参数使用 SI 单位。

```text
D = omega diag(epsilon, mu) + [[0, K(k)], [-K(k), 0]]
epsilon = epsilon_0 epsilon_r, mu = mu_0 I
C_j = dD/dk_j
V_j = Psi† C_j Psi = -4 S_j
B = sum_j Psi† C_j d_j Psi
V dot grad(a) = -B a
```

单位固定平面法向功率端口的幅度为 `J^(-1/2)`，偏振相位率为 `-Im(B)/V_s`。固定坐标法向导数减去横向平流。初始横向相位、AH 动力学作用量与偏振相位分别记录。E/H 空间导数统一在固定 ECEF 分量中恢复。

S4l 原 NPZ 保存完整窗口与外延后的场。本轮重建窗口 A 与背景外延 B，在右端无入射时恢复内部复场。

```text
x = solve(I - A22 @ B11, A21 @ a)
y = B11 @ x
receiver = B21 @ x
```

精确内部 `(x, y)` 驱动对照链路。自主前向链路另用无外延反馈的窗口前向初值。两者的背景、总场、差分场和接收响应分别保存。

邻点初态由固定切向相位和当地 Ne/B 求 on-shell 法向波矢，用四分量切向 E/H 匹配当地正／反 O/X。接收面进行局地与参考端口转换。当前接口适用于光滑、无碰撞、分离模态及非焦散区域，非零碰撞输入会明确报错。

## 3. 同源全波接收比较

以下为精确内部场驱动结果，复响应同时检验幅度与相位。

| 范围 | 中央 H_total 相对差 | 中央 DeltaH 相对差 | 侧向 H_total 相对差 | 侧向 DeltaH 与实际判据 |
|---|---:|---:|---:|---|
| 300 m，O 入射 | 3.7964e−6 | 3.6619e−6 | 3.2302e−5 | 绝对差 1.7458e−9，参考功率 7.9961e−9 W，绝对判据 |
| 300 m，X 入射 | 4.1436e−6 | 4.3115e−6 | 3.8378e−5 | 相对差 1.9929e−5，参考功率 1.2166e−8 W，相对判据 |
| 1 km，O 入射 | 7.25e−6 | 1.15e−5 | 8.68e−4 | 相对差 3.4222e−4，参考功率 2.1051e−8 W，相对判据 |

阈值沿用细案的 5% 相对差。参考功率低于 1e−8 W 时使用 5e−6 复幅绝对差。1 km O 侧向 DeltaH 的绝对差为 4.965e−8，该项按实际参考功率使用相对判据。

自主前向链路的全部规定接收比较也通过。300 m O/X 中央 DeltaH 相对差为 7.2415e−6／9.2890e−6。1 km O 中央 H_total／DeltaH 相对差约为 7.24e−6／1.00e−5，侧向约为 8.68e−4／3.44e−4。

Reviewer 从 E/H 独立重算有限孔径积分，300 m O/X 与保存 H 的最大差为 9.31e−17／1.39e−16，1 km O 为 1.25e−16。参考场逐项一致，保存场的 `total − bg = delta` 恒等式成立。内部反馈残差不超过 1.43e−16，恢复的全波接收向量相对差不超过 2.99e−15。

## 4. 九点修复与必要控制

初期五射线方法在邻点复用中心横向偏振导数，随后差分相位时会遗漏横向二阶项。Reviewer 要求整改后，改为中心、四轴点和四角点的九点共同面二次拟合，恢复各邻点完整空间导数。原五条轨迹保留，只补四条角点射线，五点结果作为诊断。

| 控制 | 实际结果 |
|---|---|
| 均匀磁化介质 O/X 完整 E/H | 相对误差 2.19e−10／2.69e−10，核心测试由 Reviewer 独立重跑 |
| 均匀束面积 Jacobian | 最大误差约 2.3e−16 |
| 空间变化相位规范 | 完整场误差 1.41e−8 |
| 九点二次场导数控制 | 误差 4.03e−14 |
| 486 束九点相位独立重建 | 从实际 E/H、共同面坐标、平流和连接项逐束重算，与保存相位一致 |
| 实际 Ne/B 的 Maxwell 与 AH 检查 | 抽查中心及边缘谱，本征／色散残差小于 9.86e−11，法向功率偏差不超过 5.6e−16 |
| 300 m 几何 | 最小 J 大于 0.99996，边缘真实射线最大相位差 5.39e−9 rad、落点差 4.43e−6 m |
| 1 km O 几何 | 最小 J 为 0.999879，边缘相位差 1.60e−8 rad、落点差 1.43e−5 m |
| 九点相对五点的接收改变量 | 300 m O/X 最大约 1.80e−10，1 km O 最大 4.68e−10 |
| 1 km O 全波参考 8／16 层 | 最大接收相对差 2.62e−5，正式比较使用 16 层 |
| 1 km X 全波参考 8／16 层 | 最大接收相对差约 3.13e−5，X 九点输运已计算并独立补审通过 |

1 km O 中心谱联合细化将邻距 30→15 m、最大步长 0.1→0.05 km、共同面 21→41。Jacobian 最大变化 5.97e−12，中心作用量变化 1.30e−8 rad，单谱中央 H_total 变化 7.65e−9、DeltaH 变化 9.31e−12。该项按代表性束的联合控制记录。

缓存记录实际 `ONEWAY_AH_FD_SETTINGS` 和 `ONEWAY_L2_SETTINGS`，本批已知设置直接补入对应缓存。Reviewer 模拟改变差分设置后，缓存正确拒用。300 m 单分支 CLI 保存独立汇总并标记 `PARTIAL_SELECTED_BRANCHES`，完整 O/X 调用生成 canonical。1 km canonical 的预期范围为 O，X 单独保存分支结果。

## 5. 源码、入口与执行记录

新增 `ray_bundle_transport.py`、`ray_bundle_refine.py`、`parameterized_transport.py`、`parameterized_transport_config.py`、`parameterized_transport_long.py`，独立 CLI 增加案例分发。四个专项脚本为 `_verify_oneway_ray_bundle_s4m.py`、`_verify_oneway_parameterized_transport_s4m.py`、`_probe_oneway_polarization_9ray_s4m.py` 和 `_probe_oneway_bundle_convergence_s4m.py`。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m ray_wave_oneway --case parameterized-transport
python -m ray_wave_oneway --case parameterized-transport-refine
python -m ray_wave_oneway --case parameterized-transport-1km-reference
python -m ray_wave_oneway --case parameterized-transport-1km
python -m ray_wave_oneway --case parameterized-transport-1km-refine
python tests/_verify_oneway_ray_bundle_s4m.py
python tests/_verify_oneway_parameterized_transport_s4m.py O
python tests/_verify_oneway_parameterized_transport_s4m.py X
python tests/_verify_oneway_parameterized_transport_s4m.py O long
```

300 m 输出位于 `output2/ray_wave_oneway/s4/parameterized_transport/`，1 km 位于其 `long_1km/`。保存射线与九点共同面记录、内部端口、E/H 接收场、模板响应、全波参考、汇总及清单。

300 m O/X 与 1 km O 正常 CLI 汇总均退出 0，产物状态为 `COMPUTED_PENDING_REVIEW`，验收决定由独立审查文档给出。1 km O 五点初算退出 1、标记 `NINE_RAY_INCOMPLETE`，后续补全四角点并正常汇总通过。初算、补算与汇总分阶段执行，保留原始诊断。Reviewer 独立回放实际物理场和射线记录，未从零重复全部批次。

300 m 汇总生成后删除了未参与计算或返回的 `center_matrices` 临时数组，Reviewer 对更新后的核心测试独立重跑通过。原 AH 生产配置及入口无已跟踪改动。小束实际调用前后，原受控射线 38 个数值字段和配置一致。本轮未提交或推送 Git。

## 6. 文献、协作与后续主线

路线沿用总体计划 R1 的多尺度射线—波动分工、R2 的相位屏／抛物传播背景和 R3 的磁化全波参照。六分量 WKB 投影、九点导数及本轮阈值属于项目推导与受控验证。[Ding et al. 2021](https://doi.org/10.1029/2020RS007239) [Rino and Carrano 2021](https://doi.org/10.1016/j.jastp.2021.105558) [Green et al. 2025](https://doi.org/10.3389/fspas.2025.1521497)

本轮由内部 Worker 实施、Reviewer 独立审查。Planner 服务再次返回 502／PoolTimeout 后，Root 根据已有计划和实测证据滚动推进。ChatGPT 网页协作本轮未调用。

后续优先将三维出射复场输运接入实际 TX 入射供能、背景主路径与 RX 接收，形成单程端到端复响应，再将宽带及慢时变化接入既有时延—Doppler 产品。1 km X 已完成同阶段追加计算、Worker 回放与独立补审，获相同受控范围的 ACCEPT。实际 TX→RX 绝对功率、一般三维完整反射模式和 P-D 产品继续由后续主线闭合。

## 7. 1 km X 追加计算

1 km X 全部 162 束已完成九点补算、正常分支汇总和接收回放。本阶段累计计算 648 束。X 分支保存独立 `summary_x.json`／`manifest_x.json`，标记 `PARTIAL_SELECTED_BRANCHES`，其 `numerical_status` 为 `COMPUTED_PENDING_REVIEW`。默认 1 km canonical 继续对应 O 分支。

| 指标 | 精确内部初值相对差 | 自主前向初值相对差 |
|---|---:|---:|
| 中央 H_total | 1.168e−5 | 1.167e−5 |
| 中央 DeltaH | 1.355e−5 | 9.514e−6 |
| 侧向 H_total | 1.029e−3 | 1.029e−3 |
| 侧向 DeltaH | 3.980e−4 | 4.030e−4 |

四项均使用 5% 相对判据，侧向 DeltaH 参考功率为 3.0390e−8 W。九点与五点的 H 最大差为 6.31e−10，最小 Jacobian 为 0.999880，角点色散壳残差不超过 9.97e−11。Reviewer 独立重建反馈的残差不超过 2.675e−16，恢复的参考接收向量相对差不超过 1.01e−15。

Worker 的 X 独立验证脚本退出 0，固定模板 H 回算差为 0。中心及 (1,0) 谱的边缘真实射线最大相位差为 1.89e−8 rad，仿射落点差为 1.51e−5 m。五点初算的 `NINE_RAY_INCOMPLETE` 退出 1 已由九点补算和正常分支 CLI 退出 0 接续完成。

Reviewer 恢复后完成追加独立审查，决定为 ACCEPT。全部 162 束九点场均独立恢复导数和偏振连接，相位最大差为 1.34e−16 rad，接收 H 独立积分最大差为 1.1124e−16。实际 Ne/B 下抽查 81 个点的色散／本征残差不超过 9.31e−11。X 专门的代表束联合细化按后续扩范围需要补充，当前结论覆盖上述固定模板与背景。

[S4m 细化方案](AH3D-ONEWAY-HYBRID-20261105-S4m-plan.md) [总体计划与参考文献](AH3D-ONEWAY-HYBRID-20261105-plan.md)
