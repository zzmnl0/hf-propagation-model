# S4 独立路线与观测产品实施报告

S4t 已完成实际移动不规则体的 H(f,t)、联合时延—Doppler 与相干 P-D。v1.1 正式 Hann 频窗与两种慢时窗独立 ACCEPT，矩形频窗远旁瓣保留未收敛诊断。60 m/s、40 s 的受控例完成 32×32 主格及 64×32 加密，差分联合 L2 有限采样估计为 4.0221%／3.4156%。下一主线接入共享 NeProvider 的横向非均匀代表场景。[S4t 细案](AH3D-ONEWAY-HYBRID-20261105-S4t-plan.md) [实施报告](AH3D-ONEWAY-HYBRID-20261105-S4t-report.md) [独立审查](AH3D-ONEWAY-HYBRID-20261105-S4t-review.md)

S4s 已在固定等效源、固定 RX 与固定 ECEF 不规则体下形成 16 kHz 静态宽带三响应和功率—时延，受控单 O 近轴、三真实锚点校准合同独立 ACCEPT。七频全链、33 个局部 Maxwell 频点及 16／32 点两窗产品已冻结，差分复脉冲的有限采样组合 L2 估计为 3.25%–3.26%。下一主线为实际慢时间与联合时延—Doppler。[S4s 细案](AH3D-ONEWAY-HYBRID-20261105-S4s-plan.md) [实施报告](AH3D-ONEWAY-HYBRID-20261105-S4s-report.md) [独立审查](AH3D-ONEWAY-HYBRID-20261105-S4s-review.md)

S4r-b 已形成共同地面有限源、球地心 AH O 波反射、实际下行薄窗与固定地面 RX 的单频三响应。最终逐波矢 O 输入及接口预算已冻结，差分复幅组合数值估计为 3.25817%，当前受控单 O 合同独立 ACCEPT。接收功率使用固定有限模板投影定义。[S4r-b 细案](AH3D-ONEWAY-HYBRID-20261105-S4r-b-plan.md) [实施报告](AH3D-ONEWAY-HYBRID-20261105-S4r-b-report.md) [独立审查](AH3D-ONEWAY-HYBRID-20261105-S4r-b-review.md)

S4r-a 自然横截面的球地心 AH 近轴穿焦复场核已获限定范围独立 ACCEPT。该阶段 1 km／1 W 源定义在上行 230.838 km，输出位于下行 200.388 km，沿程功率为 0.996738–1.002399 W，受控 1D O/TE Airy 反射复响应差为 0.340%。S4r-b 在此基础上完成当前受控地面接续。[S4r 细案](AH3D-ONEWAY-HYBRID-20261105-S4r-plan.md) [实施报告](AH3D-ONEWAY-HYBRID-20261105-S4r-report.md) [独立审查](AH3D-ONEWAY-HYBRID-20261105-S4r-review.md)

S4q 同一 8 km／1 W Gaussian 源和指定有限 RX 的受控平面反射散射复响应已独立 ACCEPT。主网格为 150 km／29×29 谱，180 km 宽域参考的差分变化为 0.1796%，本域谱细化为 0.0123%，37 项专项及正常入口通过。背景／总场模板功率约为 0.153947／0.152684 W，保留相干交叉项。球地心 AH 复场与该完整链路宽带产品继续接续。[S4q 细案](AH3D-ONEWAY-HYBRID-20261105-S4q-plan.md) [报告](AH3D-ONEWAY-HYBRID-20261105-S4q-report.md) [独立审查](AH3D-ONEWAY-HYBRID-20261105-S4q-review.md)

S4m 已完成参数化三维无碰撞背景的局部 AH 射线束复场输运，300 m／1 km 的 O/X 共 648 束九点计算均获限定范围独立 ACCEPT。两类初值的全部规定接收比较通过，有限模板 H_total 最大相对差约为 1.03e−3。[S4m 报告](AH3D-ONEWAY-HYBRID-20261105-S4m-report.md) [独立审查](AH3D-ONEWAY-HYBRID-20261105-S4m-review.md)

S4n 地面源至 195／200 km 匹配面首段已完成并独立 ACCEPT。理想等效发射面向上通量归一为 1 W，保存物理 E/H、源波前、公共相位和当地正／反 O/X 基底及系数，71／71 自检与独立回放通过。有限源至共同散射窗口的接续已由 S4o 完成。[S4n 细案](AH3D-ONEWAY-HYBRID-20261105-S4n-plan.md) [报告](AH3D-ONEWAY-HYBRID-20261105-S4n-report.md) [独立审查](AH3D-ONEWAY-HYBRID-20261105-S4n-review.md)

S4l 参数化三维局部接收复场与同面 AH 出射接续已独立 ACCEPT。60 m 局域不规则体窗口及 300 m 实际背景外延得到两个固定有限 E/H 模板的 `H_bg`、`H_total`、`DeltaH` 与相干功率。O/X 共 24 份实际数据支持 88/88 响应比较和 12/12 物理控制，功率闭合最大相对误差为 2.51e−14，直接孔径积分回放最大差为 4.45e−16。实际 AH 参考事件全部穿过指定接收孔径。当前默认完整 12 档命令尚待从零整批复现，已有数据均经实际求解和逐项回放。接续目标为一般三维 AH 复幅、偏振及束面积输运。[S4l 细案](AH3D-ONEWAY-HYBRID-20261105-S4l-plan.md) [实施报告](AH3D-ONEWAY-HYBRID-20261105-S4l-report.md) [独立审查](AH3D-ONEWAY-HYBRID-20261105-S4l-review.md)

S4k 已完成实际参数化三维背景 AH 入射与同面功率归一复 E/H 端口接入，真实背景／总 Ne 分别进入局部全波窗口，形成差分响应和相干功率分解。正常入口 31/31、回放 55/55，相邻 AH 适配器回归 29/29，独立审查决定为限定范围 ACCEPT。5→7 主要共同通道差分复响应误差 O/X 为 3.564%／3.493%，完整角谱复向量误差仍为 6.012%／5.895%。原短尺度失败、弱边带与周期边界近似均保留，S4 总体继续推进出射和接收端接口。[S4k 细案](AH3D-ONEWAY-HYBRID-20261105-S4k-plan.md) [实施报告](AH3D-ONEWAY-HYBRID-20261105-S4k-report.md) [独立审查](AH3D-ONEWAY-HYBRID-20261105-S4k-review.md)

S4j 已完成联合时延—Doppler，主入口 28/28、主回放 16/16、参考入口 9/9、参考回放 19/19，独立审查 ACCEPT。正式 256 实频×40 实际慢时、128 共同频的 7 格参考，四窗 5→7 最坏可报告峰功率相对差 0.00408%。初次 3→5 的 45.39% 弱峰超限保留为粗诊断，新增外缘背景采用合法匹配面并逐块全层 Maxwell 检验。S4 总体范围继续推进。[S4j 报告](AH3D-ONEWAY-HYBRID-20261105-S4j-report.md) [独立审查](AH3D-ONEWAY-HYBRID-20261105-S4j-review.md)

S4i 已完成 256 实频的受控 AH 宽带混合接续，正式／回放分别 29/29、18/18，上段专项 13/13，S4h 回归 20/20，并经独立 Reviewer 接受。完整全角谱反射块差最大 1.546e-3，源归一复脉冲 L2 差最大 5.701e-4，Hann 主峰／首反馈峰为 0.400／0.825 ms。全频分层 AH、局部 Maxwell 转折、11 个 ECEF AH 锚点及下段 WKB 分别记录。弱首回波总功率约 8.2% 的相对差保留为定量边界。[S4i 报告](AH3D-ONEWAY-HYBRID-20261105-S4i-report.md) [独立审查](AH3D-ONEWAY-HYBRID-20261105-S4i-review.md)

S4h 受控分层宽带参考与单程功率—时延已独立 ACCEPT。256 真实频率、128／256 粗细时延周期、5／3 角谱及首反馈回波均有实际证据，正式入口／重放 20/20 通过。[S4h 报告](AH3D-ONEWAY-HYBRID-20261105-S4h-report.md) [S4h 审查](AH3D-ONEWAY-HYBRID-20261105-S4h-review.md)

S4g 移动不规则体单程慢时产品已独立 ACCEPT。正常入口完成 5×5／7×7、固定相干源及有符号谱，19/19 数值检查及独立 DFT／Neumann／实际波窗重建通过，具体证据和范围单独归档。[S4g 报告](AH3D-ONEWAY-HYBRID-20261105-S4g-report.md) [S4g 独立审查](AH3D-ONEWAY-HYBRID-20261105-S4g-review.md)

| 项目 | 内容 |
|---|---|
| Task ID | AH3D-ONEWAY-HYBRID-20261105 |
| 日期 | 2026-11-05 |
| 实施依据 | 总体计划 v1.5，S4 细案 v1.1 |
| 路线分离 | 入口／实现／输出及数值配置隔离独立核验通过 |
| S4a | 独立 ACCEPT，实际 13 频点／9 慢时刻重算，27/27 |
| S4b | 独立 ACCEPT，几何／作用量、有界 Provider 及数值配置隔离，29/29 |
| 总体进度 | S1/S2/S3、S4a/S4b、受控 S4c/S4d/S4e/S4f ACCEPT，续见 [S4f 报告](AH3D-ONEWAY-HYBRID-20261105-S4f-report.md) |

## 1. 路线分离的实际结果

用户要求“与原 AH 区分路线，保证分离”。新科学实现迁入 `ray_wave_oneway/`，其中 `local_wave.py`、`propagation.py` 和 `periodic.py` 对应已经接受的 S1/S2/S3 实现。原来三个实验模块保留薄兼容导出，调用对象与新实现相同。

原 `main.py`、全局 `config.py`、`models/unified_hybrid_pipeline.py` 和 AH 内核在本轮分离中沿用原有实现。新路线的入口为 `python -m ray_wave_oneway`，案例参数位于 `ray_wave_oneway/config.py`，结果位于 `output2/ray_wave_oneway/`。

隔离测试验证旧入口导入时没有加载新包，新包求解前后原配置逐项一致，原磁化 AH 射线的位置、波矢和群时延逐值相同。迁移后的 S1/S2/S3 分别通过 100/35/33 项检查，独立审查接受此隔离包。

S1 已按修复后的默认路径直接重跑。该批 S2/S3 实际通过 Python 加载验证模块、将 `OUT` 指向隔离目录后调用 `main()` 运行。其产物 manifest 中普通脚本命令是当前可复现入口。三个验证器的默认输出随后均改为 `output2/ray_wave_oneway/s4/isolation/{s1,s2,s3}/`。

数值配置隔离后，S2/S3 又以普通脚本命令完整重跑，分别通过 35/35、33/33。新路线的 L2 积分和空间差分参数来自独立配置，正常入口 manifest 保存其实际数值。测试改变原 AH 数值设置时，原 AH 仍读取自己的配置，新路线的模型及实际射线结果保持逐值一致。

历史 `output2/oneway_hybrid_20261105/` 产物保留。共享 Maxwell 张量在 S1 已有可选 `plasma_coefficient` 参数，省略参数时保留原有默认语义，本轮分离未继续修改它。

## 2. S4a 散射观测产品

以已接受的磁化介质、两横向确定性密度结构和固定物理 E/H 收发模板为起点。每个频率重新建立物理介质快照、端口、散射矩阵和 AH 外段。慢时间由不规则体密度平移后重新求解。

案例保存投影后的实际入射功率、固定 RX 功率及其比值。采用 `exp(-i omega t)`，局部群时延为 `d arg(H)/d omega`，物理频移为 `-d arg(H)/dt/(2 pi)`。延迟变换使用负指数，慢时间物理频移变换使用正指数。

独立正常入口已完成 13 个实际频点，其中 9 点覆盖 9.5–10.5 MHz，4 点用于中心频率相位差分。中心频率另完成 9 个慢时间切片的真实密度平移重解，间隔 0.25 s。

| 指标 | 实测 |
|---|---|
| ±1 kHz 差分群时延 | 0.9649101128 μs |
| ±0.5 kHz 差分群时延 | 0.9649101296 μs |
| u 向移动侧带物理频移 | 0.12500049 Hz，理论值 0.125 Hz |
| v 向移动侧带物理频移 | 0.10000009 Hz，理论值 0.100 Hz |
| 相干 RX 总场局部频移 | -0.00242925 Hz |
| 中心频率 RX/Pin | 0.9974901143 |
| 跨频最大功率预算残差 | 约 1.8e-15 W |
| 延迟 DFT 网格间距 | 0.888889 μs |
| 带宽对应时延分辨率 | 约 1 μs |
| 离散延迟无模糊周期 | 8 μs |
| 慢时间频移 DFT 网格间距 | 0.444444 Hz |

主场频移和单个移动侧带频移各有定义，分开保存。散射时延展宽标为 `UNRESOLVED`，小于频移 DFT 网格间距的移动侧带频移由相位导数估计。

`observables.npz` 保存复数 `frequency_H/H0`、`slow_H/H0`，完整 `frequency_S/S0`、`slow_S/S0`，外段相位、源与 RX 系数以及固定物理 E/H 模板。频率数组含 13 个点，慢时间数组含 9 个点，完整窗口矩阵每点为 100×100。源模板投影的实际 `Pin`、`Prx` 和 `Prx/Pin` 逐频记录。

观测验证器通过 27/27 项检查，覆盖解析正延迟与正物理频移、真实平移侧带、完整 S 重放、归一和分辨率。验证器读取现有产物并计算额外解析控制，完整物理解算通过独立入口执行。

配置隔离后已通过独立入口完整重算，Reviewer 对该新批次再次运行验证器，27/27。独立重解一个真实移动时刻与零扰动结构，矩阵误差均为零。完整 S／S0 及物理 E/H 投影重放误差为零。显式延迟／物理频移变换和保存结果的最大差分别约 `4.16e-17`、`8.61e-19`。独立改变原 FD、默认 profile 并删除原 L2 配置后，完整单频结果逐值相同。S4a 已获独立 ACCEPT。

复现命令在 `code/` 下执行。

```powershell
C:\Users\12238\.conda\envs\pytorch_cpu\python.exe -B -m ray_wave_oneway
C:\Users\12238\.conda\envs\pytorch_cpu\python.exe -B tests/_verify_oneway_observables_s4.py
```

结果位于 `output2/ray_wave_oneway/s4/observables/`，包括 `observables.npz`、`summary.json`、`manifest.json` 和 `validation.json`。

## 3. S4b 非均匀 AH 几何与作用量

新增 `ray_wave_oneway/ah_adapter.py`，从实际 ECEF 位置和波矢续接 AH。适配器在独立包装内给原七维状态追加作用量，向原 AH 核心传递七维状态，逐步投影色散壳，并以稠密插值定位指定方向的接收平面穿越。

受控非均匀背景采用 `B=0` 和 `n²(z)=0.8-0.02 z`，其中 `z` 以 km 计，相对法向 45° 入射。射线转向后首次下行回到发射平面。独立积分给出 80 km 横向位移、0.421929 ms 群时延和 14138.973636 rad 作用量。

Worker 首批通过 22/22 项检查。均匀磁化介质与原 AH 末态相差约 `9.2e-13 km`，作用量解析误差约 `3.5e-11 rad`。非均匀反射控制的横向位移、群时延和作用量误差分别约 `1.3e-11 km`、`6.6e-17 s` 和 `2.3e-9 rad`。另完成介质时刻、色散壳输入、步长减半及与原 AH 非均匀路径的核对。

独立审查发现，完整积分步的试探点可能越过目标平面并进入 Provider 域外，使合法接收点求解失败。修复在每个阶段核对 Provider 和差分域，从上一接受状态携带已有群时延与作用量缩步重试。合法目标可命中，域外目标明确失败并保留原因。有界域反例自动重试两次后命中，与小步长参考的群时延、作用量差分别约 `2.4e-18 s`、`1.2e-10 rad`。

数值配置修复后，适配器采用新路线的 `ONEWAY_L2_SETTINGS`，模型显式采用 `ONEWAY_AH_FD_SETTINGS`。在测试进程内改变原 AH 的 L2 数值设置、空间差分步长和默认 profile 后重新建模和追踪，位置、波矢、群时延和作用量数组逐值相同。当前完整回归为 29/29，适配器支持独立 L2，对其他 profile 给出明确错误。

Reviewer 独立重跑最终 29/29，并以实际有界网格 Provider 核对自动缩步、零域外 Ne 查询及域外目标的明确失败。S4b 已获独立 ACCEPT。

该接口交付射线几何、群时延和作用量。非均匀复场接续仍需要反射相位、振幅、偏振输运与实际 RX 场重建。

复现命令在 `code/` 下执行。

```powershell
C:\Users\12238\.conda\envs\pytorch_cpu\python.exe -B tests/_verify_oneway_ah_adapter.py
```

结果位于 `output2/ray_wave_oneway/s4/ah_adapter/metrics.json` 和 `trajectories.npz`。

## 4. 后续主线

S4t v1.1 正式 Hann 产品独立 ACCEPT。接续共享 NeProvider 的横向非均匀代表场景，先做单频固定源／RX 的复场、接收方向和三响应，再根据实际结果推进代表场景与适用域验收。[S4t 独立审查](AH3D-ONEWAY-HYBRID-20261105-S4t-review.md)

总体 S4 的剩余范围继续包括一般非均匀背景、多分支、天线与束功率预算。S5 和双程在单程阶段成果之上推进。

## 5. 执行与检查记录

本轮采用内部 Planner、Worker 和独立 Reviewer 协作。S4a 与 S4b 分文件实施，各自由独立 Reviewer 审查实际产物。

主代理对独立包、对应验证器和兼容导出的 18 个 Python 文件完成 AST 解析检查，通过。`git diff --check` 通过。原 `main.py`、`config.py`、`models/unified_hybrid_pipeline.py`、AH 射线内核和色散文件在当前工作树中没有本任务引入的差异。

## 6. 首次 Git 分支交付范围

| 项目 | 内容 |
|---|---|
| 仓库 | `https://github.com/zzmnl0/hf-propagation-model.git` |
| 分支 | `codex/ah-oneway-reflection-scattering` |
| 分支用途 | AH 单程反射＋散射，独立于原 AH 生产路线 |
| 文件范围 | 独立包、三个兼容导出、共享张量可选参数、六个验证器、相关 Markdown 计划／报告／审查与分支首页 |

分支首页记录两条路线的入口、配置、输出位置及当前受控验收范围。计算结果由独立入口重现，相关原始数据和历史科学档案由本地研究目录维护。
