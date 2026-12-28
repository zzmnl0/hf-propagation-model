# S5a 单程完整路径统一入口实施报告

**最终独立状态：ACCEPT（2026-11-11）。** Reviewer 分别接受 S5a 实施与声明适用域的单程参数化 O 模 v0.1。[独立审查](AH3D-ONEWAY-HYBRID-20261105-S5a-review.md) [S5 冻结合同](AH3D-ONEWAY-HYBRID-20261105-S5-acceptance.md)。下文 `READY_FOR_REVIEW` 保留执行者提交审查时的状态。

任务为 `AH3D-ONEWAY-HYBRID-20261105`，依据总体计划 v1.46 和 [S5a 细案](AH3D-ONEWAY-HYBRID-20261105-S5a-plan.md)。实施依据 v1.0；Root 后续将细案更新至 v1.1，增加由 Root 维护的指定适用域 S5 合同／证据映射，实施范围未变。用户于 2026-11-11 授权定位当前进度并继续实施。当前状态为 **READY_FOR_REVIEW**：三背景实际重算和本阶段自检完成，独立审查由 Reviewer 进行。

## 实施范围与输入

S4y 已对指定参数化三背景的单程 O 模、固定模拟源与接收模态案例形成独立 ACCEPT。S5a 将该案例接入 `python -m ray_wave_oneway`，对三个背景重新计算局部磁化分层 Maxwell 窗与固定 RX 相干积分，新增统一观测量与有效散射损耗分解。

本次保留 S4y 完整介质九射线、有限束、源／接收及扰动几何合同作为显式输入；源面场投影、局部窗口和接收积分重新求解。场景为 8 MHz，`grid=101`、`slices=480`、`source_grid=51`；源采用 1 W 模拟矢量场，RX 为单位功率高斯模态。既有 PHaRLAP 背景中心射线对照及静态／漂移谱作为先前证据链接，本次未重新计算。

改动文件：

- `ray_wave_oneway/__main__.py`：增加 `fullpath-oneway` 入口，原入口分支保留。
- `ray_wave_oneway/s4y_fullpath.py`：`run_case` 增加可选独立结果目录，默认目录保持原有行为；物理计算公式未改。
- `ray_wave_oneway/s5a_suite.py`：三背景运行、原生数据读取、传播量推导、相干功率和固定端口有效损耗分解；默认新算，显式 `--reuse-results` 标记原生产物复用。
- `tests/_verify_oneway_suite_s5a.py`：复场相干、符号、源功率归一、异常输入、单背景复用及实际三背景结果核验。
- `README.md`：记录新入口、输出和物理范围。

新输出位于 `output2/ray_wave_oneway/s5/s5a_fullpath/`，每背景有新的 JSON／NPZ，另有 `summary.json`、`observables.csv`、`results.md` 和 `execution.log`。`summary.json` 的 `format` 为 `ah3d-oneway-fixed-rx-v1`。按用户此前的路线隔离要求，未改变原 AH 配置和默认入口，也未修改 S4y 原生产物。

## 三背景新算结果

| 背景 | 群时延 ms | 几何路长 km | 反射顶高 km | 总接收功率 W | 背景损耗 dB | 有效散射损耗 dB | 总损耗 dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| smooth | 2.127199296 | 583.4281235 | 269.4444394 | 1.572971240e-1 | 8.027607672 | 0.005184507 | 8.032792179 |
| tid01 | 2.132382193 | 584.5671690 | 269.6918362 | 1.168874108e-1 | 9.317328806 | 0.004993809 | 9.322322615 |
| tid05 | 2.154931521 | 589.5359502 | 270.7011568 | 1.154733560e-5 | 49.374263348 | 0.000918773 | 49.375182121 |

三例 `L_total - L_bg - L_sc,eff` 的绝对值最大为 `1.70e-15 dB`。`L_sc,eff` 为同一模拟源、固定 RX 的相干总功率与背景功率比所定义的有效项，包含交叉干涉和接收耦合，允许出现负值。

TID 5% 背景的相对功率调制为 −0.0211533%，继承的有限采样组合估计为 0.0346081 个百分点。统一结果标记该案例调制方向未由此数值估计分辨；以上有效损耗数字用于显示代数预算，不能据其符号宣称该案例的物理增益或损耗方向。原有有限采样估计不是连续误差严格上界。

## 执行与验证

运行命令（工作目录为 `code/`）：

```powershell
& 'C:\Users\12238\.conda\envs\pytorch_cpu\python.exe' -B -u -m ray_wave_oneway --case fullpath-oneway --background all --output-dir output2/ray_wave_oneway/s5/s5a_fullpath
& 'C:\Users\12238\.conda\envs\pytorch_cpu\python.exe' -B tests/_verify_oneway_suite_s5a.py --fresh
& 'C:\Users\12238\.conda\envs\pytorch_cpu\python.exe' -B tests/_verify_oneway_route_isolation.py
```

- 正常入口 fresh 三背景：**PASS，退出码 0**。每例局部窗口求解耗时分别约 93.56、97.27、96.00 s，日志包括完成标记及结果目录。
- 与 S4y 相同设置的既有结果逐项比较：三个背景 `H_bg`、`delta_H`、`H_total` 的最大绝对差为 `6.21e-17 W^1/2`。各自 JSON 与 NPZ 的复场、总场恒等式及功率分项在合同容差内一致。
- `tests/_verify_oneway_suite_s5a.py --fresh`：**PASS，退出码 0**。覆盖已知复场功率与损耗基准、零扰动、交叉项相位变化、公共源缩放、无效参数、单背景显式复用、S4y 目录保护、三背景 fresh 产品与损耗闭合。
- `tests/_verify_oneway_route_isolation.py`：**PASS，退出码 0**。
- 本阶段 Python 模块和测试的 `compileall`：**PASS，退出码 0**。本次 Root 另复跑 S4y 复场重建与源一致性检查，通过。

`format` 字段应 Root 的接口冻结需求在计算已启动后加入源码。进程原已加载不含该字段的模块，三背景数值计算结束后对本次 `summary.json` 执行一次显式元数据后处理：在原字典前加入 `{"format": "ah3d-oneway-fixed-rx-v1"}` 并写回；原数值字段、fresh 状态和新算 NPZ 不变。该操作写入 `execution.log` 的 `S5A_METADATA_POSTPROCESS` 行，之后 `--fresh` 产品核验通过。以后正常入口直接输出相同格式标识，无需该后处理。

独立审查指出 CSV 总复响应列缺少单位。已将生成器的 `H_total_real`／`H_total_imag` 表头更正为 `H_total_sqrtW_real`／`H_total_sqrtW_imag`，并对现有 fresh CSV 实施表头后处理：仅替换首行两处列名，数据行逐字节保持不变；操作记录为 `execution.log` 的 `S5A_CSV_POSTPROCESS` 行。复跑 `tests/_verify_oneway_suite_s5a.py --fresh` 通过，检查新旧表头、各背景 CSV 总复响应与 JSON 数值完全一致。`summary.json` 的 fresh 状态及原生 NPZ 未更改。README 同时明确 `group_delay_ms` 为完整 AH 中心射线的 `path_group_time_s[-1]`，而总接收复响应相位斜率时延需由频率响应另算。

## 工作区与后续范围

执行时分支为 `codex/ah-oneway-reflection-scattering`，起始和结束时 HEAD 均为 `97d2708`。工作区原有大量未提交的前期科研材料，本阶段保留；未进行提交、推送或清理。`README.md` 和 `__main__.py` 在执行前已有修改，本次在现有内容上追加入口和说明。

当前结果对应指定参数化背景、单 O 模主支和固定模拟端口。实际天线标定、观测验证、一般 O/X 模转换和双程扩展不是本阶段已完成成果。指定范围的单程 v0.1 验收结论由 Reviewer 结合 Root 维护的合同和证据映射独立确定。
