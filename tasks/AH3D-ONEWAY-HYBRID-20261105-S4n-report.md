# S4n 物理 TX 源与匹配面实施报告

| 项目 | 记录 |
|---|---|
| Task ID | AH3D-ONEWAY-HYBRID-20261105 |
| 日期 | 2026-11-07 |
| 依据 | S4n 细案 v1.0，用户继续推进下一步的授权 |
| 状态 | 已实施并冻结，正常 CLI 退出 0，专项验证 71／71，限定范围独立 ACCEPT |
| 范围 | 10 MHz 理想地面等效发射面至 195／200 km 公共 ECEF 匹配面的受控单频首段 |

## 1. 已实现内容

新增 TE 矢量 Gaussian 角谱源。发射功率由地面等效切平面的实际 SI Poynting 积分归一。默认向上通量为 1 W，Gaussian 包络半径为 5 km，发射仰角为 85°，地面坐标为赤道 0° 经度的北向链路。该功率合同对应理想等效发射面向上通量。

FFT 计算显式解调短波载波，在跟随中心射线平移的 40 km 横向胞内传播复包络。默认 256×256 网格，每个角谱分量满足真空色散、横向性和 E/H 关系。发射面为地面局地切平面，195／200 km 面沿固定 up 方向平移。实际 Ne/B 均通过真实 ECEF 点采样。

源场输出保存 ECEF 复 E/H、Poynting 通量、公共参考相位、载波切向波数、Ev 包络相位、有效掩膜及谱微分波前 Hessian。曲率取自物理 Ev，相位参考与模态本征矢规范分别记录。

匹配面逐点保存完整正／反 O/X 与真空端口的 E/H/k 基底和复系数。四态分解重构实际切向 E/H。局地边界求解另使用真空前向投影，将有限波束相对于单平面波的投影余量单独记录。接口使用当地切向波矢近似，后续仍需对完整有限束入射进行 AH 接续。

## 2. 实测结果

| 指标 | 195 km | 200 km |
|---|---:|---:|
| 完整 40 km 计算胞 Poynting 积分 | 1.000000 W | 1.000000 W |
| ±10 km，17×17 匹配区截获功率 | 0.99982294 W | 0.99982254 W |
| 同区 129 点积分对照 | 0.99986619 W | 0.99986587 W |
| 最大真空前向投影余量 | 约 2.357e−4 | 约 2.356e−4 |
| O/X 最小法向波数间隙 | 9.328e−9 rad/m | 1.082e−7 rad/m |
| 5×5 横向采样的最大背景相位差 | 1.2486e−4 rad | 1.7159e−3 rad |
| 0.25／0.5 km 路径步长的相位估计变化 | 约 0.474% | 约 0.339% |

四态最大重构相对误差不超过 4.65e−16。真空角谱的色散、横向性和 Maxwell E/H 残差分别约为 4.44e−16、1.25e−19、1.26e−16。所选离散谱的倏逝分量去除比例为 0。

同为 40 km 计算胞，128／256 网格的复 E/H 最大相对差为 4.032e−9，Hessian 最大绝对差为 8.33e−13 rad/m²。40 km／128 与 80 km／256 保持相同 312.5 m 空间步长，复 E/H 最大相对差为 7.912e−8，Hessian 差为 6.88e−14 rad/m²。前者检查空间采样及谱截止，后者检查周期胞大小和谱间距。

背景相位差沿中心与横向直线路径，在实际参数化平滑 Ne/B 下积分 O/X 的 `n − 1`，保存 3×3／5×5 横向点和 1／0.5／0.25 km 路径步长结果。该数值描述有限采样下的真空近似偏差。匹配面复场本身由真空角谱计算。

Pt 放大 1000 倍的场幅／功率缩放、零 Ne 匹配、SI 通量、谱和空间有限差分相位／曲率检查均由专项验证覆盖。Root 从冻结的 ECEF E/H 独立重算 0／195／200 km 面的 `0.5 Re(E × H*)`，积分得到 1.000000 W，与保存通量逐点差为 0。

## 3. 源码与正常入口

新增 `ray_wave_oneway/ground_source.py`、`ground_source_config.py` 和 `tests/_verify_oneway_ground_source_s4n.py`，独立 CLI 增加案例分发。

```powershell
python -B -m ray_wave_oneway --case ground-source
python tests/_verify_oneway_ground_source_s4n.py
```

实际 Python 为 `C:\Users\12238\.conda\envs\pytorch_cpu\python.exe`。两条正常命令均退出 0，专项验证为 71／71 PASS。Root 对本阶段源码、配置、CLI 与验证器的 AST 检查通过。

输出位于 `output2/ray_wave_oneway/s4/ground_source/`，包括 `plane_000km.npz`、`plane_195km.npz`、`plane_200km.npz`、`matching_195km.npz`、`matching_200km.npz`、`phase_samples.npz`、`summary.json` 和 `validation.json`。

## 4. 协作与接续

Planner 服务返回 502／PoolTimeout 后，Root 依据总体计划与代码证据滚动细化。Worker 完成实施和专项自检。独立 Reviewer 在一次用量错误后恢复，完成只读 71／71 回放及独立场、基底、通量、相位核验，给出限定范围 ACCEPT。本轮 ChatGPT 网页协作未调用。[独立审查](AH3D-ONEWAY-HYBRID-20261105-S4n-review.md)

下一段以保存的物理 E/H 及当地四态分解作为源合同，记录前向截取后的复场与通量余量。有限源初始相位和 Hessian 一致接入 AH 入射束，投影至共同物理窗口，复用局部全波及 S4m 出射链。局地突变边界透射系数单列接口诊断。现阶段功率和复场合同止于匹配面，实际 TX→窗口→RX 供能、完整反射和 P-D 产品继续接续。[S4n 细化方案](AH3D-ONEWAY-HYBRID-20261105-S4n-plan.md)

多尺度路线与参考文献延续总体计划。当前源面、匹配面和数值检查为本项目的实施选择。[总体计划与文献](AH3D-ONEWAY-HYBRID-20261105-plan.md) [Ding et al. 2021](https://doi.org/10.1029/2020RS007239) [Rino and Carrano 2021](https://doi.org/10.1016/j.jastp.2021.105558) [Green et al. 2025](https://doi.org/10.3389/fspas.2025.1521497)
