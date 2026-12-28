# S4y 完整路径参数化散射与时延—Doppler 数值案例

任务：AH3D-ONEWAY-HYBRID-20261105；日期：2026-11-09；分支：`codex/ah-oneway-reflection-scattering`。本记录是 S4y 全路径方案的动态谱补充实施报告。用户澄清后，案例保留展示并明确采用参数化命名。

## 案例定义

在静止的平滑 Chapman 背景上叠加人为设定的高斯电子密度扰动，峰值相对幅度为 5%。三个方向的高斯 **1/e 幅度长度**分别为纵向 200 m、长横向 4000 m、短横向 1200 m；结构沿固定短横轴漂移 60 m/s，观察时长 40 s。密度增量相对于当地参考背景计算；该案例用于展示和检验方法，不对应特定观测事件。

定义在地面源面的 1 W 模拟矢量源和固定 RX 沿用 S4y 完整路径合同。中心频率为 8 MHz，带宽 16 kHz。32×32 频率—慢时采样对应 62.5 μs 时延格距及 0.025 Hz Doppler 格距；主结果使用 Hann 频窗及 Hann 慢时窗，功率保留窗增益。静态宽带取同一组数据的 t=0 切片。

7.992、8.000、8.008 MHz 为分别积分的完整路径锚点，7.996、8.004 MHz 为独立完整路径持出点。其余频率每个慢时均重算实际频率下的局域 Maxwell 散射窗，以本轮 8 MHz 完整路径的入场和固定 RX 接收泛函为局部参考，并使用三个全路径锚点校准频率变化。中间频率不声称分别执行了全路径射线积分。

## 数值结果与控制

五时两持出频点的背景、散射差分与总场最大相对复幅偏差分别为 0.02307%、0.05182%、0.02305%。五个频率—位置样本的 31×40 快窗与完整路径 51×480 或 101×480 参考窗相比，差分复幅最大变化为 0.05434%。8 MHz 的三个位置上，split 窗对照最大差分复幅变化为 0.01729%。

频率 16→32→64、慢时 16→32 的正式 Hann 产品检查通过；细化估计保留了粗轴范围以外的复场能量。组合估计纳入本轮完整路径的源采样及遗漏模态、截面间距、局域窗、split、频率持出及频率／慢时采样等项：

| 复场 L2 有限采样组合估计 | 背景 | 散射差分 | 总场 |
|---|---:|---:|---:|
| 静态 Hann | 0.03714% | 0.20491% | 0.03749% |
| 移动体 Hann×Hann | 0.03714% | 0.21927% | 0.03750% |

这些数值是当前场景的有限采样估计，部分源、截面及窗口指标取自 8 MHz 完整路径控制，不作为未采样频率或慢时间上的严格上界。既定 5% 或低功率绝对误差合同在所记录检查中通过。

专项控制的执行结果：t=0 与原完整路径静态窗一致；零扰动差分接收复幅为 4.19×10⁻¹⁷ W¹ᐟ²；零速度和反向漂移的同一位置比较误差均为 0；源复幅缩放相对误差为 2.64×10⁻¹⁶；联合变换与直接 DFT 的相对误差为 3.30×10⁻¹⁵。语法检查通过。自检状态为**可提交独立审查**，不等于独立 ACCEPT，也不构成观测验证。

## 入口与产物

实现为 [s4y_dynamic.py](../ray_wave_oneway/s4y_dynamic.py)，专项控制为 [_verify_oneway_dynamic_s4y.py](../tests/_verify_oneway_dynamic_s4y.py)。完整路径射线束、相应 8 MHz 控制和已完成的场景基线是这些入口的输入。若需要复现，在 `code/` 下依次执行：

```powershell
python -B -m ray_wave_oneway.s4y_dynamic pilot --workers 4
python -B -m ray_wave_oneway.s4y_dynamic refine --workers 4
python -B -m ray_wave_oneway.s4y_dynamic series --nf 32 --nt 32 --workers 4
python -B -m ray_wave_oneway.s4y_dynamic series --nf 16 --nt 16 --workers 4
python -B -m ray_wave_oneway.s4y_dynamic series --nf 16 --nt 32 --workers 4
python -B -m ray_wave_oneway.s4y_dynamic series --nf 64 --nt 32 --workers 4
python -B -m ray_wave_oneway.s4y_dynamic split --workers 2
python -B -m ray_wave_oneway.s4y_dynamic sampling
python -B -m ray_wave_oneway.s4y_dynamic budget
python -B tests/_verify_oneway_dynamic_s4y.py
```

成果与检查汇总位于 [summary.json](../output2/ray_wave_oneway/s4/s4y_fullpath/dynamic/summary.json)，其中 `scenario` 给出命名、尺度、漂移、非观测事件属性及跨频处理；`static` 和 `dynamic` 给出峰值与组合估计，其他证据文件由 `evidence` 指向。图表分别读取 `static_32_hann.npz` 和 `joint_32_32_hann_hann.npz`。本次补充命名时仅重汇总已有数据，没有重跑传播实验。
