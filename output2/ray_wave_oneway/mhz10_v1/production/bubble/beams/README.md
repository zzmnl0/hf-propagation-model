# 10 MHz 泡体对照的公共截面复场

A 为分层背景，B 在同一背景中加入场向电子密度耗减泡。两组共用 1 W、仰角 25°、方位 0° 的 O 模发射束和固定 RX。每组计算一条中心线和八条邻线，采用同一碰撞模型与 15.625 m 的射线最大步长。

中心及邻线分别与 A 射线法截面相交。截面平面的 $u$ 方向从 A 上行至 230 km 的位置出发，沿切向平行输运。$v=\hat{\mathbf s}\times\hat{\mathbf u}$。截面的物理位置和坐标系在两组间共用。在每一截面，八条邻线给出从 TX 平面到该面的正则传播矩阵和碰撞损耗梯度。用其二次 Hamiltonian 的高斯解析解输运束宽、波前曲率和 Gouy 相位，沿各自中心线累计作用量与吸收。偏振相位平行输运并锁定到同一发射模板。

## 文件与采样

| 文件 | 内容 |
|---|---|
| main.npz | A 射线弧长 300–1050 km，6001 个公共截面 |
| expanded.npz | 扩展到 190–1125 km，7481 个公共截面，用于检验源积分的截断敏感性 |
| tail_A_1050.npz、tail_B_1050.npz | 从同一 1050 km 截面起算的独立 AH3D 后段，可将任意出射近轴复场投影到固定 RX |
| tail_A_925.npz、tail_B_925.npz、tail_A_975.npz、tail_B_975.npz | 后段接续位置的对照 |
| validation.json、convergence.json、field_audit.json | 固定 RX 复传函、步长和邻线偏移细化、几何与功率归一核对 |
| df±n/ | 非中心频的同坐标截面场、1050 km 后段和各频端口核对，n 以 Hz 计 |
| sweep_validation.json | 七频共同截面与端口核对，含高斯参照的固定 RX 相位斜率 |

数组 origin_km 和 basis 给出 ECEF 截面原点和逐行存放的 $u,v,s$ 单位基矢。加前缀 A_ 或 B_ 的 ray_km、ray_s_km、k_rad_m、group、action_rad、absorption_dB、time_s 给出各自中心线交点及其物理量。matrix 在正则单位 $(\mathrm m,\mathrm m,\mathrm{rad/m},\mathrm{rad/m})$ 下把 TX 截面的微扰映射到对应公共截面。symplectic_defect 和 relative_matrix_correction 分别保留投影前的辛缺陷与平衡坐标中的相对修正量。

令 $\mathbf x=(u,v)^T-\mathbf q$，其中 $(u,v)$ 和高斯束中心 $\mathbf q$ 均以 m 计。采样函数 sample_scalar 返回

$$
\psi(u,v)=a\exp\left[i\left(\mathbf p^T\mathbf x+\tfrac12\mathbf x^T Z\mathbf x\right)\right].
$$

$\mathbf q,\mathbf p,Z,a$ 依次由 center_m、tangent_rad_m、curvature_rad_m2、amplitude_sqrtW_m 提供。$a$ 含沿程作用量和 Gouy 相位。用于纵向插值时可先取 $a\exp(-i\,\mathrm{action\_rad})$，恢复相位时再乘回作用量因子。pol 是沿各自射线平行输运的 ECEF 六分量 $(\mathbf E,\eta_0\mathbf H)$。sample_field 用该偏振场的法向通量归一，保证 $\iint S_s\,du\,dv=\iint|\psi|^2 du\,dv$。调用时可同时移除同一个横向载波，便于在公共平面上比较复场。

## 数值对照

在 10 MHz 中心频率，A、B 的直达复传函与各自全程高斯射线束输运结果分别相差 $1.22\times10^{-5}$、$7.93\times10^{-6}\ \mathrm{W^{1/2}}$。从 1050 km 公共截面用独立后段束矩阵接续，两组复传函与本次直达解分别相差 $9.10\times10^{-6}$、$1.12\times10^{-5}\ \mathrm{W^{1/2}}$。925、975、1050 km 三个截面中的最大差为 $2.60\times10^{-4}\ \mathrm{W^{1/2}}$，发生在 B 的 975 km 截面。

将射线最大步长减半至 7.8125 m，邻线位置和波矢偏移各减半，A、B 的中心射线交点最大差分别为 0.929 mm、0.238 mm，作用量最大差分别为 $8.58\times10^{-5}$、$2.08\times10^{-5}$ rad。按 3.125 km 间距对截面原点复场抽检，两组最大相对差分别为 0.0340% 和 0.1443%。在两组共 18 个截面上对采样复场作独立通量积分，与解析功率的相对误差均小于 $9\times10^{-15}$。

在 code/ 下用科研 Python 运行 `python -m ray_wave_oneway.mhz10.bubble_beams --refine` 可重算截面数据、后段输运矩阵和细化对照。该数据描述近轴 O 模二次传播，可用作整泡波动求解的入射基准、接收端口和参考场。宽角或反向辐射需要相应的传播或辐射计算。

运行 `python -m ray_wave_oneway.mhz10.bubble_beams --sweep` 可对 −2000、−1000、−500、500、1000 和 2000 Hz 频偏重算。各频率共用 main.npz 的全部 6001 个截面以及原收发站和端口基。复高斯束初值与固定接收模板按现有 source_rx 取相应频率，射线仍以 15.625 m 为最大积分步长。
