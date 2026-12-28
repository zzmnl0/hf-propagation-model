# 10 MHz 场向等离子体泡的单程反射与散射

[泡体分析](../../word/AH3D_10MHz_单程反射散射_V1.0/泡体自身/AH3D_10MHz_单程反射散射分析.md) · [图解](../../word/AH3D_10MHz_单程反射散射_V1.0/泡体自身/路径上的UVS坐标系与六面散射图解.md) · [离线三维图](../../word/AH3D_10MHz_单程反射散射_V1.0/泡体自身/3D.html) · [研究计划](../../tasks/AH3D-ONEWAY-10MHz-v1.0-plan.md)

本目录的现行研究对象是平滑场向等离子体泡。A 为无泡分层电离层，B 在同一背景中加入场向耗减泡。两组共用发射束、地磁与碰撞模型、接收位置和接收模板。以下命令从内层仓库 `code/` 运行。

## 数据和物理量

- [电子密度与大气网格](../../output2/ray_wave_oneway/mhz10_v1/env/grid_0125.npz)和 [AH3D 路径](../../output2/ray_wave_oneway/mhz10_v1/production/rays/case.json)给出传播环境与几何条件。`links` 保存收发模板及完整射线束传输矩阵，配对计算结果统一写入 [production/bubble](../../output2/ray_wave_oneway/mhz10_v1/production/bubble/)。
- 共用坐标以无泡 AH3D 参考弧长定位。A、B 分别求前向 O 模抛物方程（PE），按同一点、同一相位参考作复场差。六面法向通量随面的位置变化。用冻结泡心参数的等效极化源求全天球方向图和 360° 等效双站 RCS，用实际下行出射场求传播方向、回地点与固定站接收量。
- 距离和大地高以 km 计，横向场坐标以 m 计。复相量使用 $e^{-i\omega t}$，若场数组的磁场部分存为 $\eta_0\mathbf H$，求物理通量时须还原 $\mathbf H$。入口发射功率 1 W。接收模式功率以相同接收模板相干投影计算。
- 收发几何及频点文件可复用。修改背景、入射、频率或几何时，应在独立输出目录中重建相应的参考解和波动解。

## 复算命令

本机使用 Python 的 `pytorch_cpu` 环境及支持 C++17 的 g++。主要 Python 依赖包括 NumPy、SciPy、pyproj、Matplotlib、Plotly 和 FINUFFT。重建经验介质还需要 ppigrf、iri2016 和 pymsis。本机 pymsis 使用算例根下 `env/deps`，FINUFFT 2.5.1 使用 `angular/deps`，也可由当前 Python 环境提供。采用可显示中文的字体。

```powershell
$python = 'C:\Users\12238\.conda\envs\pytorch_cpu\python.exe'
$root = 'output2/ray_wave_oneway/mhz10_v1'
$prod = "$root/production"
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONIOENCODING = 'utf-8'

function Invoke-MHz10Module {
    param([string] $Module)
    & $python -m "ray_wave_oneway.mhz10.$Module" @args
    if ($LASTEXITCODE -ne 0) { throw "Module failed: $Module" }
}
```

### 1　统一介质与背景路径

已有正式网格时，从 `ray_case` 开始。新建介质时，`env` 目录须保留 [IRI 指数](https://irimodel.org/indices/)的 `iri_apf107_current.dat`、`iri_ig_rz_current.dat` 和 [GFZ 指数](https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt)的 `gfz_kp_ap_f107.txt`，并使用配套的 `iri2016_driver.exe` 和 IRI 系数。依次运行 `env_iri`、`environment`、`env_refine` 三个模块。正式网格在 55 至 260 km 高度以 0.125 km 采样。实际参数及有效数据范围见[环境元数据](../../output2/ray_wave_oneway/mhz10_v1/env/grid_0125.json)。

```powershell
Invoke-MHz10Module ray_case --environment "$root/env/grid_0125.npz" --output-dir "$prod/rays" --step-km 0.015625 --integrator native
```

### 2　七频完整射线束与泡区波动解

先生成中心频点发射模板，再对每个频率追踪无泡和含泡的完整射线束。频偏单位为 Hz。`direct` 和 `fullB` 用于核对 A、B 两组参考传输。`bubble_pair` 在共同截面上求两组波动场。

```powershell
foreach ($df in 0,-500,500,-1000,1000,-2000,2000) {
    Invoke-MHz10Module link --df $df --only design direct fullB
}
Invoke-MHz10Module bubble_beams --refine
Invoke-MHz10Module bubble_beams --sweep
Invoke-MHz10Module bubble_pair --df 0 -500 500 -1000 1000 -2000 2000
Invoke-MHz10Module bubble_transfer --sweep
```

正式场位于 `production/bubble/pe`。中央频点存为 `main.npz`，其余六频按频偏分目录，`A_coef` 和 `coef` 分别是 A、B 的系数。纵向采用 6001 个公共截面，间隔 125 m。每个横截面使用 32 × 32 个 Hermite 模态。位置、位置与波数耦合、波数三类二阶项均从同一离散射线束生成元提取，中心一次项由局地色散求导。

### 3　主路径、六面场、方向图与接收端

```powershell
Invoke-MHz10Module bubble_path
Invoke-MHz10Module bubble_faces --pe
Invoke-MHz10Module bubble_exit
Invoke-MHz10Module bubble_rx
Invoke-MHz10Module bubble_backward
Invoke-MHz10Module bubble_radiation
```

`bubble_radiation` 默认以同源 `expanded.npz` 计算冻结泡心介质中的体源方向图，用 `main.npz` 检查截取范围。`bubble_exit` 使用实际下行截面复场，两套结果的原点、坐标和用途不同。 方向谱峰、可到站分量和固定接收模式投影分别保存，避免把一个方向上的角强度当作接收功率。

### 4　图文和离线包

```powershell
foreach ($module in 'bubble_tables','bubble_balance','bubble_connection','bubble_atlas','bubble_view') {
    Invoke-MHz10Module $module
}
Invoke-MHz10Module bubble_release --complete
```

`bubble_tables` 从无泡背景路径生成环境图和吸收分层数据。`bubble_atlas` 输出综合图、PDF 和 A–J 十张分图。已有六面场数据时，使用 `Invoke-MHz10Module bubble_faces --pe --replot` 重绘。已有等效源角谱时，使用 `Invoke-MHz10Module bubble_radiation_fig` 重绘。

`bubble_release --complete` 检查[两篇正文及配图](../../word/AH3D_10MHz_单程反射散射_V1.0/泡体自身/)的相对链接，并逐文件核对[泡体独立压缩包](../../word/AH3D_10MHz_泡体自身.zip)。更换案例时需同步更新正文的数值与解释。

## 数值依据

**数值复核。** [接收量与步长对照](../../output2/ray_wave_oneway/mhz10_v1/production/bubble/transfer/convergence.json)由下列诊断命令生成。固定模态阶数与局部求导间隔后，比较 `test24` 与 `half_sections` 可单独检查纵向步长。另见[代表线、出射谱分量、七频接收投影的独立复算](../../output2/ray_wave_oneway/mhz10_v1/production/bubble/independent/uniform_quadratic_accept.json)。

```powershell
Invoke-MHz10Module bubble_pair --order 18 --jet 15.625 --name test18
Invoke-MHz10Module bubble_pair --order 24 --jet 15.625 --name test24
Invoke-MHz10Module bubble_pair --order 24 --jet 31.25 --name jet31
Invoke-MHz10Module bubble_pair --order 24 --jet 15.625 --stride 2 --name half_sections
Invoke-MHz10Module bubble_pair --order 24 --jet 15.625 --spatial --name spatial
Invoke-MHz10Module bubble_transfer
```
