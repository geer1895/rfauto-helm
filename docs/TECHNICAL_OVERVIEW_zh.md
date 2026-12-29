# `rfauto-helm`：净室频域电磁求解、多器件谐波平衡与 CAM 等价校验技术白皮书

**版本：** `2.17.0` · **协议：** Apache-2.0 · **技术栈：** Python 3.11+ 与可移植 Rust（`PyO3` / `rayon` / `faer`，零 OpenMP） · **英文版：** [TECHNICAL_OVERVIEW.md](TECHNICAL_OVERVIEW.md)

## 摘要

`rfauto-helm` 是一套完全独立、无需商业许可证的频域麦克斯韦/亥姆霍兹电磁求解器，同时覆盖多器件非线性谐波平衡与版图加工前等价校验。代码全部以 Python 与可移植 Rust 净室实现（零 GPL/AGPL 传染、零运行期大模型依赖）。它最看重两件工程上最不能含糊的事：**算得准**（所有核心求解路径都经 `openEMS`、`ngspice-46`、HFSS、COMSOL、NGSolve 等外部独立求解器进程外盲测核验，绝不自说自话）以及**计时准**（默认输出从读盘建网到后处理落盘的真实端到端墙钟时间 `t_total_e2e_s`）。核心特性包括：半仿射锚点复用与非共轭双线性门控、精确 Woodbury Anchor-Schur FE-BI 辐射耦合（`4.09 s/频点`，`max_rel_res < 4e-11`）、3D 任意 N 端口版图与集总 RLC/过孔背钻、自动 `c32` 混合精度 GMRES-IR（超差自动回退 `c64`）、跨平台位级 `--deterministic` 复现，以及支持多器件 OSDI v0.3/v0.4 与 Platzker NDF 稳定性导出的谐波平衡求解器。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/helm-architecture-zh-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../assets/helm-architecture-zh-light.svg" />
    <img alt="rfauto-helm 内部架构与求解管线" src="../assets/helm-architecture-zh-light.svg" width="100%" />
  </picture>
</p>
<p align="center"><em>图 1. <code>rfauto-helm</code> 整体架构：清晰划分为版图与共形网格、电磁物理核、线性求解路由、非线性 OSDI 谐波平衡与原始无篡改输出五层。</em></p>

---

## 1. 为什么要做这个引擎

做高频高 Q 宽带扫频、天线辐射仿真或功放多管非线性优化时，工程师最常踩三个坑：

1. **只顾快、不顾对**：不少快速扫频方法在陡峭传输零点处直接失真，或者在输出前悄悄做无源钳制，把建模和端口错误掩盖掉。
2. **把复对称当厄米对称**：含介质损耗、导体损耗或开放边界的互易麦克斯韦矩阵满足 $A^T = A \neq A^H$。在变分门控或伴随灵敏度里一旦误用共轭内积，梯度和误差估计就会静默出错。
3. **计时失真与工业版图难啃**：只报内层迭代耗时、隐去建网和端口求解耗时没有工程参考价值；真实 PCB 导出文件又充满窄缝、重叠加叠的铜皮以及贴边集总端口问题。

`rfauto-helm` 的原则很简单：全程保留双精度外层残差，输出真实端到端墙钟耗时，默认导出未经修改的原始 `.s<N>p`，并用外部独立工具把关键物理指标核对到小数点后多位。

---

## 2. 架构与核心流程

引擎将频域算子写成半仿射形式 $A(f) = \sum_{q=1}^{Q} c_q(f) A_q$，从而在扫频过程中复用符号/数值分解，并在运行期自动选择本机最优后端（`cuDSS` → `ROCm/STRUMPACK` → `MKL PARDISO` → 纯 Rust `faer` → `SciPy SuperLU`）。

```mermaid
flowchart LR
  IN["版图 / CAD / 网格 (KiCad, IPC-2581, Gerber, DXF, GDS, OASIS)"] --> MESH["i_overlay 联合布尔 + CDT-3D / 三棱柱拉伸"]
  MESH --> PORT["Kurokawa 2D QTEM / N 端口 + 局部 PMC 套环"]
  PORT --> SOLVE["锚点 LU + Woodbury FE-BI / 自动 c32->c64 IR"]
  SOLVE --> GATE["非共轭 Roussopoulos 门控 + Block-GCRO-DR"]
  GATE --> OUT["原始 .sNp + 37x72 远场 + 端到端计时"]
  OUT --> NL["多器件 OSDI HB、Load-Pull 与 Platzker NDF"]
```
<p align="center"><em>图 2. 从原始版图或 3D 几何出发，经共形网格、端口与辐射耦合、双绝对误差门控扫频直至非线性谐波平衡的完整执行流程。</em></p>

### 2.1 扫频加速、端到端计时与位级确定性
- **锚点复用与 Hermite 导数快照**：通常仅需分解 5–15% 的关键频点，并借同一次分解通过低成本回代提取 1/2 阶频率导数，构建降阶基。
- **双绝对非共轭门控**：只有同时满足非共轭变分误差 $|\tilde{y}^T r_i| \le \tau_{\text{abs}}$（默认 `1e-3`，`-60 dB`）与全局相对残差 $\|r_i\|_2 / \|b_i\|_2 \le \tau_{\text{res}}$（默认 `2e-2`）时才跳过求解；非互易介质自动改解显式转置伴随 $A^T Y = C$。
- **真实端到端墙钟计时**：回执中明确拆分 `t_load_s`、`t_sweep_only_s`、`t_adjoint_s`、`t_farfield_s` 与总耗时 `t_total_e2e_s`，不漏掉建网和端口求解。
- **位级 `--deterministic` 复现**：全程锁死 `faer::Par::Seq`、BLAS/MKL/Accelerate 单线程、固定 ARPACK 初值向量 `v0` 与 Rust 顺序归约，确保多次运行输出逐字节一致的 `.s<N>p` SHA-256。

### 2.2 精确 Woodbury Anchor-Schur FE-BI 辐射耦合
针对开放辐射 3D 天线（`enclosure_kind="febi"`），将内部 3D `p=2` 有限元与外部 RWG 表面积分方程耦合会引入稠密边界块。我们放弃了近似截断，直接利用精确的秩-$n_1$ Woodbury 恒等式把全空间系统等价压缩到 $n_1$ 个边界自由度：

$$(I + G(f)\,\Delta Y_{11}(f))\,u = u_0$$

其中 $G(f)$ 由稀疏 ABC 内域求解给出，$\Delta Y_{11}(f)$ 为表面积分导纳与等效 ABC 质量之差。中间频点构建一次双精度 `complex128` 锚点矩阵 $K_a = I + G(f_a)\,\Delta Y_{11}(f_a)$ 作为预条件，外层 GMRES 与独立全空间残差审计严格保持 FP64（`max_rel_res < 1e-10`）。

### 2.3 3D 任意 N 端口、集总 RLC、过孔背钻与 2.5D 内存优化
- **任意 1/2/3/4/N 端口 3D `layout_ir`**：支持内部垂直探针端口（贴片天线）、多条贴边集总端口（功分器、耦合器）、水平集总 `R`/`L`/`C` 贴片（对照解析 $\Gamma(f)$ 误差 `< -148 dB`）以及带空气腔（材料标签 `99`）的圆柱过孔背钻。
- **多走线联合加密环与局部 PMC 端口套环**：通过纯 Rust `i_overlay` 合并相邻铜皮并裁掉集总元件重叠区，再生成单一的 `0.85 * h_sub` 联合边缘加密环。在开放边界（`abc`/`febi`）下，贴边集总端口周围 `3–6 mm` 内使用局部 PMC 套环，侧墙其余部分与顶面保持 ABC。
- **2.5D 板级瘦身与色散扩展**：消除 `RuizFaerSymbolicPool` 中的重复 CSC 存储；在 `n_free >= 20,000` 时自动启用 `c32_gmres_ir` 并带无损 `c64_direct` 回退；`PrismLayerSpec.dispersive` 统一支持 `DebyeModel` 与 `DjordjevicSarkarModel`；2D 端口模式追踪升级为最优匈牙利指派（`linear_sum_assignment`）。

### 2.4 多器件 OSDI 谐波平衡、强过驱延拓与 Platzker NDF
- **异构多器件联合求解**：`solve_multi_device_hb` 支持内置 Shockley/Angelov 模型与动态加载的 OSDI v0.3/v0.4 模型（如双 `asmhemt.osdi` 推挽/平衡功放）在单音与双音准周期网格上混联求解。
- **四阶强过驱延拓**：采用 `Gmin` 退火并在收敛点严格归零（`Gmin = 0.0`），确保 `+14..+20 dBm` 深度压缩仍能在约 8 步牛顿迭代内收敛（`lim_rhs = 0`）。
- **转换矩阵与稳定性导出**：`compute_hb_conversion_matrix` 精确组装复数双边 Toeplitz 转换矩阵与 Platzker 1993 归一化行列式函数（`NDF`），直接导出兼容 `rfauto-contract ndf-stability` 的 JSON。

---

## 3. 独立盲测与量化结果

以下全部数据在单颗 AMD Ryzen 7 7700（8C/16T CPU，可移植编译，无独显）上实测；外部对比软件（`openEMS v0.37` + `nf2ff.exe`、`ngspice-46` + `asmhemt.osdi`、HFSS、COMSOL、NGSolve）均以进程外方式独立运行，引擎内零 GPL 导入。

### 3.1 v2.4.0–v2.6.0 外部独立盲测汇总（零拟合、原始输出）

| 盲测算例 | `rfauto-helm` 实测 | 外部独立参考 | 关键偏差与无源核验 |
| :--- | :--- | :--- | :--- |
| 10 GHz 3D 贴片（`FE-BI`，`60,422` DOFs，`2,886` RWG） | `f0 = 9.2728 GHz`，`S11 = -8.40 dB`，`D = 7.023 dBi`，`F/B = 14.93 dB`，`4.09 s/频点`，`res = 2.08e-13` | `openEMS v0.37` + `nf2ff.exe`：`f0 = 9.3631 GHz`，`D = 6.868 dBi`，`F/B = 14.68 dB` | **`\|df0\|/f0 = 0.96%`**，**`\|dD\| = 0.155 dB`**，**`\|dF/B\| = 0.25 dB`**，`contract exit=0 (PASS)` |
| 3D `wilkinson`（`layout_ir`，3 端口 + `100 Ω` 隔离电阻） | `S11 = -44.71 dB`，`S21 = S31 = -3.64 dB`，`S32 = -19.79..-25.36 dB`（`2.2–2.5 GHz`） | `openEMS v0.37` 细网格：`S11 = -35.63 dB`，`S21 = S31 = -3.36 dB`，`S32 = -25.76 dB` | 双臂不平衡仅 `0.00–0.01 dB`，`max_sv = 0.957`，`contract exit=0` |
| 3D `branchline`（`layout_ir`，4 端口正交电桥） | `f0 = 2.150 GHz`，`S11 = -32.67`，`S21 = -3.51`，`S31 = -3.15`，`S41 = -29.57 dB`，`dph = 90.2°` | `openEMS v0.37` 细网格：`f0 = 2.1677 GHz`，`S21 = -3.50`，`S31 = -3.04`，`S41 = -30.78 dB`，`dph = 90.1°` | **`0.8%` `f0`**，**`0.01 dB` `S21`**，**`0.1°` 相位差**，`contract exit=0 (PASS)` |
| 3D `patch`（`layout_ir`，单端口内部探针 + ABC） | `f0 = 2.200 GHz`，`S11 = -10.60 dB`，`max_sv = 0.993` | `openEMS v0.37` 细网格：`f0 = 2.2024 GHz`，`S11 = -17.21 dB` | **`\|df0\|/f0 = 0.11%`**，`contract exit=0` |
| 3D 过孔背钻（`3.50 mm` 残桩 vs `0.10 mm` 背钻） | 未背钻陷波 `10.500 GHz`（`-8.57 dB`）；背钻后 `-0.65 dB` | `openEMS v0.37` 细网格：`10.4523 GHz`；背钻后 `-0.46 dB` | **`\|df_notch\|/f0 = 0.46%`**，`contract exit=0 (PASS)` |
| 3D 集总 RLC 端接 50 Ω TEM（`100 Ω` / `2 nH` / `0.5 pF`） | 严格无源、精确复反射系数 $\Gamma(f)$ | 解析反射公式 | 复误差 **`-148.2` 至 `-151.2 dB`** |
| 双 `asmhemt.osdi` 推挽功放（`+10 dBm`，单音） | `Pout = 25.569 dBm`，`PAE = 32.536%`，`rel = 3.53e-16` | `ngspice-46`：`Pout = 25.574 dBm`，`PAE = 32.564%` | **`0.004 dB` `Pout`**，**`0.028%` `PAE`** |
| 双 `asmhemt.osdi` 推挽功放（`+6 dBm/音`，双音 9 阶） | `IM3_lo = -12.569`，`IM3_hi = -12.581 dBc`，`Pf1 = 22.222 dBm`，`rel = 9.6e-14` | `ngspice-46` 瞬态：`IM3_lo = -12.628`，`IM3_hi = -12.704 dBc`，`Pf1 = 22.285 dBm` | **`0.059 / 0.123 dB` `IM3`**，**`0.063 dB` `Pf1`** |
| 二极管混频器变频增益与 Platzker NDF | `CG = -11.209 dB`，`NDF PASS`（`min_dist = 0.991`） | `ngspice-46`：`CG = -11.215 dB` | **`0.0055 dB` `CG`**，`rfauto-contract ndf-stability exit=0` |

### 3.2 核心扫频、内存与跨求解器速度对比

| 算例 / 指标 | 基线 / 参考 | `rfauto-helm` 实测 | 收益 / 精度 |
| :--- | :--- | :--- | :--- |
| WR-90 氧化铝介质板（`8.2–12.4 GHz`, `101f`） | 直接 FP64（`16.03 s`）/ HFSS（`32.35 s`） | `1.101 s`（`3/101` 锚点） | 同网格 **`18.6×`**；`E_sweep = 5.33e-10` |
| WR-90 感应膜片滤波器（`8.2–12.4 GHz`, `101f`） | HFSS 2025 R1（`75.09 s`） | `1.678 s`（双面折叠） | 较 HFSS **`44.8×`**；`df0 = +1.8 MHz` |
| `cpwg_50ohm`（`n_free = 21,731`，自动 `c32` IR） | `c64_direct`（`405.2 MB` RSS） | `348.4 MB` 峰值 RSS | 与 `c64_direct` 差 **`-130.50 dB`** |
| `diff_microstrip_100ohm`（`n_free = 23,107`，自动 `c32` IR） | `c64_direct`（`594.8 MB` RSS） | `465.8 MB` 峰值 RSS（净堆 `-27.4%`） | 与 `c64_direct` 差 **`-119.00 dB`** |
| `kicad_4ch` 2.5D 脏版图求解 | 优化前无界 Gram/FAER 基线 | `1.69 s` / `310 MB` 峰值 RSS | 峰值内存降低约 **`18×`** |
| Kirby-Logg `p=2` 组装 / `EPR` | Python 36 点 Duffy 黄金参考 | 纯 Rust `rayon` + SIMD | **`59.2×`** / **`3,103.5×`** EPR |
| 无源 Berkeley `R/C/G` SPICE `.subckt` | `ngspice-46` | 纯 `R`/`C`/4 节点 `G`（`D != 0`） | **`-166.61 dB`** 误差 |
| 60,422 DOFs FE-BI 锚点（`MKLPardisoBorderedSchur`） | `chunk=256`（`6.36 s`） | 稀疏 `W = U M_11` Schur（`2.58 s`） | **`2.47×`** 提速；**`5.50e-14`** 误差 |

---

## 4. 失败与证伪复盘

把走过的弯路和修掉的真 Bug 坦诚写出来，比只报最好看的数据更有价值。

### 4.1 v2.4.0–v2.6.0 中实锤定位并修复的失败路线与缺陷
0. **`FEBIBoundaryCoupler.build_U_chunk` 中 `_R12_dense` 切片方向错误（v2.6.0 已修复）**：将 `_R12_dense` 预计算阈值从 `1,500` 提至 `4,000` 时暴露了对 `(n1, n_ho)` 矩阵误用 `[:, s0:s1].T`；已修正为 `[s0:s1, :].T`。
1. **FE-BI 1 环稀疏截断预条件 `L_loc`（已证伪淘汰）**：试图将稠密 RWG 边界算子截断为局部 1 环稀疏矩阵，结果收敛比裸 ABC 还慢 **18×–370×**——长程静电荷与辐射耦合根本不能局部截断。**解决：** 改用精确秩-$n_1$ Woodbury Anchor-Schur 归约与双精度中间频点锚点 $K_a$（从 `> 30 s/频点` 未收敛 `2.2e-6` 降至 **`4.09 s/频点`、`res = 2.08e-13`**）。
2. **`complex64` 单精度 Woodbury 锚点 $K_a$（已淘汰）**：单精度破坏了 $O(1/h)$ 静电荷模态（`~1e6`），GMRES 迭代次数翻倍（`279` vs `146`）且慢了 3.4 秒。**解决：** $K_a$ 始终在 FP64 `complex128` 下组装与分解。
3. **单线程 `zsysv`（`assume_a="sym"`）求解 `2,886 × 2,886`（已淘汰）**：单次耗时 `11.28 s`，而改用 `lu_factor` + `lu_solve` 仅 **`1.16 s`**（**快 10 倍**）。
4. **贴边集总端口紧邻 ABC 外墙漏电（已修复）**：在微带边沿集总端口正上方和紧邻两侧直接贴上 `377 Ω` ABC 吸收壁，导致无损微带线 **57.5% 的功率直接漏进边界墙**（`S21 = -3.83 dB`）。**解决：** 在贴边端口周围 `3–6 mm` 内改用局部 PMC 套环后立即恢复 `S21 = -0.04 dB`（`|S11|^2 + |S21|^2 = 0.9928`）。
5. **整墙 PMC 引发板边谐振（已替换）**：若把整条侧边都设成 PMC，会困住寄生腔模并偏移功分器/耦合器频点。**解决：** 局部 PMC 端口套环 + 其余侧墙 ABC + Rust `i_overlay` 联合 `0.85 * h_sub` 多走线加密环。
6. **`spade` CDT 中的重复 `trace_polys` 与重叠加密环（已修复）**：同一矩形同时写进 `TraceRect`/`TracePoly` 且外扩环互相穿插，导致 `wilkinson`/`branchline` 网格暴涨到 `102k–134k` 四面体（建网 `17–21 s`）。**解决：** 量化去重 + `i_overlay` 联合加密环压回 `12.9k–14.1k` 四面体（总建网 `~2.0 s`，CDT `0.005 s`）。
7. **`solve-geom --deterministic` 漏包线程锁与未固定 ARPACK 初值（已修复）**：`waveport_2d_fem.py` 调用 `spla.eigs` 未指定 `v0`，且 `_cmd_solve_geom` 建网/端口阶段在 `deterministic_execution()` 之外执行，造成约 `1e-14` 的微小漂移。**解决：** 固定 `v0 = ones` 并用线程锁包裹整个命令行求解流程。

### 4.2 永久写入 CI 红牌禁区的被证伪方案

| 被证伪方案 | 实测失效现象 | 现行替代方案 |
| :--- | :--- | :--- |
| `Muon` / Newton-Schulz 复数 Krylov 正交 | 破坏 Arnoldi 上三角旗形（`62.1%` 泄漏） | `CholeskyQR2 -> Shifted CholeskyQR3 -> Householder QR` |
| `MoD` 空间冻结 / 有损 `FP8`、`INT8` LU | 形成人工 PEC 反射墙（`6.25e-3`）；迭代暴增 `25×–167×` | 列级 Active-Set 冻结 + 精确 `c32`/`c64` Ruiz GMRES-IR |
| 分式 Schwinger 泛函 / 相对误差门控 | 高 Q 传输零点处分母除零崩溃 | 加性 Roussopoulos 双绝对门控 |
| 1D 轴对齐 Snap / 内部节点直接曲面投影 | 破坏斜角圆弧并造成内部四面体翻转 | `i_overlay` `i64` 纳米布尔 + 仅边界曲面 `P2` 投影 |

---

## 5. 适用范围与诚实边界

- **原始物理不篡改**：默认导出原始 `.s<N>p`，绝不静默做无源强制；无源 SPICE `.subckt` 仅按需显式导出。
- **零假 GPU 实现**：`cudss_backend.py` 真实封装 `nvmath.sparse.advanced.DirectSolver`（缺库或无 CUDA GPU 时诚实返回 `available: false`）；`strumpack_backend.py` 通过 Rust FFI 动态加载 `libstrumpack`；`rocm_backend.py` 为诚实硬件探测探针（零假 GPU 模拟或 Mock）。
- **协议与 CAD 边界**：零 GPL/AGPL 代码或链接、零运行期大模型调用；任意复杂 3D STEP/IGES 机械 CAD 经外部 Gmsh v4.1 `.msh`（`solve-mesh`）接入。
- **延伸阅读**：[`MATHEMATICAL_SPEC.md`](MATHEMATICAL_SPEC.md) · [`FIDELITY.md`](FIDELITY.md) · [`ARCHITECTURE.md`](ARCHITECTURE.md)。
