# `rfauto-helm`：净室频域麦克斯韦扫频、电-热谐波平衡与 CAM 等价校验引擎技术白皮书

**版本：** `2.3.0` · **协议：** Apache-2.0 · **技术栈：** Python 3.11+ 与可移植 Rust（`PyO3` / `rayon` / `faer`，零 OpenMP） · **英文版：** [TECHNICAL_OVERVIEW.md](TECHNICAL_OVERVIEW.md)

## 摘要

`rfauto-helm` 旨在不依赖商业许可证与强传染开源协议（GPL/AGPL）的前提下，解决高频高 Q 宽带电磁扫频、非线性电路-电磁协同仿真与版图加工前等价校验的计算瓶颈。引擎利用麦克斯韦算子的半仿射结构与非共轭双线性对偶性，构建多层收敛加速体系（Hermite 锚点导数复用、Roussopoulos 双绝对门控、回收式 `Block-GCRO-DR`、Ruiz 均衡混合精度 GMRES-IR、离散上同调 $\beta_1$ 割集、Hiptmair-Xu AMS、Robin ORAS-DDM、级联 `p=1->p=2` 互易 DWR 及护栏型 Anderson 加速谐波平衡），并将核心算力沉淀于 33 个纯 Rust 模块（`74` 项 PyO3 导出）。实测仅需约 5–15% 锚点频点分解即可保持亚千分贝级复数误差（WR-90 同网格提速 `18.6×`、`E_sweep = 5.33e-10`；WR-90 膜片滤波器较 HFSS 提速 `44.8×`）。本文采用简洁的论文结构，系统梳理数学原理、核心架构、量化实测以及**已验证的成功经验与被证伪淘汰的失败路线**。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/helm-architecture-zh-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../assets/helm-architecture-zh-light.svg" />
    <img alt="rfauto-helm 内部架构与加速管线" src="../assets/helm-architecture-zh-light.svg" width="100%" />
  </picture>
</p>
<p align="center"><em>图 1. <code>rfauto-helm</code>（v2.3.0）总体架构，清晰隔离可移植 Rust 数值核、多层收敛控制、OSDI 非线性谐波平衡与中性 <code>.rfpack.zip</code> 输出契约。</em></p>

---

## 1. 问题定义与动机

常规频域全波有限元求解器通常需要在每一个频点 $f_i$（101–401 点）重复组装并分解大型复数不定稀疏矩阵 $A(f)$，矩阵分解占据绝大部分墙钟耗时与内存峰值。射频物理场景中的三类特征还会令朴素加速手段直接失效：

1. **复对称而非厄米对称**：含介质损耗、导体损耗或 PML 吸收边界的互易麦克斯韦矩阵满足 $A^T = A \neq A^H$；在变分门控或伴随投影中误用共轭转置会静默破坏灵敏度与精度。
2. **高 Q 传输零点处的相对误差除零**：在阻带零点附近 $|S_{21}| \approx 0$，相对指标 $|\Delta S_{21}| / |S_{21}|$ 会发散并引发误判。
3. **低频崩溃与脏工业版图**：标准棱边元在 $f \to 0$ 时（尤其在多连通导体回路上）出现条件数恶化；真实 PCB 导出文件普遍存在狭缝碎面、异网过孔与 CAD-to-CAM 偏移。

---

## 2. 系统架构与多层收敛加速方法

`rfauto-helm` 将算子写为半仿射形式 $A(f) = \sum_{q=1}^{Q} c_q(f) A_q$，全部计算沿确定性、零大模型流水线执行（图 2），并在运行期自动路由可用后端（`cuDSS` → `ROCm/STRUMPACK` → `MKL PARDISO` → 纯 Rust `faer` → `SciPy SuperLU`）。

```mermaid
flowchart LR
  IN["CAD / 网格 / 版图 (GDS, OASIS, KiCad, IPC-2581, Gerber)"] --> CLEAN["i_overlay 纳米布尔与 3D Delaunay CDT-3D"]
  CLEAN --> ANC["Ruiz 均衡锚点 (5-15%) + Hermite + 0 Hz beta_1 直流锚点"]
  ANC --> GATE["Roussopoulos 双绝对门控 (bilin_dot)"]
  GATE -->|"通过"| OUT["原始 S 参数 / 坡印廷审计 / .rfpack.zip"]
  GATE -->|"未过"| GCRO["Block-GCRO-DR + CholeskyQR2/3 + Roofline 熔断"]
  GCRO --> OUT
  OUT --> POST["OSDI v0.3/v0.4 HB, 史密斯圆图 Load-Pull, SPICE ROM 与 cam-equiv"]
```
<p align="center"><em>图 2. 从原始几何或脏制造文件出发，经半仿射锚点复用、非共轭变分门控、回收式 Krylov 精修直至非线性/CAM 闭环校验的执行流程。</em></p>

### 2.1 扫频加速与子空间回收
- **锚点复用与 Hermite 导数快照**：仅对约 5–15% 关键锚点执行稀疏 LU 分解，零额外分解代价通过回代提取 1/2 阶频率导数 $X'(\omega_k)$ 并扩展正交降阶基。
- **Roussopoulos 双绝对门控**：频点仅在**同时满足**非共轭变分绝对误差门 $|\tilde{y}^T r_i| \le \tau_{\text{abs}}$（默认 `1e-3`，对应 `-60 dB`）与全局残差熔断门 $\|r_i\|_2 / \|b_i\|_2 \le \tau_{\text{res}}$（默认 `2e-2`）时免求解直出。非互易介质（$\|A - A^T\|_F / \|A\|_F > 10^{-12}$）自动切为显式转置伴随 $A^T Y = C$。
- **回收式 `Block-GCRO-DR` 与 `V_real` 仿射有理 Krylov**：未过门控频点进入 `complex128` 外层残差的 `Block-GCRO-DR`（硬限重启 `m <= 40`、回收 `k <= 16`），采用三级自适应正交（`CholeskyQR2` → `Shifted CholeskyQR3` → Householder QR）及实时追踪 $\rho_t = \|r_t\| / \|r_{t-1}\|$ 的 Roofline 熔断器。针对色散平面板级算例，`affine_rational_krylov.py` 以 `0 Hz` 直流锚点构建实正交基 `V_real`，配合流式 `~0 MB` `r x r` Gram 残差认证、`Loewner`/`stabAAA` 窄峰选锚与带 5 频点前置探针的固定拓扑跨代前缀复用。

### 2.2 病态预处理、低频稳定与域分解
- **对称 Ruiz 均衡与混合精度 GMRES-IR（`csc_ruiz.rs`）**：对上三角复对称 CSC 阵执行对称 $l_\infty$ Ruiz 缩放 $D A D$；在 $\ge 40\text{k}$ DOFs（`anchor_precision="auto"`）时启用内层 `c32` 因子驱动外层 `complex128` GMRES-IR，3 步未达标自动回退双精度。
- **低频 `E-phi` 与离散上同调 $\beta_1$ 割集（`ephi_asm.rs`）**：纯 Rust PEC 锚定并查集生成森林与 $\mathbb{F}_p$ 精确相对 $H^1(K, K_{\text{PEC}})$ 1-上闭链基，彻底消除多连通导体直流零空间伪解（零 Gmsh/GPL）。
- **大规模预条件与奇偶模折叠**：集成非共轭 Hiptmair-Xu AMS 与纯代数聚合 AMG（`ams_precond.py`）、无 GIL `rayon` 双通道二阶 Robin ORAS-DDM + GenEO 粗空间消去（`oras_ddm.rs`）、BLR 低秩界面预条件，以及代数门控（`<= 1e-10`）1/2/3 面 PEC/PMC 奇偶折叠（即使端口激励非对称仍精确成立）。

### 2.3 离散化、可移植 Rust 内核与精确 CAM 等价校验
- **Kirby-Logg `p=2` 组装与自主网格剖分**：L1 常驻参考张量收缩并配合运行期 SIMD 分发（AVX-512/AVX2+FMA/NEON，禁 `-C target-cpu=native`）；零 `unsafe` `rayon` + `robust 1.2` 并行 3D Delaunay/CDT-3D（`delaunay_3d.rs`）、`O(N^2)` Voronoi LFS 初始尺寸场、仅边界柱/平面 10 节点曲面 `P2` 拟合（11 点 Keast 积分）及级联 `p=1->p=2` 互易 DWR + Rust NVB 局部加密。
- **脏版图清洗与 `cam-equiv`（`layout_boolean.rs`）**：基于 MIT/Apache `i_overlay` 的 `i64` 纳米网格精确布尔运算（Union/Difference/Xor/反焊盘孔洞分解），覆盖 KiCad、IPC-2581、Gerber RS-274X/X2、Excellon、DXF、GDSII 与 ISO/IEC 25434 `Type 4 g-delta` OASIS，精确计算多边形 XOR 比例、边界 Hausdorff 距离（`um`）与多层镀通孔直流连通 LVS。

### 2.4 非线性 OSDI 谐波平衡、Load-Pull 与精确伴随
- **多端口分块谐波平衡（`osdi_ffi.rs`、`hb_kernel.rs`）**：净室 Apache-2.0 `#[repr(C)]` `libloading` 动态加载器支持 OSDI `v0.3/240B`、`v0.4/312B`、`v0.4/328B` 紧凑模型（含可折叠内部节点与第 5 自热节点 `t` 耦合 Foster/Cauer `Rth`/`Cth`）。收敛采用两阶段 Source Stepping + Armijo 阻尼牛顿 + 残差护栏型 Type-II Anderson 加速（`<= 1e-11`）。
- **史密斯圆图 Load-Pull 与单次 LU 伴随**：从 $\Gamma_L = 0$ 沿径向最小生成树切线延拓至 $|\Gamma_L| = 0.90$（输出 `opt_pae`、`opt_pout`、`opt_imd3`、双音 `--z-bb-ohm`）；单次转置 LU 反传 $\partial \text{PAE}/\partial p$、$\partial \text{IMD3}/\partial p$ 与含 $\partial G_L / \partial \Gamma_L$ 的完整梯度。高 Q 失谐优化前期启用复频阻尼同伦退火（$\alpha \to 0$）并严格退回实频轴终验。

---

## 3. 量化验证与基准测试

全部 CPU 实测基于单颗 AMD Ryzen 7 7700（8C/16T，可移植编译，无独显）。Layer A 为同网格对比直接 FP64 `mkl_pardiso`；Layer B 为进程外对标独立求解器。

| 算例 / 指标 | 参考 / 基线 | `rfauto-helm` 实测 | 关键加速比 / 精度 |
| :--- | :--- | :--- | :--- |
| 平行板 TEM（`1-10 GHz`, `51f`） | 直接 FP64 / HFSS（`38.70 s`） | `0.109 s`（`3/51` 锚点） | 同网格 **`9.5×`**；`E_sweep = 9.59e-14` |
| WR-90 氧化铝介质板（`8.2-12.4 GHz`, `101f`） | 直接 FP64（`16.03 s`）/ HFSS（`32.35 s`） | `1.101 s`（`3/101` 锚点） | 同网格 **`18.6×`**；`E_sweep = 5.33e-10` |
| WR-90 感应膜片滤波器（`8.2-12.4 GHz`, `101f`） | HFSS 2025 R1（`75.09 s`） | `1.678 s`（双面折叠） | 较 HFSS **`44.8×`**；`df0 = +1.8 MHz` |
| 50 Ω RO4350B 微带线（`1-5 GHz`, `41f`） | HFSS（`71.78 s`）/ `openEMS`（`28.09 s`） | `1.743 s` / `219.12 MB`（`v2.3.0`） | 较 HFSS **`41.2×`**；`E_sweep = 4.80e-13` |
| `kicad_4ch` 2.5D 脏版图求解 | 优化前无界 Gram/FAER 基线 | `1.69 s` / `310.02 MB` 峰值 RSS | 有界 LRU + 流式认证降 RSS 约 **`18×`** |
| 3D `patch_antenna`（含 `37x72` 远场） | 优化前未折叠贴片基线 | `1.70 s / 422.51 MB`（`2.71 s / 427.88 MB`） | 零额外 LU 全球面远场与背锥 `F/B` |
| Kirby-Logg `p=2` 组装 / `EPR` | Python 36 点 Duffy 黄金参考 | 纯 Rust `rayon` + SIMD | **`59.2×`**（`<= 1e-13`）/ **`3,103.5×`** EPR |
| `asmhemt.osdi` 电-热 HB 盲测 | `ngspice-46` + 5 点中心差分 | DC `|ddT| = 2.71e-7 K` | RF 1 GHz `|ddT| = 1.89e-3 K`；伴随 `< 1e-5` |
| 无源 Berkeley `R/C/G` SPICE `.subckt` | `rfauto-contract 1.4.0` / `ngspice-46` | 纯 `R`/`C`/4 节点 `G`（`D != 0`） | **`-274.69 dB`** vs contract / **`-166.61 dB`** vs `ngspice-46` |
| ISO/IEC 25434 `Type 4 g-delta` OASIS | C++ `gdstk` 双向回读 | `i_overlay` + 净室写出器 | **`d_H = 1.086e-13 um`**，`xor = 0.0` |

*其他实测门禁（`v2.3.0`）：* `cargo test 56/56`、`pytest 264/264`、`self-test`（`-131.00 dB`）、`74/74` PyO3 导出（`0` 冗余）、`VDOT_AST_NODES = 0`、`STRAY_PYDS = 0`、`12` 项 MCP 工具、Ruiz `c32` GMRES-IR（`cond = 1.06e22` 仅 `1` 步达 `3.13e-25`）与 `Tree-Cotree` `1 kHz` 条件数改善 `4.12e10×`。

---

## 4. 经验总结：成功路线与失败/证伪复盘

### 4.1 已验证的成功经验
1. **严格隔离两套内积**：变分门控与互易伴随强制使用无共轭 `bilin_dot`，Arnoldi/QR 保持厄米范数，彻底根绝复对称静默失真。
2. **双层内存治理**：`faer`/`MKL` 数值槽有界 LRU 淘汰加流式 `~0 MB` Gram 认证，在真实多通道 PCB 与天线上把峰值 RSS 压低 `16×–18×`。
3. **物理驱动收敛加速**：级联 `p=1->p=2` 互易 DWR（提速 `2.47–2.72×`、误差降 `3.89–5.08×`）、离散上同调 $\beta_1$ 割集与护栏型 Anderson HB 均获得稳定可复现收益。
4. **纯 Rust `rayon` + `i_overlay`**：消除 Windows OpenMP DLL 冲突（`libiomp5md.dll`），并用整数纳米布尔替代脆弱的浮点多边形偏移。

### 4.2 失败与被证伪路线复盘

为避免重复踩坑，以下经数值反例证伪或红队审出的无效路径已写入 CI 红牌禁区或正式裁剪：

| 失败 / 证伪 / 裁剪路线 | 实测失效现象 | 最终替代方案 |
| :--- | :--- | :--- |
| `Muon` / Newton-Schulz 复数 Krylov 正交 | 破坏 Arnoldi 上三角旗形（`62.1%` 泄漏），高条件数直接发散 | 三级自适应 `CholeskyQR2 -> Shifted CholeskyQR3 -> Householder QR` |
| `MoD` 空间残差冻结与有损 `FP8`/`INT8` LU | 人工 PEC 反射墙致残差卡死 `6.25e-3`；低尾数使迭代暴增 `25×–167×` | 仅做列级端口/频点 Active-Set 冻结 + 精确 `c32`/`c64` Ruiz GMRES-IR |
| 分式 Schwinger 泛函与相对误差门控 | 高 Q 传输零点附近分母除零崩溃 | 加性 Roussopoulos 双绝对门控（`tau_abs` 与 `tau_res` 同时成立） |
| 1D 轴对齐 Snap 与内部节点直接曲面投影 | 破坏斜角圆弧并造成内部四面体翻转 | `i_overlay` `i64` 纳米布尔 + 仅边界柱/平面曲面 `P2` 投影 |
| 无探测 `V_real` 前缀复用、`ABS-013` 拉普拉斯先验与惰性 4D Gram | 高 Dk 算例倒退 `2.03×–5.45×`；`ABS-013` 多跑未消费 LU 且量纲有误；惰性 Gram 暴涨 `5.58 GB` | 5 频点残差探针（`< 0.25` 弃用旧前缀）、裁剪 `ABS-013`、流式 `~0 MB` Gram |
| 2.5D QTEM 缺 Kurokawa 重归一与 PSpice `VALUE={...}` ROM | 非 50 Ω 线反射系数失真；纯 `ngspice-46` 无法直接仿真 | 逐端口 Kurokawa 功率波重归一 + 纯标准 Berkeley `R`/`C`/4 节点 `G` `.subckt` |

---

## 5. 适用范围、诚实边界与深度文档索引

- **原始物理不篡改**：默认导出原始物理 S 参数，绝不静默做无源强制；无源 SPICE `.subckt` 导出仅显式按需执行。
- **零假 GPU 实现**：`strumpack_rocm`（面向 RX 9070 XT `gfx1201` BLR 规划）与 `cudss` 在缺目标库时诚实返回 `available: false, interface_only: true`。
- **协议与边界**：零 GPL/AGPL 代码或链接、零运行期大模型依赖、零反向 `import rfauto`；任意复杂 3D STEP/IGES 机械 CAD 经外部 Gmsh v4.1 `.msh`（`solve-mesh`）接入。
- **延伸阅读**：[`MATHEMATICAL_SPEC.md`](MATHEMATICAL_SPEC.md) · [`FIDELITY.md`](FIDELITY.md) · [`ARCHITECTURE.md`](ARCHITECTURE.md) · [`BENCHMARKS_HARNESS_SPEC.md`](BENCHMARKS_HARNESS_SPEC.md) · [`ROCM_RX9070XT_GUIDE.md`](ROCM_RX9070XT_GUIDE.md)。
