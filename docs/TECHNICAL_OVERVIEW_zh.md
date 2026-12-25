# `rfauto-helm` 核心架构与技术细节概览

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/helm-architecture-zh-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../assets/helm-architecture-zh-light.svg" />
    <img alt="rfauto-helm 内部架构与加速管线" src="../assets/helm-architecture-zh-light.svg" width="100%" />
  </picture>
</p>

本文用清晰简洁的方式，介绍 **`rfauto-helm`（`v2.3.0`）如何在保持全波物理精度的前提下实现高速频域扫频、非线性电-热谐波平衡与净室 CAM 版图等价校验**的整体架构与关键技术细节。完整公式推导见 [`MATHEMATICAL_SPEC.md`](MATHEMATICAL_SPEC.md)，跨求解器对标与已知边界见 [`FIDELITY.md`](FIDELITY.md)。

---

## 1. 为什么常规扫频慢？核心提速思路是什么？

传统频域全波求解器通常需要在每一个频点 $f_i$（例如 101–401 个频点）上重新分解一次大型复数稀疏矩阵 $A(f_i)$，耗时绝大部分消耗在矩阵分解上。

`rfauto-helm` 利用麦克斯韦 / 亥姆霍兹离散算子的**半仿射结构** $A(f) = \sum_q c_q(f) A_q$：

1. **只分解少量锚点频点**：通常仅在全频段选取约 **5–15%** 的关键锚点做对称对角均衡（$D_r A D_c$）与稀疏 LU 分解。
2. **零额外分解提取导数快照**：复用同一次锚点分解，直接算出 **Hermite 1/2 阶频率导数向量**并加入正交降阶基。
3. **大部分频点免求解直出**：通过降阶空间快速评估与误差认证，避免重复执行昂贵的稀疏分解。

## 2. 守住高 Q 精度的两条数学规则

- **非共轭双线性内积（$A^T = A \neq A^H$）**：含 PML 或介质损耗的互易麦克斯韦矩阵满足复对称而非厄米共轭对称。端口投影、变分门控与互易伴随一律使用无共轭的 `bilin_dot(u, v)`（$\sum_i u_i v_i$），而 Krylov 正交化保持标准厄米范数，严禁混用；遇非互易介质（无条件检测 $\|A - A^T\|_F / \|A\|_F > 10^{-12}$）自动切为显式非共轭转置伴随求解 $A^T Y = C$。
- **Roussopoulos 双绝对门控（防零点除零、防漏谐振峰）**：在传输零点附近 $|S_{21}| \approx 0$，相对误差会失真除零。只有**同时满足**以下两条门禁，频点才会被直接接受（变分跳过）：
  1. 变分绝对误差门：$|\tilde{y}^T r_i| \le \tau_{\text{abs}}$（默认 `1e-3`，对应 `-60 dB` 复绝对误差）；
  2. 全局残差熔断门：$\|r_i\|_2 / \|b_i\|_2 \le \tau_{\text{res}}$（默认 `2e-2`），防止正交抵消漏判。

## 3. 回收式迭代精修与确定性熔断

未通过门控的少数频点（例如尖锐谐振峰附近）会进入回收式 **`Block-GCRO-DR`**，外层残差与解累加严格保持双精度 `complex128`（内层可选用 `complex64` 锚点因子并在 3 步未达标时自动回退双精度）。正交化按 **`CholeskyQR2` → `Shifted CholeskyQR3` → Householder QR** 三级自适应执行。内置 **Roofline 确定性熔断器**会实时追踪收敛率 $\rho_t$，一旦预计迭代开销接近重新分解代价，立即熔断并重锚。

## 4. 可移植纯 Rust 计算核（`helm_core`，零 OpenMP）

核心算力模块采用净室 Rust（`PyO3` + `rayon` + `faer`，33 个 `.rs` 源码模块、74 项 PyO3 导出，零冗余 Python 导出）编写，**严禁 C/C++ OpenMP**（杜绝 Windows 上 `libiomp5md.dll` 冲突），也**不绑定 `-C target-cpu=native`**（兼容 Intel、AMD、ARM64 与 Apple Silicon）：

- **净室 OSDI v0.3/v0.4 动态紧凑模型加载、第 5 自热节点 `t`、多端口分块谐波平衡、双音基带 `--z-bb-ohm` / `opt_imd3` 与电-热史密斯圆图 Load-Pull（`osdi_ffi.rs`、`hb_kernel.rs`）**：基于 `libloading` 的 Apache-2.0 `#[repr(C)]` 动态 ABI 加载器（支持 `v0.3/240B`、`v0.4/312B`、`v0.4/328B` 描述符、`OSDI_LOG` 日志汇接、可折叠内部节点、第 5 自热节点 `t` 耦合紧凑 Foster/Cauer `Rth`/`Cth` 热网络——`asmhemt.osdi` 与 `ngspice-46` 盲测 DC `|ddT| = 2.71e-7 K`、1 GHz RF `|ddT| = 1.89e-3 K`——与收敛点 `lim_rhs == 0` 精确雅可比守卫），通过 `HbDeviceEvaluator` 特征统一驱动内置模型与外部 `.osdi`；配套双音包络基带阻抗 `--z-bb-ohm` + `imd3_asymmetry_db`、向外 BFS + 切线延拓电-热 Load-Pull（稳定收敛至 `|Gamma_L| = 0.90`，输出 `opt_pae`、`opt_pout`、`opt_imd3` 与 `two_tone_summary`）与单次 LU 伴随（`dPAE`、`dPout`、`dP1dB`、`dIMD3`、`dTj` 与含 `dG_L` 项的 `grad_{Gamma_L}`，5 点 FD `< 1e-5`）。
- **脏版图 KiCad/IPC-2581/Gerber CAM/DXF `i_overlay` 布尔清洗、CAD-vs-CAM 多边形 XOR/Hausdorff/直流 LVS 等价校验（`cam-equiv`）、流式 `~0 MB` 板级 Krylov（`Q <= 11`）、含 Kurokawa `Z0` 重整化的多导体 QTEM、通用 N 端口 `.sNp` Schur 级联、并行 3D Delaunay/CDT-3D（`> 20°`）与 FAER/MKL 有界 LRU 淘汰（`layout_boolean.rs`、`delaunay_3d.rs`、`sparse_lu_faer.rs`、`strumpack_bridge.rs`、`smd_schur_cascade.py`、`layout_importers.py`）**：纯 Rust `i_overlay = "9.5"` `i64` 纳米网格精确并集/差集/对称差/孔洞分解（`polygon_xor_and_hausdorff_rs`、`extract_dc_net_connectivity_rs`）+ 未填充 KiCad `(zone ...)` 自动覆铜扣洞 + RF-Net/ROI 自动裁剪 + 净室 **IPC-2581 Rev B/C XML**、**Gerber RS-274X/X2 + Excellon `.drl`** 与 **ASCII DXF** 导入器直连 `solve-board`/`mesh-gen`/`solve-geom`/`eigen --layout-file` 及 `rfauto-helm cam-equiv`（`helm_verify_cam_equiv`）；2.5D 板级 FEM 支持逐端口 Kurokawa 功率波参考阻抗重整化、有限宽 `stripline_50ohm`（`b_ground_spacing_m`）、`Q <= 11` 合并仿射块、流式 `~0 MB` `AffineGramResidualCertifier`（彻底移除惰性 4D Gram 数组）、Woodbury 稀疏端口锚点求解、`cpwg_50ohm` 与 `diff_microstrip_100ohm` QTEM 模、通用 N 端口 `.sNp` Schur 级联与 `--emit-layout-patch`；零 `unsafe` `rayon` + `robust 1.2` 并行 3D Delaunay/CDT-3D（扰动点云 `min_dihedral > 20°`）；镜像 Kuhn 3D 贴片 H 面对称 + FAER/MKL 双有界 LRU 槽淘汰 + 零额外 LU `37 × 72` 全球面 `--farfield`（`gain_dbi`、`rad_efficiency`、`>= 120°` 背锥 `front_to_back_db`、`axial_ratio_db`）；稀疏 CORK/FEAST（`rfauto-helm eigen` + `helm_extract_poles_q`）；纯标准 Berkeley `R`/`C`/4 节点 `G` `D != 0` 直通无源 SPICE `.subckt` 宏模型（`check_hamiltonian_passivity`）；`--deterministic` 位级复现；`.s<N>p` 自动后缀一致化；12 项 MCP 工具；以及诚实动态 `libloading` STRUMPACK/ROCm C API 桥接。

- **板级 2.5D 三棱柱 FEM、双面 GSTC 薄铜、Ruiz `c32`/`c64` GMRES-IR 与 Schur 热盒（`prism_2p5d.rs`、`gstc_thin_copper.rs`、`csc_ruiz.rs`、`schur_hotbox.rs`）**：支持跨层 2D Snap-Rounding（`2 µm` 容差、`q=1.8` 铜边几何加密、`spade 2.15` CDT 最小角 `>= 22°`）共形挤出 `(p_xy=2, p_z=1)`/`(p_xy=2, p_z=2)` 三棱柱与精确离散 de Rham 零空间（`2.19e-16`）；`1e-3 Hz..100 GHz` 零抵消奇偶解耦双面 GSTC 薄铜与非对称因果 Huray 粗糙度（切换点连续性 `1.99e-14`）；严格上三角复对称 CSC（`||A - A^T||_inf == 0.0`）+ 对称 `l_inf` Ruiz 均衡 + `c32`/`c64` GMRES-IR（`cond = 1.06e22` 仅 `1` 步达 `3.13e-25`）；Woodbury（`k <= 300`，`1.43e-14`）与 `mkl_pardiso_iparm35`/`faer_sparse_schur` 热盒（`<= 3.71e-14`）及零额外求解缓冲层精确复对称梯度（`3.65e-8` vs 5 点有限差分）。

- **Kirby-Logg 参考张量 `p=2` 收缩与 `rayon` 卸载核（`assembly_p2.rs`、`curved_p2.rs`、`surface_asm.rs`）**：L1 常驻参考张量（`T_mass` `6×210`、`T_curl` `6×105`，并完整支持 9 标量非互易/双各向异性复 $3\times 3$ 张量，误差 `<= 5.43e-16`）与每单元度量标量收缩并结合运行期 AVX-512/AVX2+FMA/NEON SIMD 分发，相对 Python 36 点 Duffy 黄金参考提速 **59.2×**（`<= 1e-13`）；配套解析 6 标量 3D `p=2` 形状导数、11 点 Keast 10 节点曲面等参四面体（`21.3×`，圆柱腔 `TM010` 误差降 `155.0×`），以及 3D 表面质量矩阵、2D 波端口模态右端项（**57.2×**）、7 点 Dunavant 惠更斯电流提取（**168.2×**）与 4 点 Keast EPR（**3,103.5×**）纯 Rust 卸载。
- **自主净室射频网格器（`rf_mesher.rs`）与纯标准库版图导入器（`io/layout_importers.py`）**：将 `spade = "2.15"`（`MIT OR Apache-2.0`）2D 约束 Delaunay 三角剖分 + Ruppert 细化与 Dompierre (1999) 共形三棱柱拆 3 四面体挤出融通（支持 `17–35 µm` 薄铜、45° 斜切 `TracePoly`、`CircularAntipad` 与 16 边形圆柱 `ViaCyl`），同时内建镜面对称波导/膜片腔、CFD 蝶形 O-Grid 同轴/过孔与 3D 矩形微带贴片天线 + 惠更斯盒。层次化 GDSII、SEMI P39 OASIS 子集与深度守卫 KiCad `.kicad_pcb` 已直通 CLI `rfauto-helm mesh-gen --layout-file` 与 `solve-geom --layout-file`。任意复杂 3D STEP/IGES 机械 CAD 仍通过外部 Gmsh v4.1 `.msh`（`rfauto-helm solve-mesh`）接入。
- **大规模稀疏求解与边界积分核（`mkl_bridge.rs`、`oras_ddm.rs`、`febi_aca.rs`、`ephi_asm.rs`、`amr_nvb.rs`、`thermal_cpu.rs`）**：动态 64 位 `pardiso_64`（`i64`）+ 核外 OOC（`iparm[59]=2`）与纯 Rust `faer` 自动回退（`<= 5.70e-16`）；无 GIL `rayon` 双通道二阶 Robin ORAS-DDM + GenEO（`324.8k` DOFs 耗时 `9.15 s`、峰值 RSS `3.56 GB`）；Wilton (1984)/Duffy 全矢量 RWG FE-BI + 八叉树 ACA/$\mathcal{H}^2$（贴片空气盒四面体降 `-63.4%`、总自由度降 `-56.9%`）；任意 `tagged_mesh` 低频混合 `E-phi` + AL-Schur（`1 Hz–1 GHz`）+ 纯 Rust PEC 锚定树-余树生成森林与精确相对离散上同调 `beta_1` 割集核（`compute_tree_cotree_gauge_rs`：`1 kHz` 单连通盒体条件数降 `4.12e10×`，多连通同轴 TEM 上同调割集 `||K_f @ h|| / (||K_f|| ||h||) = 7.49e-18`）；Bey (1995) 协调 3D Red-Green AMR；以及 `P1` 热传导 + Robin 对流边界核。
- **PEC/PMC 奇偶模自动对称折叠（`symmetry.rs`、`symmetry_p2.py`）**：即使端口激励完全非对称，只要几何与材料通过 $S_m^T A_q S_m = A_q$（`<= 1e-10`）代数门控，即可拆成 1/2/3 面解耦子问题并行求解再精确叠加。
- **运行期后端自动路由**：自动按 `cuDSS`（可选 GPU，真实透传 `ozaki2_fp64_emulation` / `hybrid_memory_mode` / `matching_algorithm` 与 `CuDSSSymbolicPool`）→ `ROCm`（缓存 GPU CSR 拓扑与因子复用）→ `MKL PARDISO`（可选 `[cpu-mkl]`）→ 纯 Rust `faer_sparse` → `SciPy SuperLU` 调度，并在运行期/CI 显式拦截有损 FP8/INT8 LU、高 Q/外层 FP64 中的 Gauss 3M 复乘及稀疏 FEM 循环内的 laser-omega / AlphaEvolve 48-mult。

## 5. 调和 ALE 精确伴随、板级 DC-Krylov、分块谐波平衡与 27 项插件分层

- **纯 Rust 树-余树生成森林与离散上同调 `beta_1` 割集（`v1.8.1`，`ephi_asm.rs`、`low_freq_ephi.py`、`affine_rational_krylov.py`）**：确定性 PEC 锚定并查集生成森林 $T$ 与 $\mathbb{F}_p$ 稀疏 Markowitz 精确相对上同调 $H^1(K, K_{\text{PEC}})$ 1-上闭链基（盒体 `0.102 ms` / 同轴 O-Grid `0.232 ms` / `stripline_50ohm` 直流锚点 `0.046 ms`，零 Gmsh/GPL），直连 `LowFreqEPhiSystem`（`method="tree_cotree"`）、`solve_dc_conduction_anchor`、`PrismBoardModel`、CLI `rfauto-helm solve-board --json` 与 MCP `helm_solve_board`（`dc_topology`）。
- **净室 OSDI v0.3/v0.4 分块谐波平衡、史密斯圆图 Load-Pull 与单次求解伴随（`v2.0.0`–`v2.2.0`，`osdi_ffi.rs`、`hb_kernel.rs`、`piecewise_hb.py`、`report_html.py`）**：直通 CLI `rfauto-helm solve-hb`（支持 `--osdi-lib`、`--em-snp`、`--z-bb-ohm`、`--load-pull`、`--report`）与 MCP 工具 `helm_solve_hb` / `helm_load_pull`（连同 `helm_extract_poles_q` 共 `9` 项），将含 `k=0` 直流锚点的 `Y_EM(k*omega_0)`（单音/双音、自定义 `y_em` spec 或外部 `.sNp`）耦合至内置二极管/HEMT 或外部 `.osdi` 紧凑模型，经 Source Stepping + 阻尼牛顿 + 护栏型 Anderson 收敛至 `<= 1e-11`，单次转置 LU 精确反传 `dPout/dp`、`dPAE/dp`、`dP1dB/dp`、`dIMD3/dp` 与完整 `grad_{Gamma_L}`（含 `dG_L/d(Re/Im Gamma_L)`，5 点 FD `< 1e-5`），导出 `hb_receipt.json` / `load_pull_receipt.json`（含 `opt_pae`、`opt_pout`、`opt_imd3`、`two_tone_summary`）与零 CDN 内联 SVG 史密斯圆图 HTML 报告。
- **仅边界曲面 `P2` 与脏版图 2.5D 板级直通管线（`v2.0.0`，`curved_tet_p2.py`、`layout_importers.py`、`prism_board_solver.py`）**：将二阶曲面投影严格限定于带标签柱面/平面边界片（`fit_boundary_planes_and_cylinders` + 11 点 Keast `det(J) > 0` 弹性/CBF 护栏，零内部节点直接投影，圆柱腔误差降 `>= 10×`）；支持原始 KiCad v5–v10 / GDSII / OASIS 脏版图经 `i_overlay` 精确清洗、自动非同网过孔抗焊盘、双端 SMD `R`/`L`/`C`、网络感知自动端口（`layout_ports.json`）与精确非均匀 2D QTEM 端口直通 `rfauto-helm solve-board --layout-file`。
- **板级 DC/Gram/Loewner Krylov、收敛加速栈（`v1.7.0`）、在线复坡印廷自检与显式可选无源 SPICE 宏模型（`prism_board_solver.py`、`affine_rational_krylov.py`、`error_estimator.py`、`poynting_audit.py`、`passive_spice_rom.py`）**：直通 CLI `rfauto-helm solve-board`、`solve-geom --cascadic-dwr`、`mesh-gen --use-voronoi-lfs` 与 MCP `helm_solve_board`。集成纯 Rust `O(N^2)` 半间隙 + 关联外接圆半径 Step-0 尺寸场（`0.283 ms`，非 Amenta-Bern 中轴；`ABS-013` 已于 `v1.8.1` 裁剪）、`p=1→p=2` 级联互易 DWR + Rust NVB（跳过粗网 `p=2` LU、零额外伴随 LU，`2.47–2.72×` 提速，`max|dS| = 0.0211` 较粗网 `0.0821` 降误差 `3.89×`）、精确 `r×r` Gram/QR 全阶残差（`20.69×` vs SpMM，`2.87e-12`）+ Loewner/无源违约选锚 + 5 频点预探测固定拓扑 `prefix_v_real` 复用（过期前缀自动丢弃无 `2×+` 倒退）、零额外求解互易伴随区域敏感度归因排序（`5.60e-14` 求和误差、`3.64e-8` vs 5 点 FD）、复频人工阻尼同伦退火（一致阻尼梯度 + 严格退回 `alpha = 0` + 实频 Poynting 终审）、2.5D DRC + Rust ALE-CBF 护栏、`±15 µm` 3 角点刻蚀极小极大与 3 份独立重建网格终验（输出 `corner_manifest.json`）、`solver_hints.json` + 宽窗 FSI 早杀、在线复坡印廷自检（`7.17e-15`）及显式可选无源 `G-C` SPICE `.subckt` 导出（绝不篡改 `.sNp`）。
- **调和 PDE ALE 与精确 `p=2` 形状伴随（`harmonic_ale.py`、`geometric_adjoint.py`）**：基于反体积刚化离散拉普拉斯方程 `L_harm u = 0` 生成平滑线性形变模态 `V_k = dv/dtheta_k`，由 Rust ALE-CBF（`min_det_ratio >= 0.25`）与铁律 8 规范拉回不变性守护，跨几何步复用不变 CSR/CSC 符号 LU（`symbolic_reuses > 0`），结合解析 6 标量 Rust 导数以非共轭双线性公式计算 `dS/dtheta = -Y^T (dA/dtheta) X`（有损膜片腔相对有限差分误差 `1.57e-8`）。未支持算例诚实标注，绝不以 `dS/df` 冒充参数导数。
- **因果色散材料库与导体粗糙度 SIBC（`fem/materials.py`、`fem/operators/dispersive.py`）**：`Djordjevic-Sarkar`、`Debye`、`Lorentz`、`Drude`、`CausalHurayConductor` 与 64 层严格正实 Gold-Helmreich `GradientRoughnessConductor` 直接接入半仿射 3D 组装，配套 `validate_material_passivity_causality` 严审无源因果。
- **6 通用默认开 + 21 专属按需开（共 27 项）与 6 路统一 `sweep_engine.py`**：6 项无损/带兜底的通用加速默认开启；21 项特定场景扩展默认严格关闭按需开启（`rfauto-helm plugins --json`，经 `load_plugin()` 惰性加载），涵盖 `piecewise_harmonic_balance`、`prism_2p5d_board_solver` 与 `affine_rational_krylov_rom`，以及协调 3D Red-Green AMR、曲面 10 节点等参 `p=2` 四面体、共形混合 `p=1/p=2` 切片、稀疏 CORK/FEAST（`10 万` DOF 仅 `< 0.5 s`）、`p=2` 分层 Hiptmair-Xu AMS + 纯代数 AMG、双通道 Robin ORAS-DDM + GenEO、`iSAM2` 脏子树消元树（`24.3×`）、GSM 砖缓存与 `RadixOperatorTree`、`±15 µm` 刻蚀鲁棒像素 Schur 拓扑优化（`9.61e-7` 伴随）、低频 `E-phi` + AL-Schur、耦合全矢量 RWG FE-BI（`bc_kind="febi"`）、3D 惠更斯 NTFF + EPR 损耗分解、双向 EM-Thermal-ALE 与 GDSII/OASIS/KiCad 版图桥接。

## 6. 设计边界与诚实性承诺

- 导出为**原始物理 S 参数**，绝不静默做无源强制或互易修正（无源 SPICE `.subckt` 导出仅显式按需执行，绝不改动 `.sNp`）。
- 每次求解均附带冻结的 `AccuracyCertificate`（`schema_version: "3.0"`），并遵守 `#314` `measured_mask` 部分激励纪律；中性 `.rfpack.zip` 包保持 `manifest.schema_version = "1.0"`，包含 17 项真实有效载荷（名义 Touchstone + 16 项可选 JSON 键，含 `poynting_audit.json`、`hb_receipt.json`、`load_pull_receipt.json` 与 `layout_ports.json`）。
- 发布版本严格对齐 Python（`2.3.0`）与 Cargo（`2.3.0`），并在 `rfauto-helm self-test --json` 中自动核验双端一致性。
- 始终保持**纯确定性全波物理求解器**定位（不退化为黑盒正向代理、零大模型运行期依赖、零 GPL/AGPL 代码、零死孤岛，`strumpack_rocm`/`cudss` 缺库时诚实返回 `available: false, interface_only: true`）。
