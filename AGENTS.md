# AGENTS.md — rfauto-helm 架构宪法与工程铁律

- **定位**：RFAuto 物理算力层（`v2.17.0`，Apache-2.0，100% 独立可用，零 `import rfauto`，零 LLM，零 GPL/AGPL，零死孤岛）。
- **安装（永不发 PyPI）**：`pip install "rfauto-helm @ git+https://github.com/geer1895/rfauto-helm.git@v2.17.0"`（可选 extra：`[cpu-mkl]`、`[gpu]`、`[mcp]`）。
- **退出码**：`0` 成功/自检通过；`1` 自检失败；`2` CLI 参数非法。

## 核心命令（优先 `--json`；完整参数与模板见 `skills/rfauto-helm/SKILL.md` 与 `rfauto-helm schema`）

| 任务 | 命令 |
| :--- | :--- |
| 环境/插件/Schema/自检 | `rfauto-helm info --json` / `plugins --json` / `schema --target all` / `self-test --json` |
| 审计 `.sNp` / 去嵌 / 工艺角 | `rfauto-helm audit-snp out.s2p --json` / `deembed in.s2p --delay-ps 12.5 --out out.s2p --json` / `corners --case wr90_3d_fem --n-corners 5 --out-dir corners_out --json` |
| 板级 2.5D FEM + 导入/Schur/闭环 | `rfauto-helm solve-board --case microstrip_50ohm --f-start 0 --f-stop 20e9 --n-freqs 51 --out out.s2p [--dry-run --threads N --max-rss-mb M --contract-mask m.json --close-to-contract --verify-full-cold --worst-case-corner --baseline prev.sNp --deterministic --rfpack out.rfpack.zip] --json` |
| 谐波平衡 / Load-Pull / 特征值 | `rfauto-helm solve-hb --case hemt_pa_match --f0-ghz 3.5 --pin-dbm 6.0 [--load-pull --ndf-out ndf.json --xparam-out xp.json] --json` / `eigen --case wr90_waveguide --n-modes 4 --json` |
| 3D 网格/几何/外部网格求解 | `rfauto-helm mesh-gen --archetype rect_waveguide_iris --out model.msh --json` / `solve-geom --archetype patch_antenna --n-freqs 21 --out out.s1p [--max-delta-s 0.02 --hybrid-hp --renorm-ohm 50\|modal] --json` / `solve-mesh model.msh --ports ports.json --out out.s2p --json` |
| 基准/CAM 等价/批漏斗 | `rfauto-helm benchmark --case cavity_2p5d --n-freqs 101 --out out.s2p --json` / `cam-equiv ref cand --json` / `batch-eval --input cands.jsonl --json` |
| MCP 与按需物理插件 | `rfauto-helm mcp [--profile full\|compact]`（13/5 工具） / `solve-pixel --json` / `solve-thermal --json` / `solve-ddm --json` |
| 全量校验 | `cargo clippy --all-targets -- -D warnings`、`cargo test --workspace`、`ruff check python tests examples scripts`、`mypy python`、`pytest -v` |

```python
import numpy as np
from rfauto_helm.plugin import rfauto_helm_solver
rec = rfauto_helm_solver.solve({"case": "cavity_2p5d", "freqs_hz": np.linspace(8.2e9, 12.4e9, 101)})
```

## 0. 净室合规红线
- **GPL/AGPL 隔离**：源码/测试/`pyproject.toml` 禁 `import emerge`/`sparta_solver`/`corvid` 或链接 GPL/AGPL；对标仅在进程外沙盒进行。
- **Windows 无 OpenMP**：`crates/helm_core` 一律用 Rust `rayon`，禁 C/C++ OpenMP（防 `libiomp5md.dll` 冲突）。

## 1. 永久拉黑清单（21 项数值红牌，严禁重新引入）
1. `Muon`/Newton-Schulz 复数 Krylov 正交化（破坏 Arnoldi 旗形）
2. `MoD` 空间子域残差冻结（人工 PEC 反射墙）
3. `Blockwise MXFP8`/`FP8`/`INT8` 有损稀疏 LU/ILU 预条件（区别于精确 CRT `ozaki2_fp64_emulation`）
4. 分式 `Schwinger` 变分泛函（零点除零）
5. `Complex-Detour` 复频率绕道（截止分支点跌落 57–126 dB）
6. `Pole-Tracking` 非线性特征值同伦主循环（EP 发散/跳支/PML 伪模）
7. `Coarse-to-Fine` 1–2 步流匹配/薛定谔桥（反相干涉）
8. `sGMRES` 与随机相位多端口哈希（噪声淹没隔离度）
9. 原始 (ω,θ) 空间 `TCI-Sweep`（键维饱和爆炸）
10. `ReSTIR-Yield` 高维跨代重采样（ESS 崩塌）
11. 二值 0/1 合格指示器 PCE 与高维欠定 PCE
12. `Paged-Matrix CoW` 虚拟页表稀疏矩阵（零收益，用 A_0 SpMM + ΔA_c）
13. 离散点 `Think-Time` 预取（连续空间命中率 0%）
14. 在线 `Contextual Bandit` 成本路由（冷启动净亏）
15. `Loop-Behind` GPU 后台全空间 SpMV 深提纯（仅允许 CPU 异步解投影特征问题）
16. 全域体矩阵 `Physics-Nix` Merkle 哈希（拓扑翻转击穿缓存）
17. `Walk-on-Spheres` 端口/过孔提取（远逊 2D 端口 FEM）
18. `DAPO`/`RLVR` 物理编译器、节点级 `MCTS` 消元排序、`egg`/`egglog`、`Subspace-JEPA`
19. `wp.Tape` 自动微分穿越稀疏求解器或 GPU Tile 核
20. 稀疏 FEM/Krylov 主循环内 `laser-omega`/`AlphaEvolve 48-mult` 变体矩阵乘
21. 外层 FP64 残差与高 Q 低损系统中的 `Gauss 3M` 复数乘法（灾难性相消）

## 2. Top 10 架构铁律（CI 自动断言）
1. **非共轭双线性 vs 厄米正交**：变分门控、互易伴随、端口反应一律用 `bilin_dot(u, v)`（禁 `vdot`）；Krylov 正交与残差二范数用厄米内积；`||A-A^T||_F/||A||_F > 1e-12` 时显式解 `A^T λ = c`。
2. **Roussopoulos 双绝对门控**：AND 逻辑 `|y_tilde^T r_i| <= tau_abs`（默认 `1e-3`）且 `||r_i||_2/||b_i||_2 <= tau_res`（默认 `2e-2`）；禁分式 Schwinger 与相对误差跳过。
3. **分离实虚 SoA + 无 FP64 原子争用**：`val_re`/`val_im` + Rust `rayon` 无原子归约；禁热点 `float64` 原子加与 AD Tape 穿越求解。
4. **cuDSS F-order 与平衡校验**：多端口 RHS 必断言 `B.flags.f_contiguous`；分解前对称对角平衡 `D_r A D_c` 并抽检残差，禁混合内存模式调批 API。
5. **外层 FP64 残差 + 三级 CholeskyQR**：残差/累加保 `complex128`；正交按 `CholeskyQR2 -> Shifted CholeskyQR3 -> Householder QR`；锁 `m <= 40, k <= 16`，禁空间子域冻结。
6. **确定性 Roofline 迟滞熔断器**：首锚点标定 `(t_fact, t_iter, t_verify)`，超 `0.65 * t_fact` 或连续 3 步 `rho > 0.92` 即重锚，禁在线 Bandit。
7. **PEC/PMC 奇偶模自动对称折叠**：正交镜面对称时即使非对称激励也拆解 `b_even/odd = 0.5*(b ± P b)` 再叠加。
8. **Nédélec 棱边元拉回不变性**：规范 Whitney 1-形式变形保持 DOF 不变（禁重复乘 `J^{-T}`）；仅边长归一化基做 `|e_old|/|e_new|` 缩放，保留 `det(J_K)` 防翻转门控。
9. **全项互易伴随 + FSI 早杀**：含 `db/dtheta, dc/dtheta` 或刚性端口缓冲；L-BFGS 强迫容差绑外层梯度；Tier-1 剪枝用 FSI 频移不变指标。
10. **黄金参考先行 + 端到端总账**：Rust 核先写 FP64 NumPy/SciPy 黄金参考（误差 `<= 1e-12`）；基准从读入计至 `.sNp` 落盘并报最坏复数误差 `E_max_dB`。

## 3. 代码质量与 v3.4 物理可信纪律
- Python `3.11+`（`typing`/`Protocol`/`dataclass(slots=True)`）；Rust `edition = "2021"`，`clippy -D warnings` 0 警告；里程碑交付必附真实 `pytest`/`cargo test` 输出。
- **反例先行与角色分离**：先交独立失败反例并冻结独立物理期望，再实现转绿保留回归；禁自行放宽验收阈值。
- **运行完成 ≠ 收敛 ≠ 签核**：GMRES 非零 `info` 不得计入收敛；近似/降阶须报误差账（最坏复数 S 误差、余量误差、`N_verdict_flip`）、时间账、内存账与适用域，关键点直解复算。
- **跨边界语义完整**：禁裸数字；显式携端口、频率单位、参考阻抗、`metric`、比较符与 `evidence_kind`（禁 `s_mag` 当 `limit_db`，逐端口 `S→Y` 重归一化，互易推导标 `inferred_by_reciprocity`）。
- **变形测试与证据无损**：覆盖参考阻抗、端口重排、规格顺序、冷热缓存与单多线程一致；封包/缓存保留 `measured_mask`、收敛证据、证书与梯度，缓存绝不提级。
- **停止扩张与冷备分级**：存在未修直接相关 P0 时暂停扩张新算法/开关；可选/硬件插件按需懒加载、诚实分级。

## Progressive Reference Map
- [`llms.txt`](llms.txt) · [`docs/TECHNICAL_OVERVIEW.md`](docs/TECHNICAL_OVERVIEW.md) · [`docs/TECHNICAL_OVERVIEW_zh.md`](docs/TECHNICAL_OVERVIEW_zh.md) · [`skills/rfauto-helm/SKILL.md`](skills/rfauto-helm/SKILL.md) (mirrored at `.agents/skills/rfauto-helm/`) · [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/MATHEMATICAL_SPEC.md`](docs/MATHEMATICAL_SPEC.md) · [`docs/FIDELITY.md`](docs/FIDELITY.md) · [`docs/BENCHMARKS_HARNESS_SPEC.md`](docs/BENCHMARKS_HARNESS_SPEC.md)
