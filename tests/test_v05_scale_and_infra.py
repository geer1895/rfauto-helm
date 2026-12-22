"""Gates T-28 & T-29: GSM Redheffer cascade, Tile Instancing, SRHT fallback & P-D shm pool."""

from __future__ import annotations

from multiprocessing.shared_memory import SharedMemory

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm.config import GateConfig, SolverConfig
from rfauto_helm.fem.fdfd_2p5d import build_high_q_iris_cavity_2p5d
from rfauto_helm.runtime import PDSessionPool
from rfauto_helm.solver.bilin import bilin_batch_dot
from rfauto_helm.solver.gsm_cascade import (
    GSMBlock,
    GSMCascadeNetwork,
    PartitionedChainSolver,
    build_monolithic_chain,
    redheffer_star,
    schur_cascade_partitioned,
)
from rfauto_helm.solver.sweep_engine import run_frequency_sweep


def test_t28_gsm_cascade_tile_instancing_and_srht_fallback() -> None:
    """T-28: 4-cavity GSM cascade + Tile Instancing + single-block mutation + SRHT prescreen."""
    # 1. Exact Redheffer star product associative law
    rng = np.random.default_rng(28)

    def _rand_passive_block(n: int = 3) -> GSMBlock:
        M = rng.standard_normal((2 * n, 2 * n)) + 1j * rng.standard_normal((2 * n, 2 * n))
        S = 0.35 * M / np.linalg.norm(M, ord=2)
        S = 0.5 * (S + S.T)
        return GSMBlock(s11=S[:n, :n], s12=S[:n, n:], s21=S[n:, :n], s22=S[n:, n:])

    A, B, C = _rand_passive_block(), _rand_passive_block(), _rand_passive_block()
    L = redheffer_star(redheffer_star(A, B), C)
    R = redheffer_star(A, redheffer_star(B, C))
    assert np.max(np.abs(L.to_full() - R.to_full())) <= 1e-13

    # 2. 4-block Tile Instancing: identical keys evaluated ONCE + single-block mutation
    def _eval_std(f: float) -> GSMBlock:
        ph = np.exp(-1j * 2.0 * np.pi * f * 1e-11)
        t = np.diag([ph * 0.98, ph * 0.95])
        r = np.diag([0.05, 0.08])
        return GSMBlock(s11=r, s12=t, s21=t, s22=r)

    def _eval_tuned(f: float) -> GSMBlock:
        ph = np.exp(-1j * 2.0 * np.pi * f * 1.4e-11)
        t = np.diag([ph * 0.92, ph * 0.97])
        r = np.diag([0.12, 0.06])
        return GSMBlock(s11=r, s12=t, s21=t, s22=r)

    net = GSMCascadeNetwork(["std", "std", "std", "std"], {"std": _eval_std})
    S_orig = net.cascade(10.0e9).to_full()
    assert net.eval_count == 1  # 4 identical cavities => evaluated only ONCE!
    assert net.cache_hits == 3
    net.update_block(2, "tuned", _eval_tuned)
    S_mut = net.cascade(10.0e9).to_full()
    assert net.eval_count == 2  # untouched "std" tiles reused from cache!
    assert float(np.max(np.abs(S_mut - S_orig))) > 1e-2

    # 3. Exact 4-cavity partitioned Schur cascade vs monolithic sparse solve <= 1e-12
    n_loc = 18
    def _cav_block(shift: complex) -> sparse.csr_matrix:
        m = np.full(n_loc, 4.0 + shift, dtype=np.complex128)
        o = np.full(n_loc - 1, -1.0, dtype=np.complex128)
        return sparse.diags([o, m, o], offsets=[-1, 0, 1], shape=(n_loc, n_loc), format="csr")

    blocks = [
        _cav_block(-0.5 - 0.05j),
        _cav_block(-0.4 - 0.05j),
        _cav_block(-0.4 - 0.05j),
        _cav_block(-0.5 - 0.05j),
    ]
    C_if = sparse.csr_matrix(([0.35 + 0j], ([n_loc - 1], [0])), shape=(n_loc, n_loc))
    couplings = [C_if, C_if, C_if]
    b_l = np.zeros((n_loc, 2), dtype=np.complex128)
    b_l[0, 0] = 1.0
    b_r = np.zeros((n_loc, 2), dtype=np.complex128)
    b_r[-1, 1] = 1.0
    x_schur = schur_cascade_partitioned(
        blocks, couplings, b_l, b_r, tile_keys=["A", "B", "B", "A"]
    )

    A_mono = build_monolithic_chain(blocks, couplings).tocsc()
    rhs_mono = np.vstack([b_l, np.zeros((2 * n_loc, 2), dtype=np.complex128), b_r])
    x_mono = spla.spsolve(A_mono, rhs_mono)
    rel = float(np.linalg.norm(x_schur - x_mono) / np.linalg.norm(x_mono))
    assert rel <= 1e-12, f"Schur cascade vs monolithic mismatch: {rel:.3e}"

    # Verify PartitionedChainSolver Tile Instancing + single-cavity mutation
    chain = PartitionedChainSolver(blocks, couplings, tile_keys=["A", "B", "B", "A"])
    assert chain.factorizations == 2  # only "A" and "B" factorized!
    x_c1 = chain.solve(b_l, b_r)
    assert float(np.linalg.norm(x_c1 - x_mono) / np.linalg.norm(x_mono)) <= 1e-12
    blk_new = _cav_block(-0.2 - 0.08j)
    chain.update_block(2, blk_new, "B_tuned")
    assert chain.factorizations == 3  # ONLY 1 new sparse LU for mutated cavity!
    x_c2 = chain.solve(b_l, b_r)
    blocks_mut = [blocks[0], blocks[1], blk_new, blocks[3]]
    x_mono_mut = spla.spsolve(build_monolithic_chain(blocks_mut, couplings).tocsc(), rhs_mono)
    assert float(np.linalg.norm(x_c2 - x_mono_mut) / np.linalg.norm(x_mono_mut)) <= 1e-12

    # 4. SRHT prescreen + exact borderline fallback preserves <= -60 dB accuracy
    sys_em = build_high_q_iris_cavity_2p5d(nz=96, nx=12, pml_cells=24, pml_strength=5.0)
    freqs = np.linspace(8.5e9, 12.0e9, 51, dtype=np.float64)
    S_ref = np.empty((51, 2, 2), dtype=np.complex128)
    for fi, f_hz in enumerate(freqs):
        X = spla.spsolve(sys_em.assemble(float(f_hz)).tocsc(), sys_em.B)
        S_ref[fi] = sys_em.s_postprocess(float(f_hz), bilin_batch_dot(sys_em.B, X))
    cfg = SolverConfig(
        hermite_order=1,
        enable_srht_prescreen=True,
        gate=GateConfig(tau_abs=1e-3, tau_res=2e-2),
    )
    rec, _ = run_frequency_sweep(
        freqs, sys_em.assemble, sys_em.B, config=cfg,
        semi_affine_components=(sys_em.K, sys_em.M), coeff_fn=sys_em.coeff_fn,
        symmetry_perms_signs=sys_em.symmetry_pair,
        s_postprocess_fn=sys_em.s_postprocess, s_error_scale_fn=sys_em.s_error_scale,
    )
    err_max = max(float(np.max(np.abs(rec.s_params.s_matrix - S_ref))), 1e-30)
    e_max_db = float(20.0 * np.log10(err_max))
    assert e_max_db <= -60.0, f"SRHT prescreen error {e_max_db:.2f} dB > -60 dB"


def test_t29_pd_session_pool_shared_memory_and_teardown() -> None:
    """T-29: Multi-worker spawn PDSessionPool matches serial <=1e-12 with clean shm unlink."""
    rng = np.random.default_rng(29)
    r, q, p = 12, 3, 2
    Aq = rng.standard_normal((q, r, r)) + 1j * rng.standard_normal((q, r, r))
    # Ensure diagonal dominance for safe nonsingular solves
    for qi in range(q):
        Aq[qi] += (5.0 + 0.5j) * np.eye(r)
    WTB = rng.standard_normal((r, p)) + 1j * rng.standard_normal((r, p))
    VTC = rng.standard_normal((r, p)) + 1j * rng.standard_normal((r, p))
    coeffs = rng.uniform(0.5, 1.5, (64, q)) + 1j * rng.uniform(-0.1, 0.1, (64, q))

    # Serial reference
    A_b = np.einsum("mq,qij->mij", coeffs, Aq, optimize=True)
    Y_b = np.linalg.solve(A_b, np.broadcast_to(WTB, (64, r, p)))
    S_ref = np.einsum("kj,mki->mji", VTC, Y_b, optimize=True)

    with PDSessionPool(Aq, WTB, VTC, n_workers=2) as pool:
        shm_names = list(pool.created_shm_names)
        S_par = pool.eval_batch(coeffs)
    rel = float(np.linalg.norm(S_par - S_ref) / np.linalg.norm(S_ref))
    assert rel <= 1e-12

    # Confirm all shared memory segments were cleanly unlinked
    for name in shm_names:
        leaked = False
        try:
            s = SharedMemory(name=name)
            s.close()
            leaked = True
        except FileNotFoundError:
            pass
        assert not leaked, f"SharedMemory segment leaked: {name}"
