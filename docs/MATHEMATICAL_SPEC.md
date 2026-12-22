# Mathematical Specification

## 1. Two Distinct Inner Products (Iron Rule 1)
Maxwell/Helmholtz finite-element matrices with PML or dielectric loss are **complex-symmetric** ($A^T = A \neq A^H$).
- **Reaction, variational gates, adjoint sensitivities, and port normalization**: strictly non-conjugate bilinear product `u^T v = sum_i u_i v_i` (`rfauto_helm.solver.bilin.bilin_dot`).
- **Krylov orthonormalization and residual norms**: standard Hermitian inner product `Q^H Q = I` and `||r||_2`.

## 2. Additive Roussopoulos Functional & Dual-Absolute Gate (Iron Rule 2)
$$J_R(\tilde{x}_i, \tilde{y}_j) = b_j^T \tilde{x}_i + \tilde{y}_j^T (b_i - A \tilde{x}_i)$$
Accepted iff **both** conditions hold simultaneously:
1. $|\tilde{y}_j^T r_i| \le \tau_{\text{abs}}$ (scaled by postprocess amplitude factor when converting Green reactions to normalized S-parameters);
2. $\|r_i\|_2 / \|b_i\|_2 \le \tau_{\text{res}}$ (default `2e-2`, blocking orthogonal cancellation blind spots).

## 3. Adaptive 3-Tier Orthogonalization (Iron Rule 5)
`CholeskyQR2` $\to$ `Shifted CholeskyQR3` (Fukaya shift $s = 11(nk + k(k+1))u\|X\|_F^2$) $\to$ Householder QR fallback. Maintains $\|Q^H Q - I\|_F \le 10^{-13}$ and zero lower-triangle leakage up to $\kappa \sim 10^{12}$.

## 4. Exact PEC/PMC Parity Folding for Asymmetric Excitations (Iron Rule 7)
For $d \in \{1, 2, 3\}$ commuting orthogonal mirror symmetries $S_m^2 = I$, $S_m^T A S_m = A$, every orbit generates scaled orthogonal reduced bases $Q_\sigma$ across all $2^d$ parity subspaces $\sigma \in \{+1,-1\}^d$:
$$A_\sigma = Q_\sigma^T A Q_\sigma, \quad b_\sigma = Q_\sigma^T b, \quad x = \sum_\sigma Q_\sigma x_\sigma$$
Exact even for completely asymmetric single-port excitations ($\le 10^{-14}$ relative error in `T-07`).

## 5. APF Schur Complement & Full-Term Adjoint (Iron Rules 1 & 9)
- **Local Woodbury Reanalysis**: $S(\Delta) = S_0 - G_{po}(I + \Delta G_{oo})^{-1}\Delta G_{op}$ (`T-15`, $\le 10^{-12}$).
- **Full-Term Adjoint**: $\partial S_{ji}/\partial\theta = (\partial C_j^T/\partial\theta)X_i + Y_j^T(\partial B_i/\partial\theta - (\partial A/\partial\theta)X_i)$ (`T-15`, verified against central FD).

## 6. Permanently Banned Mechanisms (19 Red-Flag Rejections)
See root `AGENTS.md` §1 for the complete list of 19 numerically falsified approaches permanently banned from this repository (including `Muon`, spatial `MoD` residual freezing, `MXFP8` sparse LU/ILU, fractional `Schwinger`, `Complex-Detour`, `Pole-Tracking` homotopy, `sGMRES`/random port hashing, `wp.Tape` through sparse solves, etc.).
