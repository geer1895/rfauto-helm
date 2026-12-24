"""Zero-CDN Loop Bench v3.1 dual-theme (Bench Dark / Lab Paper) bilingual HTML sweep report."""

from __future__ import annotations

import html
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_helm.config import SweepAccounting
from rfauto_helm.spi import SolveReceipt

_GLOSSARY_TERMS: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "anchor",
        "锚点（Anchor）",
        "Anchor",
        "实际执行稀疏矩阵分解（LU）并建立降阶基的少量关键频点；其余频点优先通过降阶核验复用。",
        "A small subset of key frequencies where a sparse LU factorization is computed to build "
        "the reduced basis reused across the sweep.",
    ),
    (
        "skip",
        "变分跳过（Variational Skip）",
        "Variational Skip",
        "经双绝对门控核验误差达标后，直接采用 Roussopoulos 修正结果而免于再做线性求解的频点。",
        "A frequency certified by the dual-absolute gate so its Roussopoulos-corrected S-matrix "
        "is accepted without another linear solve.",
    ),
    (
        "emax",
        "最坏复数误差 E_max_dB",
        "Worst Complex Error (E_max_dB)",
        "全频段各端口复数 S 参数差值最大模长的分贝值 20*log10(max|S - S_ref|)；越负表示越精确。",
        "Worst-case complex difference across all frequencies and ports in dB: "
        "20*log10(max|S - S_ref|). More negative means closer to reference.",
    ),
    (
        "sens",
        "参数伴随灵敏度",
        "Parameter Adjoint Sensitivity",
        "利用非共轭双线性伴随方程一次求得 S 参数与目标函数对几何/材料参数的精确一阶导数 |dJ/dp|。",
        "Exact first-order derivative |dJ/dp| of the objective with respect to geometry or "
        "material parameters via non-conjugate bilinear adjoint solves.",
    ),
    (
        "sym",
        "互易复对称（A^T = A）",
        "Reciprocal Symmetry (A^T = A)",
        "含 PML 或损耗的互易麦克斯韦矩阵满足转置相等而非共轭转置相等，可直接复用前向解作伴随解。",
        "Reciprocal lossy/PML Maxwell matrices satisfy A^T = A (not A^H), allowing the forward "
        "solution to double as the adjoint solution at zero extra cost.",
    ),
    (
        "fold",
        "PEC/PMC 奇偶模折叠",
        "PEC/PMC Parity Folding",
        "对镜面对称结构把激励拆为电壁（PEC）与磁壁（PMC）子问题分别求解再叠加，即便激励非对称也严格等价。",
        "Splits mirror-symmetric structures into decoupled PEC and PMC sub-problems before "
        "superposition; exact even when port excitations are asymmetric.",
    ),
    (
        "res",
        "最大外层相对残差",
        "Max Outer Rel. Residual",
        "所有已接受或精修频点在双精度（FP64）下验证的 ||b - Ax||_2 / ||b||_2 最大值。",
        "Maximum FP64-checked relative residual ||b - Ax||_2 / ||b||_2 across all solved or "
        "refined frequency points.",
    ),
    (
        "fsm",
        "Roofline 熔断",
        "Roofline Fuse",
        "当迭代收敛变慢或预估耗时接近重新分解代价时，立即停止迭代并转入新锚点分解或直通求解的保护机制。",
        "Deterministic cost guard that aborts slow iterative refinement and triggers a fresh "
        "anchor factorization or direct solve when cost approaches a refactorization.",
    ),
)

_TERM_MAP: dict[str, tuple[str, str, str, str]] = {
    key: (zh_name, en_name, zh_desc, en_desc)
    for key, zh_name, en_name, zh_desc, en_desc in _GLOSSARY_TERMS
}


def _term_tip(key: str) -> str:
    zh_name, _en_name, zh_desc, _en_desc = _TERM_MAP[key]
    zh_title = f"{zh_name}：{zh_desc}"
    return (
        f'<span class="term-tip" tabindex="0" role="note" '
        f'title="{html.escape(zh_title)}" '
        f'data-i18n-title="tip_{key}" '
        f'aria-label="{html.escape(zh_title)}">?</span>'
    )


def _svg_line_path(xs: np.ndarray, ys: np.ndarray) -> str:
    if xs.size == 0:
        return ""
    pts = [f"{xs[i]:.2f},{ys[i]:.2f}" for i in range(xs.size)]
    return "M " + " L ".join(pts)


def _build_sparam_svg(receipt: SolveReceipt) -> str:
    freqs_ghz = np.asarray(receipt.s_params.freqs_hz, dtype=np.float64) / 1e9
    s_mat = np.asarray(receipt.s_params.s_matrix, dtype=np.complex128)
    if freqs_ghz.size == 0 or s_mat.size == 0:
        return '<div class="timing-note">No S-parameter frequency samples available.</div>'
    n_ports = int(s_mat.shape[1])

    w, h = 760, 290
    pad_l, pad_r, pad_t, pad_b = 58, 42, 24, 38
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b

    f_min = float(freqs_ghz[0])
    f_max = float(freqs_ghz[-1]) if freqs_ghz.size > 1 else f_min + 1.0
    f_span = max(f_max - f_min, 1e-12)

    traces: list[tuple[str, str, np.ndarray]] = [
        ("S11", "var(--s11)", s_mat[:, 0, 0]),
    ]
    if n_ports >= 2:
        traces.append(("S21", "var(--s21)", s_mat[:, 1, 0]))
        traces.append(("S12", "var(--s12)", s_mat[:, 0, 1]))
        traces.append(("S22", "var(--s22)", s_mat[:, 1, 1]))

    trace_dbs: list[np.ndarray] = []
    max_data_db = 0.0
    for _, _, vals in traces:
        mag = np.abs(vals)
        mag = np.where(np.isfinite(mag), mag, 1e-6)
        db = 20.0 * np.log10(np.maximum(mag, 1e-6))
        trace_dbs.append(db)
        if db.size > 0:
            max_data_db = max(max_data_db, float(np.max(db)))

    y_min = -60.0
    # Expand ceiling when |S| > +2 dB so active/violating responses are never silently clipped
    y_max = max(2.0, float(np.ceil(max_data_db / 5.0) * 5.0))
    y_span = max(y_max - y_min, 1.0)

    xs = pad_l + (freqs_ghz - f_min) / f_span * pw

    def to_y(db_vals: np.ndarray) -> np.ndarray:
        clipped = np.clip(db_vals, y_min, y_max)
        return pad_t + (y_max - clipped) / y_span * ph

    grid_lines: list[str] = []
    grid_ticks = [-60, -45, -30, -15, 0]
    if y_max > 5.0:
        grid_ticks.append(int(round(y_max)))
    for y_db in grid_ticks:
        yy = float(to_y(np.array([float(y_db)]))[0])
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--bezel)" stroke-width="1" stroke-dasharray="3 3" />'
            f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" '
            f'fill="var(--t3)" font-size="11">{y_db} dB</text>'
        )

    for k in range(5):
        frac = k / 4.0
        xx = pad_l + frac * pw
        fv = f_min + frac * f_span
        grid_lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{h - pad_b}" '
            f'stroke="var(--bezel)" stroke-width="0.6" opacity="0.5" />'
            f'<text x="{xx:.1f}" y="{h - pad_b + 18}" text-anchor="middle" '
            f'fill="var(--t3)" font-size="11">{fv:.2f} GHz</text>'
        )

    paths_svg: list[str] = []
    legend_svg: list[str] = []
    for idx, ((label, color, _vals), db) in enumerate(zip(traces, trace_dbs, strict=True)):
        d_str = _svg_line_path(xs, to_y(db))
        dash = ' stroke-dasharray="5 3"' if label in ("S12", "S22") else ""
        paths_svg.append(
            f'<path d="{d_str}" fill="none" stroke="{color}" stroke-width="2"{dash} />'
        )
        lx = pad_l + idx * 82
        legend_svg.append(
            f'<line x1="{lx}" y1="12" x2="{lx + 18}" y2="12" stroke="{color}" stroke-width="2.5" />'
            f'<text x="{lx + 24}" y="16" fill="var(--t2)" font-size="11">'
            f'{html.escape(label)}</text>'
        )

    return (
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="S-parameter magnitude plot">'
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" '
        f'fill="var(--plot)" stroke="var(--bezel)" stroke-width="1" />'
        + "".join(grid_lines)
        + "".join(paths_svg)
        + "".join(legend_svg)
        + "</svg>"
    )


def _build_timing_section(acc: SweepAccounting) -> str:
    items = [
        ("t_asm", "矩阵组装", acc.t_assemble_s * 1000.0),
        ("t_equ", "对角均衡", acc.t_equilibrate_s * 1000.0),
        ("t_fac", "锚点分解", acc.t_anchor_factor_s * 1000.0),
        ("t_dft", "降阶草算", acc.t_draft_s * 1000.0),
        ("t_ver", "变分核验", acc.t_verify_s * 1000.0),
        ("t_itr", "迭代精修", acc.t_iter_s * 1000.0),
    ]
    max_ms = max((v for _, _, v in items), default=0.0)
    if max_ms < 0.005 and acc.t_total_e2e_s > 0.0:
        return (
            '<div class="timing-note" data-i18n="timing_only_total">'
            f"本次运行仅记录了端到端总耗时（{acc.t_total_e2e_s * 1000.0:.2f} ms），"
            "未拆分各子阶段墙钟耗时，已隐藏空柱状图以避免误导。"
            "</div>"
        )
    max_ms = max(max_ms, 1e-3)
    w, h = 760, 178
    pad_l, bar_h, gap = 110, 18, 8
    max_bar_w = w - pad_l - 95

    rows: list[str] = []
    for idx, (i18n_key, label_zh, ms) in enumerate(items):
        y = 14 + idx * (bar_h + gap)
        bw = max((ms / max_ms) * max_bar_w, 2.0 if ms > 0.0 else 0.0)
        rows.append(
            f'<text x="{pad_l - 10}" y="{y + 13}" text-anchor="end" '
            f'fill="var(--t2)" font-size="11" data-i18n="{i18n_key}">'
            f'{html.escape(label_zh)}</text>'
            f'<rect x="{pad_l}" y="{y}" width="{bw:.1f}" height="{bar_h}" rx="3" '
            f'fill="var(--accent)" />'
            f'<text x="{pad_l + bw + 8:.1f}" y="{y + 13}" '
            f'fill="var(--t1)" font-size="11">{ms:.2f} ms</text>'
        )
    return (
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="End-to-end wall time breakdown">'
        + "".join(rows)
        + "</svg>"
    )


def _build_sensitivity_section(gradients: Mapping[str, Any] | None) -> str:
    """Render an optional Zero-CDN SVG Parameter Sensitivity Ranking horizontal bar chart."""
    if not gradients:
        return ""
    items: list[tuple[str, float]] = []
    for k, v in gradients.items():
        if k in ("dS_df_max_abs", "n_freqs"):
            continue
        if isinstance(v, (int, float)) and np.isfinite(float(v)):
            items.append((str(k), abs(float(v))))
    if not items:
        return ""
    items.sort(key=lambda pair: pair[1], reverse=True)
    max_val = max((v for _, v in items), default=1.0)
    max_val = max(max_val, 1e-30)

    w = 760
    pad_l, bar_h, gap = 140, 20, 8
    max_bar_w = w - pad_l - 120
    h = 20 + len(items) * (bar_h + gap)
    rows: list[str] = []
    for idx, (label, val) in enumerate(items):
        y = 10 + idx * (bar_h + gap)
        bw = max((val / max_val) * max_bar_w, 2.0 if val > 0.0 else 0.0)
        rows.append(
            f'<text x="{pad_l - 10}" y="{y + 14}" text-anchor="end" '
            f'fill="var(--t2)" font-size="11">{html.escape(label)}</text>'
            f'<rect x="{pad_l}" y="{y}" width="{bw:.1f}" height="{bar_h}" rx="3" '
            f'fill="var(--int)" />'
            f'<text x="{pad_l + bw + 8:.1f}" y="{y + 14}" '
            f'fill="var(--t1)" font-size="11">{val:.3e}</text>'
        )
    svg = (
        f'<svg viewBox="0 0 {w} {h}" role="img" '
        f'aria-label="Parameter sensitivity ranking chart">'
        + "".join(rows)
        + "</svg>"
    )
    return (
        '\n  <section class="card panel">\n'
        '    <h2><span data-i18n="h_sens">参数伴随灵敏度排序（|dJ/dp|）</span>'
        f" {_term_tip('sens')}</h2>\n"
        f"    {svg}\n"
        "  </section>"
    )


def _build_hotspot_canvas_section(
    field_hotspots: tuple[np.ndarray, np.ndarray] | None,
) -> str:
    """Render an optional interactive Zero-CDN Canvas 3D rotatable field-hotspot viewer."""
    if field_hotspots is None:
        return ""
    pts_raw, val_raw = field_hotspots
    pts = np.asarray(pts_raw, dtype=np.float64).reshape(-1, 3)
    vals = np.asarray(val_raw, dtype=np.float64).ravel()
    if pts.shape[0] == 0 or pts.shape[0] != vals.size:
        return ""
    # Drop non-finite coordinates/values so JS array literals never emit nan/inf
    finite_mask = np.all(np.isfinite(pts), axis=1) & np.isfinite(vals)
    pts = pts[finite_mask]
    vals = vals[finite_mask]
    if pts.shape[0] == 0:
        return ""
    if pts.shape[0] > 800:
        idx = np.argsort(-vals)[:800]
        pts, vals = pts[idx], vals[idx]
    center = pts.mean(axis=0)
    span = max(float(np.max(np.abs(pts - center))), 1e-12)
    pn = (pts - center) / span
    vmin, vmax = float(np.min(vals)), float(np.max(vals))
    vspan = max(vmax - vmin, 1e-30)
    vn = (vals - vmin) / vspan
    js_pts = ",".join(
        f"[{pn[i, 0]:.4f},{pn[i, 1]:.4f},{pn[i, 2]:.4f},{vn[i]:.4f}]"
        for i in range(pn.shape[0])
    )
    return f"""
  <section class="card panel">
    <h2 data-i18n="h_hotspot">三维场热点视图（拖拽旋转，零外部 CDN Canvas）</h2>
    <canvas id="hsCanvas" width="760" height="300" style="width:100%;height:auto;
      background:var(--plot);border:1px solid var(--bezel);border-radius:6px;cursor:grab"></canvas>
    <script>
      (function() {{
        const DATA = [{js_pts}];
        const cv = document.getElementById("hsCanvas");
        if (!cv) return;
        const ctx = cv.getContext("2d");
        let yaw = 0.6, pitch = 0.35, dragging = false, lx = 0, ly = 0;
        function draw() {{
          ctx.clearRect(0, 0, cv.width, cv.height);
          const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
          const cx = cv.width * 0.5, cy0 = cv.height * 0.5;
          const scale = Math.min(cv.width, cv.height) * 0.42;
          const proj = DATA.map((p) => {{
            const x1 = cy * p[0] - sy * p[2], z1 = sy * p[0] + cy * p[2];
            const y2 = cp * p[1] - sp * z1, z2 = sp * p[1] + cp * z1;
            return [cx + x1 * scale, cy0 - y2 * scale, z2, p[3]];
          }});
          proj.sort((a, b) => a[2] - b[2]);
          for (const q of proj) {{
            const t = Math.max(0, Math.min(1, q[3]));
            const r = Math.round(77 + t * 178);
            const g = Math.round(157 - t * 60);
            const b = Math.round(255 - t * 200);
            ctx.fillStyle = `rgba(${{r}},${{g}},${{b}},${{(0.35 + 0.65 * t).toFixed(2)}})`;
            ctx.beginPath();
            ctx.arc(q[0], q[1], 2.0 + 3.5 * t, 0, Math.PI * 2);
            ctx.fill();
          }}
        }}
        cv.addEventListener("pointerdown", (e) => {{
          dragging = true; lx = e.clientX; ly = e.clientY;
        }});
        window.addEventListener("pointerup", () => {{ dragging = false; }});
        window.addEventListener("pointermove", (e) => {{
          if (!dragging) return;
          yaw += (e.clientX - lx) * 0.01;
          pitch += (e.clientY - ly) * 0.01;
          lx = e.clientX; ly = e.clientY;
          draw();
        }});
        draw();
      }})();
    </script>
  </section>"""


def _build_glossary_section() -> str:
    rows: list[str] = []
    for key, zh_name, _en_name, zh_desc, _en_desc in _GLOSSARY_TERMS:
        rows.append(
            f'<div class="gloss-item">'
            f'<dt data-i18n="g_t_{key}">{html.escape(zh_name)}</dt>'
            f'<dd data-i18n="g_d_{key}">{html.escape(zh_desc)}</dd>'
            f"</div>"
        )
    return (
        '\n  <details class="card panel glossary">\n'
        '    <summary data-i18n="h_glossary">术语说明（点击展开 / 收起）</summary>\n'
        '    <dl class="gloss-grid">\n      '
        + "\n      ".join(rows)
        + "\n    </dl>\n  </details>"
    )


def render_sweep_report_html(
    receipt: SolveReceipt,
    accounting: SweepAccounting,
    *,
    title: str = "rfauto-helm Sweep Report",
    baseline_wall_s: float | None = None,
    field_hotspots: tuple[np.ndarray, np.ndarray] | None = None,
    gradients: Mapping[str, Any] | None = None,
) -> str:
    """Render a self-contained Zero-CDN Loop Bench v3.1 dual-theme bilingual HTML report."""
    safe_title = html.escape(title)
    sparam_svg = _build_sparam_svg(receipt)
    timing_html = _build_timing_section(accounting)
    eff_grads: Mapping[str, Any] | None = gradients
    if eff_grads is None:
        raw_g = receipt.artifacts.get("gradients")
        if isinstance(raw_g, Mapping):
            eff_grads = raw_g
    sens_html = _build_sensitivity_section(eff_grads)
    hotspot_html = _build_hotspot_canvas_section(field_hotspots)
    glossary_html = _build_glossary_section()

    if baseline_wall_s is not None and baseline_wall_s > 0.0:
        speedup_val = f"{baseline_wall_s / max(accounting.t_total_e2e_s, 1e-9):.2f}x"
        speedup_html = f'<div class="kpi-val ok">{html.escape(speedup_val)}</div>'
    else:
        speedup_html = '<div class="kpi-val muted" data-i18n="v_no_base">无基线</div>'

    if accounting.e_max_db is not None:
        e_max_html = f'<div class="kpi-val ok">{accounting.e_max_db:.2f} dB</div>'
    else:
        e_max_html = '<div class="kpi-val muted" data-i18n="v_no_ref">无参考解</div>'

    safe_src = html.escape(receipt.s_params.source)
    safe_backend = html.escape(accounting.backend_name or receipt.engine_identity.engine)
    sym_key = "v_sym_yes" if accounting.is_complex_symmetric else "v_sym_no"
    sym_zh = "是（复对称 A^T = A）" if accounting.is_complex_symmetric else "否（非互易）"
    total_ms_str = f"{accounting.t_total_e2e_s * 1000.0:.2f}"

    import json as _json

    zh_dict: dict[str, str] = {
        "hdr_badge": "零外部 CDN · 原始物理输出",
        "opt_dark": "Bench Dark（深色台）",
        "opt_light": "Lab Paper（浅色纸）",
        "lang_btn": "EN",
        "k_total": "端到端总耗时",
        "k_speed": "实测加速比",
        "k_anchor": "锚点数 / 频点数",
        "k_skip": "变分跳过数",
        "k_err": "最坏复数误差 E_max_dB",
        "v_no_base": "无基线",
        "v_no_ref": "无参考解",
        "h_sparam": "S 参数幅值响应（原始物理输出，零静默无源强制）",
        "h_time": "端到端分项墙钟总账",
        "t_asm": "矩阵组装",
        "t_equ": "对角均衡",
        "t_fac": "锚点分解",
        "t_dft": "降阶草算",
        "t_ver": "变分核验",
        "t_itr": "迭代精修",
        "timing_only_total": (
            f"本次运行仅记录了端到端总耗时（{total_ms_str} ms），"
            "未拆分各子阶段墙钟耗时，已隐藏空柱状图以避免误导。"
        ),
        "h_sens": "参数伴随灵敏度排序（|dJ/dp|）",
        "h_hotspot": "三维场热点视图（拖拽旋转，零外部 CDN Canvas）",
        "h_meta": "求解与数值门禁元数据",
        "m_be": "后端",
        "m_sym": "互易复对称",
        "m_sub": "PEC/PMC 奇偶模折叠",
        "m_res": "最大外层相对残差",
        "m_var": "最大变分绝对修正",
        "m_fsm": "Roofline 熔断 / 直通",
        "v_sym_yes": "是（复对称 A^T = A）",
        "v_sym_no": "否（非互易）",
        "v_sub_unit": " 个子空间",
        "h_glossary": "术语说明（点击展开 / 收起）",
        "footer_note": (
            "由 rfauto-helm 生成 · 纯确定性频域电磁求解器 · 零外部 CDN · "
            "原始物理输出未做静默无源强制"
        ),
    }
    en_dict: dict[str, str] = {
        "hdr_badge": "Zero-CDN · Raw Physics",
        "opt_dark": "Bench Dark",
        "opt_light": "Lab Paper",
        "lang_btn": "中文",
        "k_total": "End-to-End Time",
        "k_speed": "Measured Speedup",
        "k_anchor": "Anchors / Freqs",
        "k_skip": "Variational Skips",
        "k_err": "Worst Complex Error (E_max_dB)",
        "v_no_base": "No baseline",
        "v_no_ref": "No ref",
        "h_sparam": (
            "S-Parameter Magnitude (raw physical output, zero silent passivity enforcement)"
        ),
        "h_time": "Itemized End-to-End Wall-Time Breakdown",
        "t_asm": "Assemble",
        "t_equ": "Equilibrate",
        "t_fac": "Anchor LU",
        "t_dft": "Draft",
        "t_ver": "Verify",
        "t_itr": "GCRO-DR",
        "timing_only_total": (
            f"Only total wall-clock time ({total_ms_str} ms) was recorded for this run; "
            "per-stage timings were omitted to avoid misleading 0.00 ms bars."
        ),
        "h_sens": "Parameter Adjoint Sensitivity Ranking (|dJ/dp|)",
        "h_hotspot": "3D Field-Hotspot Explorer (drag to rotate, zero-CDN Canvas)",
        "h_meta": "Solver & Numerical Gate Metadata",
        "m_be": "Backend",
        "m_sym": "Reciprocal Symmetry",
        "m_sub": "PEC/PMC Parity Folding",
        "m_res": "Max Outer Rel. Residual",
        "m_var": "Max Variational Correction",
        "m_fsm": "Roofline Fuses / Passthroughs",
        "v_sym_yes": "Yes (A^T = A)",
        "v_sym_no": "No (Non-reciprocal)",
        "v_sub_unit": " subspace" if accounting.n_subspaces == 1 else " subspaces",
        "h_glossary": "Glossary (click to expand / collapse)",
        "footer_note": (
            "Generated by rfauto-helm · Pure deterministic frequency-domain EM solver · "
            "Zero external CDN · Raw physics without silent passivity enforcement"
        ),
    }
    for key, zh_name, en_name, zh_desc, en_desc in _GLOSSARY_TERMS:
        zh_dict[f"tip_{key}"] = f"{zh_name}：{zh_desc}"
        en_dict[f"tip_{key}"] = f"{en_name}: {en_desc}"
        zh_dict[f"g_t_{key}"] = zh_name
        en_dict[f"g_t_{key}"] = en_name
        zh_dict[f"g_d_{key}"] = zh_desc
        en_dict[f"g_d_{key}"] = en_desc

    i18n_json = _json.dumps({"zh": zh_dict, "en": en_dict}, ensure_ascii=False, allow_nan=False)

    return f"""<!DOCTYPE html>
<html lang="zh" data-theme="dark">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<meta http-equiv="Content-Security-Policy" content="default-src 'self' 'unsafe-inline'" />
<title>{safe_title}</title>
<style>
  :root, [data-theme="dark"] {{
    color-scheme: dark;
    --canvas: #0B0F16;
    --surface: #121924;
    --raised: #1A2331;
    --plot: #070A10;
    --bezel: #2B384B;
    --t1: #EEF3F9;
    --t2: #A9B6C8;
    --t3: #8C9BB1;
    --accent: #FB923C;
    --int: #4D9DFF;
    --pass: #3DD68C;
    --s11: #F7E54A;
    --s22: #FF8A4C;
    --s21: #5CBCF5;
    --s12: #7BA6FF;
  }}
  [data-theme="light"] {{
    color-scheme: light;
    --canvas: #F1F3F6;
    --surface: #FFFFFF;
    --raised: #F5F7FA;
    --plot: #FFFFFF;
    --bezel: #D4DCE6;
    --t1: #0F141B;
    --t2: #48546A;
    --t3: #5E6B79;
    --accent: #EA580C;
    --int: #1565D8;
    --pass: #0B6E46;
    --s11: #8A7600;
    --s22: #D25A00;
    --s21: #1B82C2;
    --s12: #006DAA;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 20px; background: var(--canvas); color: var(--t1);
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  }}
  .wrap {{ max-width: 980px; margin: 0 auto; }}
  header {{
    display: flex; justify-content: space-between; align-items: center; gap: 12px;
    border-bottom: 1px solid var(--bezel); padding-bottom: 12px; margin-bottom: 18px;
    flex-wrap: wrap;
  }}
  .brand {{ border-left: 4px solid var(--accent); padding-left: 12px; }}
  .brand h1 {{ margin: 0; font-size: 20px; }}
  .brand small {{ color: var(--t3); display: block; margin-top: 2px; }}
  .controls {{ display: flex; gap: 8px; align-items: center; }}
  button, select {{
    background: var(--raised); color: var(--t1); border: 1px solid var(--bezel);
    border-radius: 6px; padding: 6px 10px; font-size: 12px; cursor: pointer;
  }}
  select option {{ background: var(--raised); color: var(--t1); }}
  .kpis {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
    gap: 10px; margin-bottom: 16px;
  }}
  .card {{
    background: var(--surface); border: 1px solid var(--bezel);
    border-radius: 8px; padding: 14px;
  }}
  .kpi-label {{
    color: var(--t3); font-size: 11px; margin-bottom: 4px;
    display: flex; align-items: center; gap: 5px;
  }}
  .kpi-val {{ font-size: 20px; font-weight: 600; color: var(--accent); }}
  .kpi-val.ok {{ color: var(--pass); }}
  .kpi-val.muted {{ color: var(--t3); font-size: 15px; font-weight: 500; }}
  .panel {{ margin-bottom: 16px; }}
  .panel h2 {{
    margin: 0 0 10px 0; font-size: 14px; color: var(--t2);
    display: flex; align-items: center; gap: 6px;
  }}
  .term-tip {{
    display: inline-flex; align-items: center; justify-content: center;
    width: 15px; height: 15px; border-radius: 50%;
    border: 1px solid var(--bezel); background: var(--raised); color: var(--t2);
    font-size: 10px; font-weight: 600; cursor: help; flex-shrink: 0;
  }}
  .term-tip:hover, .term-tip:focus-visible {{
    border-color: var(--accent); color: var(--accent); outline: none;
  }}
  .timing-note {{
    padding: 12px; border: 1px dashed var(--bezel); border-radius: 6px;
    background: var(--plot); color: var(--t2); font-size: 12px; line-height: 1.5;
  }}
  svg {{ width: 100%; height: auto; display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--bezel); }}
  th {{ color: var(--t3); font-weight: 500; width: 42%; }}
  .th-wrap {{ display: inline-flex; align-items: center; gap: 5px; }}
  .glossary summary {{
    cursor: pointer; font-size: 13px; font-weight: 600; color: var(--t2);
    list-style-position: inside;
  }}
  .gloss-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 10px 16px; margin: 12px 0 0 0;
  }}
  .gloss-item dt {{ font-size: 12px; font-weight: 600; color: var(--t1); margin-bottom: 2px; }}
  .gloss-item dd {{ margin: 0; font-size: 11px; line-height: 1.5; color: var(--t2); }}
  footer {{
    margin-top: 12px; padding-top: 10px; border-top: 1px solid var(--bezel);
    color: var(--t3); font-size: 11px; text-align: center;
  }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <h1>{safe_title}</h1>
      <small>
        rfauto-helm · Apache-2.0 · <span data-i18n="hdr_badge">零外部 CDN · 原始物理输出</span>
        · {safe_src}
      </small>
    </div>
    <div class="controls">
      <select id="themeSel" aria-label="Theme">
        <option value="dark" data-i18n="opt_dark">Bench Dark（深色台）</option>
        <option value="light" data-i18n="opt_light">Lab Paper（浅色纸）</option>
      </select>
      <button id="langBtn" type="button" data-i18n="lang_btn">EN</button>
    </div>
  </header>

  <section class="kpis">
    <div class="card"><div class="kpi-label"><span data-i18n="k_total">端到端总耗时</span></div>
      <div class="kpi-val">{accounting.t_total_e2e_s * 1000.0:.2f} ms</div></div>
    <div class="card"><div class="kpi-label"><span data-i18n="k_speed">实测加速比</span></div>
      {speedup_html}</div>
    <div class="card"><div class="kpi-label">
      <span data-i18n="k_anchor">锚点数 / 频点数</span> {_term_tip("anchor")}</div>
      <div class="kpi-val">{accounting.n_anchors} / {accounting.n_freqs}</div></div>
    <div class="card"><div class="kpi-label">
      <span data-i18n="k_skip">变分跳过数</span> {_term_tip("skip")}</div>
      <div class="kpi-val ok">{accounting.n_variational_skips}</div></div>
    <div class="card"><div class="kpi-label">
      <span data-i18n="k_err">最坏复数误差 E_max_dB</span> {_term_tip("emax")}</div>
      {e_max_html}</div>
  </section>

  <section class="card panel">
    <h2 data-i18n="h_sparam">S 参数幅值响应（原始物理输出，零静默无源强制）</h2>
    {sparam_svg}
  </section>

  <section class="card panel">
    <h2 data-i18n="h_time">端到端分项墙钟总账</h2>
    {timing_html}
  </section>{sens_html}
  {hotspot_html}

  <section class="card panel">
    <h2 data-i18n="h_meta">求解与数值门禁元数据</h2>
    <table>
      <tr><th><span class="th-wrap"><span data-i18n="m_be">后端</span></span></th>
        <td>{safe_backend}</td></tr>
      <tr><th><span class="th-wrap"><span data-i18n="m_sym">互易复对称</span>
        {_term_tip("sym")}</span></th>
        <td data-i18n="{sym_key}">{html.escape(sym_zh)}</td></tr>
      <tr><th><span class="th-wrap"><span data-i18n="m_sub">PEC/PMC 奇偶模折叠</span>
        {_term_tip("fold")}</span></th>
        <td>{accounting.n_subspaces}<span data-i18n="v_sub_unit"> 个子空间</span></td></tr>
      <tr><th><span class="th-wrap"><span data-i18n="m_res">最大外层相对残差</span>
        {_term_tip("res")}</span></th>
        <td>{accounting.max_rel_residual:.3e}</td></tr>
      <tr><th><span class="th-wrap"><span data-i18n="m_var">最大变分绝对修正</span></span></th>
        <td>{accounting.max_var_correction:.3e}</td></tr>
      <tr><th><span class="th-wrap"><span data-i18n="m_fsm">Roofline 熔断 / 直通</span>
        {_term_tip("fsm")}</span></th>
        <td>{accounting.n_fsm_fuses} / {accounting.n_passthroughs}</td></tr>
    </table>
  </section>{glossary_html}

  <footer data-i18n="footer_note">
    由 rfauto-helm 生成 · 纯确定性频域电磁求解器 · 零外部 CDN · 原始物理输出未做静默无源强制
  </footer>
</div>
<script>
  const I18N = {i18n_json};
  let lang = "zh";
  document.getElementById("themeSel").addEventListener("change", (e) => {{
    document.documentElement.setAttribute("data-theme", e.target.value);
  }});
  document.getElementById("langBtn").addEventListener("click", () => {{
    lang = lang === "zh" ? "en" : "zh";
    document.documentElement.setAttribute("lang", lang);
    const dict = I18N[lang];
    document.querySelectorAll("[data-i18n]").forEach((el) => {{
      const k = el.getAttribute("data-i18n");
      if (k && dict[k]) el.textContent = dict[k];
    }});
    document.querySelectorAll("[data-i18n-title]").forEach((el) => {{
      const k = el.getAttribute("data-i18n-title");
      if (k && dict[k]) {{
        el.setAttribute("title", dict[k]);
        el.setAttribute("aria-label", dict[k]);
      }}
    }});
  }});
</script>
</body>
</html>
"""


def write_sweep_report_html(
    path: str | Path,
    receipt: SolveReceipt,
    accounting: SweepAccounting,
    *,
    title: str = "rfauto-helm Sweep Report",
    baseline_wall_s: float | None = None,
    field_hotspots: tuple[np.ndarray, np.ndarray] | None = None,
    gradients: Mapping[str, Any] | None = None,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        render_sweep_report_html(
            receipt,
            accounting,
            title=title,
            baseline_wall_s=baseline_wall_s,
            field_hotspots=field_hotspots,
            gradients=gradients,
        ),
        encoding="utf-8",
    )
    return target


__all__ = ["render_sweep_report_html", "write_sweep_report_html"]
