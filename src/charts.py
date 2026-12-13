"""SVG-to-PNG chart helpers for the MFE411TC Case 2 report."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from typing import Dict, Any, List
import numpy as np


def _svg_to_png(svg_content: str, png_path: str) -> None:
    soffice = shutil.which("soffice") or "/opt/homebrew/bin/soffice"
    pdftoppm = shutil.which("pdftoppm") or "/opt/homebrew/bin/pdftoppm"
    os.makedirs(os.path.dirname(png_path), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        svg_file = os.path.join(tmpdir, "chart.svg")
        with open(svg_file, "w", encoding="utf-8") as f:
            f.write(svg_content)
        subprocess.run(
            [
                soffice,
                "--headless",
                f"-env:UserInstallation=file://{tmpdir}/lo_prof",
                "--convert-to",
                "pdf",
                "--outdir",
                tmpdir,
                svg_file,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        pdf_file = os.path.join(tmpdir, "chart.pdf")
        prefix = os.path.join(tmpdir, "page")
        subprocess.run(
            [pdftoppm, "-png", "-r", "220", "-singlefile", pdf_file, prefix],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        shutil.copyfile(prefix + ".png", png_path)


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _short_feat(name: str) -> str:
    mapping = {
        "Use times of CF2-B grinding disc": "CF2-B Disk Usage",
        "Times of using TFT-B grinding disk": "TFT-B Disk Usage",
        "Use times of CF2-A grinding disc": "CF2-A Disk Usage",
        "Times of using TFT-A grinding disk": "TFT-A Disk Usage",
        "TFT grinding pressure": "TFT Grinding Press.",
        "CF2 grinding pressure": "CF2 Grinding Press.",
        "Down Feeding knife pressure": "Down Feeding Knife",
        "Inlet downwind knife pressure": "Inlet Downwind Knife",
        "Downwind knife 1 pressure": "Downwind Knife 1",
        "TFT grinding length compensation value": "TFT Length Comp.",
        "CF2 grinding length compensation value": "CF2 Length Comp.",
        "Inlet wind blade pressure": "Inlet Wind Blade",
        "Downwind knife 4 pressure": "Downwind Knife 4",
        "Wind blade 4 pressure": "Wind Blade 4",
        "Upper water knife 2 Pressure": "Upper Water Knife 2",
        "CF2 grinding press-in volume": "CF2 Press-in Vol.",
        "Vacuum the arm after grinding": "Arm Vacuum",
        "Wind blade 3 pressure": "Wind Blade 3",
        "TFT grinding speed": "TFT Grinding Speed",
    }
    return mapping.get(name, name[:22])


def generate_fig1_audit_and_correlations(audit: Dict[str, Any], out_png: str) -> None:
    """Fig 1: Left = Raw vs Deduplicated Class Audit; Right = Top-10 Univariate |r_Y|."""
    W, H = 960, 405
    # Left panel: Raw (2798) vs Deduplicated (2556) breakdown
    l_ml, l_mt, l_w, l_h = 68, 76, 360, 260
    ymax = 3000.0

    def lsy(v: float) -> float:
        return l_mt + l_h - (v / ymax) * l_h

    l_grid = []
    for tv in [0, 750, 1500, 2250, 3000]:
        y = lsy(tv)
        l_grid.append(
            f'<line x1="{l_ml}" y1="{y:.1f}" x2="{l_ml + l_w}" y2="{y:.1f}" stroke="#E2E8F0" stroke-width="1"/>'
            f'<text x="{l_ml - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="10.5" fill="#475569">{tv}</text>'
        )

    # Raw: 2051 Y=0, 747 Y=1 (242 dups included); Dedup: 1857 Y=0, 699 Y=1
    raw_neg, raw_pos = 2051, 747
    ded_neg, ded_pos = audit["class_balance"]["normal_0"], audit["class_balance"]["defect_1"]
    dups = audit["exact_duplicates_removed"]
    bars = [
        ("Raw Extract\n(N=2,798)", raw_neg, raw_pos, dups, "#DC2626"),
        ("Deduplicated\n(N=2,556)", ded_neg, ded_pos, 0, "#0F766E"),
    ]
    l_bars = []
    for i, (lbl, neg, pos, d_cnt, accent) in enumerate(bars):
        cx = l_ml + (i + 0.5) * (l_w / 2.0)
        bw = 74
        y_neg = lsy(neg)
        y_tot = lsy(neg + pos)
        l_bars.append(
            f'<rect x="{cx - bw/2:.1f}" y="{y_neg:.1f}" width="{bw}" height="{l_mt + l_h - y_neg:.1f}" fill="#1E3A8A"/>'
            f'<text x="{cx:.1f}" y="{(y_neg + l_mt + l_h)/2 + 4:.1f}" text-anchor="middle" font-size="10.5" font-weight="bold" fill="#FFFFFF">Y=0: {neg}</text>'
            f'<rect x="{cx - bw/2:.1f}" y="{y_tot:.1f}" width="{bw}" height="{y_neg - y_tot:.1f}" fill="#D97706"/>'
            f'<text x="{cx:.1f}" y="{(y_tot + y_neg)/2 + 4:.1f}" text-anchor="middle" font-size="10" font-weight="bold" fill="#FFFFFF">Y=1: {pos}</text>'
            f'<text x="{cx:.1f}" y="{y_tot - 8:.1f}" text-anchor="middle" font-size="10.5" font-weight="bold" fill="{accent}">{"Includes 242 Dups" if d_cnt else "Clean (27.35% Y=1)"}</text>'
            f'<text x="{cx:.1f}" y="{l_mt + l_h + 18}" text-anchor="middle" font-size="10.5" fill="#1E293B">{lbl.splitlines()[0]}</text>'
            f'<text x="{cx:.1f}" y="{l_mt + l_h + 32}" text-anchor="middle" font-size="10" fill="#64748B">{lbl.splitlines()[1]}</text>'
        )

    # Right panel: Top-10 non-redundant features by |r_Y|
    non_red = [
        f for f in audit["feature_stats"]
        if f["feature"] not in {"TFT grinding times", "CF2 Grinding speed", "Up Feeding knife pressure", "Down water knife 2 Pressure"}
    ][:10]
    r_ml, r_mt, r_w, r_h = 605, 76, 290, 260
    max_r = 0.65
    row_h = r_h / len(non_red)
    r_bars = []
    for i, item in enumerate(non_red):
        y = r_mt + i * row_h + 3
        bh = row_h - 7
        bw = (item["abs_r_Y"] / max_r) * r_w
        fill = "#0F766E" if "disk" in item["feature"].lower() or "disc" in item["feature"].lower() else "#1E3A8A"
        r_bars.append(
            f'<text x="{r_ml - 8}" y="{y + bh/2 + 4:.1f}" text-anchor="end" font-size="10" fill="#1E293B">{_esc(_short_feat(item["feature"]))}</text>'
            f'<rect x="{r_ml}" y="{y:.1f}" width="{max(2.0, bw):.1f}" height="{bh:.1f}" fill="{fill}" rx="2"/>'
            f'<text x="{r_ml + bw + 6:.1f}" y="{y + bh/2 + 4:.1f}" font-size="9.8" font-weight="bold" fill="{fill}">r={item["r_Y"]:+.3f}</text>'
        )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <rect width="{W}" height="{H}" fill="#FFFFFF"/>
  <text x="28" y="28" font-family="Helvetica, Arial, sans-serif" font-size="15.5" font-weight="bold" fill="#0F172A">Case 2 (Production Cut) Data Audit &amp; Univariate Defect Correlations</text>
  <text x="28" y="54" font-family="Helvetica, Arial, sans-serif" font-size="12" font-weight="bold" fill="#334155">(A) Pre-Split Deduplication &amp; Class Balance</text>
  <text x="480" y="54" font-family="Helvetica, Arial, sans-serif" font-size="12" font-weight="bold" fill="#334155">(B) Top-10 Non-Redundant Factors by |r_Y|</text>
  {"".join(l_grid)}
  <line x1="{l_ml}" y1="{l_mt + l_h}" x2="{l_ml + l_w}" y2="{l_mt + l_h}" stroke="#94A3B8" stroke-width="1.2"/>
  {"".join(l_bars)}
  <line x1="{r_ml}" y1="{r_mt}" x2="{r_ml}" y2="{r_mt + r_h}" stroke="#94A3B8" stroke-width="1.2"/>
  {"".join(r_bars)}
  <text x="{r_ml}" y="{H - 14}" font-size="9.8" fill="#64748B">Teal = Grinding Disk Wear Counters; Navy = Process Pressure/Compensation</text>
</svg>'''
    _svg_to_png(svg, out_png)


def generate_fig2_model_cv_and_curves(
    cv_models: Dict[str, Any],
    curves: Dict[str, Dict[str, List[float]]],
    out_png: str,
) -> None:
    """Fig 2: Left = 10-Fold CV ROC-AUC / PR-AUC / F1; Right = Holdout ROC & PR Curves (legends drawn last)."""
    W, H = 960, 415
    keys = ["L2_Logistic", "Decision_Tree", "Random_Forest", "HistGBDT"]
    disp = ["L2 Logistic", "CART Tree", "Random Forest", "HistGBDT (Prop.)"]

    # Left panel: 10-Fold CV grouped bars
    l_ml, l_mt, l_w, l_h = 56, 76, 385, 260

    def lsy(v: float) -> float:
        return l_mt + l_h - v * l_h

    l_grid = []
    for tv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        y = lsy(tv)
        l_grid.append(
            f'<line x1="{l_ml}" y1="{y:.1f}" x2="{l_ml + l_w}" y2="{y:.1f}" stroke="#E2E8F0" stroke-width="1"/>'
            f'<text x="{l_ml - 7}" y="{y + 4:.1f}" text-anchor="end" font-size="10" fill="#475569">{tv:.1f}</text>'
        )

    l_bars = []
    step = l_w / len(keys)
    bw = 21
    for i, k in enumerate(keys):
        cx = l_ml + step * (i + 0.5)
        roc = cv_models[k]["cv_roc_auc_mean"]
        pr = cv_models[k]["cv_pr_auc_mean"]
        f1 = cv_models[k]["cv_f1_mean"]
        vals = [(roc, "#1E3A8A", -1), (pr, "#0F766E", 0), (f1, "#D97706", 1)]
        for v, col, off in vals:
            x = cx + off * (bw + 3) - bw / 2
            y = lsy(v)
            l_bars.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw}" height="{l_mt + l_h - y:.1f}" fill="{col}" rx="2"/>'
                f'<text x="{x + bw/2:.1f}" y="{y - 4:.1f}" text-anchor="middle" font-size="8.6" font-weight="bold" fill="{col}">{v:.3f}</text>'
            )
        l_bars.append(f'<text x="{cx:.1f}" y="{l_mt + l_h + 18}" text-anchor="middle" font-size="9.8" fill="#1E293B">{disp[i]}</text>')

    # Right panels: ROC (top/left sub) & PR (right sub)
    palette = {
        "L2_Logistic": ("#64748B", "L2 Logistic"),
        "Decision_Tree": ("#D97706", "CART Tree"),
        "Random_Forest": ("#2563EB", "Random Forest"),
        "HistGBDT": ("#0F766E", "HistGBDT"),
    }

    def _sub_plot(x0: float, y0: float, pw: float, ph: float, xkey: str, ykey: str, title: str, xlabel: str, ylabel: str, diag: bool) -> str:
        grid = []
        for tv in [0.0, 0.25, 0.50, 0.75, 1.0]:
            gx = x0 + tv * pw
            gy = y0 + ph - tv * ph
            grid.append(
                f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + pw}" y2="{gy:.1f}" stroke="#E2E8F0" stroke-width="0.9"/>'
                f'<text x="{x0 - 5}" y="{gy + 3:.1f}" text-anchor="end" font-size="8.8" fill="#64748B">{tv:.2f}</text>'
                f'<text x="{gx:.1f}" y="{y0 + ph + 13}" text-anchor="middle" font-size="8.8" fill="#64748B">{tv:.2f}</text>'
            )
        diag_line = f'<line x1="{x0}" y1="{y0 + ph}" x2="{x0 + pw}" y2="{y0}" stroke="#CBD5E1" stroke-dasharray="4,3"/>' if diag else ""
        lines = []
        for k in keys:
            col, _ = palette[k]
            xs = curves[k][xkey]
            ys = curves[k][ykey]
            pts = " ".join(f"{x0 + xs[idx]*pw:.1f},{y0 + ph - ys[idx]*ph:.1f}" for idx in range(len(xs)))
            sw = "2.3" if k == "HistGBDT" else "1.5"
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}" points="{pts}"/>')

        # Draw legend AFTER polylines in bottom-left/bottom-right empty whitespace
        lx = x0 + pw - 134 if diag else x0 + 8
        ly = y0 + ph - 74
        leg = [f'<rect x="{lx}" y="{ly}" width="128" height="66" fill="#FFFFFF" fill-opacity="0.94" stroke="#CBD5E1" rx="3"/>']
        for idx, k in enumerate(keys):
            col, nm = palette[k]
            score = cv_models[k]["holdout"]["roc_auc"] if diag else cv_models[k]["holdout"]["pr_auc"]
            yy = ly + 13 + idx * 14
            leg.append(
                f'<line x1="{lx + 6}" y1="{yy}" x2="{lx + 18}" y2="{yy}" stroke="{col}" stroke-width="2.2"/>'
                f'<text x="{lx + 22}" y="{yy + 3}" font-size="8.2" fill="#1E293B">{nm} ({score:.3f})</text>'
            )
        return (
            f'<text x="{x0 + pw/2:.1f}" y="{y0 - 8}" text-anchor="middle" font-size="11" font-weight="bold" fill="#334155">{title}</text>'
            + "".join(grid)
            + diag_line
            + f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#94A3B8" stroke-width="1"/>'
            + "".join(lines)
            + "".join(leg)
            + f'<text x="{x0 + pw/2:.1f}" y="{y0 + ph + 28}" text-anchor="middle" font-size="9.5" fill="#475569">{xlabel}</text>'
        )

    roc_svg = _sub_plot(490, 76, 200, 260, "fpr", "tpr", "(B) Holdout ROC Curve", "False Positive Rate", "TPR", True)
    pr_svg = _sub_plot(735, 76, 200, 260, "recall", "precision", "(C) Holdout PR Curve", "Recall (Defect Detection)", "Precision", False)

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <rect width="{W}" height="{H}" fill="#FFFFFF"/>
  <text x="28" y="28" font-family="Helvetica, Arial, sans-serif" font-size="15.5" font-weight="bold" fill="#0F172A">10-Fold Stratified CV Benchmark &amp; Holdout Discrimination Curves (N=511)</text>
  <text x="{l_ml}" y="54" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="bold" fill="#334155">(A) 10-Fold Stratified CV Performance (19 Non-Redundant Params)</text>
  {"".join(l_grid)}
  <line x1="{l_ml}" y1="{l_mt + l_h}" x2="{l_ml + l_w}" y2="{l_mt + l_h}" stroke="#94A3B8" stroke-width="1.2"/>
  {"".join(l_bars)}
  <rect x="{l_ml + 50}" y="{H - 22}" width="10" height="10" fill="#1E3A8A"/>
  <text x="{l_ml + 64}" y="{H - 13}" font-size="9.8" fill="#334155">ROC-AUC</text>
  <rect x="{l_ml + 140}" y="{H - 22}" width="10" height="10" fill="#0F766E"/>
  <text x="{l_ml + 154}" y="{H - 13}" font-size="9.8" fill="#334155">PR-AUC</text>
  <rect x="{l_ml + 225}" y="{H - 22}" width="10" height="10" fill="#D97706"/>
  <text x="{l_ml + 239}" y="{H - 13}" font-size="9.8" fill="#334155">F1-Score (t=0.50)</text>
  {roc_svg}
  {pr_svg}
</svg>'''
    _svg_to_png(svg, out_png)


def generate_fig3_key_factor_attribution(
    single_imp: List[Dict[str, Any]],
    group_imp: List[Dict[str, Any]],
    out_png: str,
) -> None:
    """Fig 3: Left = Top-10 Single Raw Parameter Permutation Drop; Right = 6-Subsystem Group Drop."""
    W, H = 960, 415
    top10 = single_imp[:10]
    max_s = max(0.05, float(np.ceil(top10[0]["roc_auc_drop"] * 20.0) / 20.0))

    l_ml, l_mt, l_w, l_h = 158, 76, 265, 275
    l_bars = []
    row_h = l_h / len(top10)
    for i, item in enumerate(top10):
        y = l_mt + i * row_h + 4
        bh = row_h - 8
        bw = (max(0.0, item["roc_auc_drop"]) / max_s) * l_w
        fill = "#0F766E" if ("disk" in item["feature"].lower() or "disc" in item["feature"].lower()) else "#1E3A8A"
        l_bars.append(
            f'<text x="{l_ml - 8}" y="{y + bh/2 + 4:.1f}" text-anchor="end" font-size="9.8" fill="#1E293B">{_esc(_short_feat(item["feature"]))}</text>'
            f'<rect x="{l_ml}" y="{y:.1f}" width="{max(2.0, bw):.1f}" height="{bh:.1f}" fill="{fill}" rx="2"/>'
            f'<text x="{l_ml + bw + 5:.1f}" y="{y + bh/2 + 4:.1f}" font-size="9.5" font-weight="bold" fill="{fill}">-{item["roc_auc_drop"]:.4f}</text>'
        )

    # Right panel: 6 process subsystems
    r_ml, r_mt, r_w, r_h = 665, 76, 225, 275
    max_g = max(0.05, float(np.ceil(group_imp[0]["roc_auc_drop"] * 10.0) / 10.0))
    r_bars = []
    g_row_h = r_h / len(group_imp)
    short_sub = {
        "B-Side Grinding Disk Wear (TFT-B, CF2-B)": "B-Side Grinding Disks (2)",
        "A-Side Grinding Disk Wear (TFT-A, CF2-A)": "A-Side Grinding Disks (2)",
        "Air/Water/Feeding Knife Cleaning Pressures (8 vars)": "Air/Water Knife Pressures (8)",
        "Grinding Pressure & Length Comp (5 vars)": "Grinding Press. & Comp. (5)",
        "Post-Grinding Arm Vacuum (1 var)": "Post-Grinding Vacuum (1)",
        "Grinding Wheel Speed (1 var)": "Grinding Wheel Speed (1)",
    }
    for i, item in enumerate(group_imp):
        y = r_mt + i * g_row_h + 7
        bh = g_row_h - 14
        bw = (max(0.0, item["roc_auc_drop"]) / max_g) * r_w
        fill = "#DC2626" if i == 0 else ("#0F766E" if i == 1 else "#1E3A8A")
        lbl = short_sub.get(item["subsystem"], item["subsystem"][:28])
        r_bars.append(
            f'<text x="{r_ml - 8}" y="{y + bh/2 + 4:.1f}" text-anchor="end" font-size="10" fill="#1E293B">{_esc(lbl)}</text>'
            f'<rect x="{r_ml}" y="{y:.1f}" width="{max(2.0, bw):.1f}" height="{bh:.1f}" fill="{fill}" rx="3"/>'
            f'<text x="{r_ml + bw + 5:.1f}" y="{y + bh/2 + 4:.1f}" font-size="9.8" font-weight="bold" fill="{fill}">-{item["roc_auc_drop"]:.4f}</text>'
        )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <rect width="{W}" height="{H}" fill="#FFFFFF"/>
  <text x="28" y="28" font-family="Helvetica, Arial, sans-serif" font-size="15.5" font-weight="bold" fill="#0F172A">Key Process Factor Attribution: Single Parameters &amp; Collinear Subsystems</text>
  <text x="28" y="54" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="bold" fill="#334155">(A) Top-10 Single-Feature Permutation Drop (Holdout ROC-AUC)</text>
  <text x="485" y="54" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="bold" fill="#334155">(B) Collinearity-Clustered Subsystem Importance</text>
  <line x1="{l_ml}" y1="{l_mt}" x2="{l_ml}" y2="{l_mt + l_h}" stroke="#94A3B8" stroke-width="1.2"/>
  {"".join(l_bars)}
  <line x1="{r_ml}" y1="{r_mt}" x2="{r_ml}" y2="{r_mt + r_h}" stroke="#94A3B8" stroke-width="1.2"/>
  {"".join(r_bars)}
  <text x="28" y="{H - 14}" font-size="9.8" fill="#64748B">Joint subsystem permutation prevents collinearity dilution across correlated A/B grinding disks and knife pressure sensors.</text>
</svg>'''
    _svg_to_png(svg, out_png)


def generate_fig4_window_and_robustness(
    windows: Dict[str, List[Dict[str, Any]]],
    leakage_audit: Dict[str, Any],
    robustness: List[Dict[str, Any]],
    out_png: str,
) -> None:
    """Fig 4: Left = Empirical Defect Rate across B-Side Disk Usage Bands; Right = Noise Robustness & Leakage Audit."""
    W, H = 960, 410
    cf2b = windows["CF2-B"]
    tftb = windows["TFT-B"]
    bands = [b["band"] for b in cf2b]

    # Left panel
    l_ml, l_mt, l_w, l_h = 62, 76, 395, 260
    ymax = 100.0

    def lsy(v: float) -> float:
        return l_mt + l_h - (v / ymax) * l_h

    l_grid = []
    for tv in [0, 25, 50, 75, 100]:
        y = lsy(tv)
        l_grid.append(
            f'<line x1="{l_ml}" y1="{y:.1f}" x2="{l_ml + l_w}" y2="{y:.1f}" stroke="#E2E8F0" stroke-width="1"/>'
            f'<text x="{l_ml - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="10" fill="#475569">{tv}%</text>'
        )

    l_bars = []
    step = l_w / len(bands)
    bw = 26
    for i, b in enumerate(bands):
        cx = l_ml + step * (i + 0.5)
        v1 = cf2b[i]["defect_rate_pct"]
        v2 = tftb[i]["defect_rate_pct"]
        y1, y2 = lsy(v1), lsy(v2)
        l_bars.append(
            f'<rect x="{cx - bw - 2:.1f}" y="{y1:.1f}" width="{bw}" height="{l_mt + l_h - y1:.1f}" fill="#1E3A8A" rx="2"/>'
            f'<text x="{cx - bw/2 - 2:.1f}" y="{y1 - 5:.1f}" text-anchor="middle" font-size="9" font-weight="bold" fill="#1E3A8A">{v1:.1f}%</text>'
            f'<rect x="{cx + 2:.1f}" y="{y2:.1f}" width="{bw}" height="{l_mt + l_h - y2:.1f}" fill="#0F766E" rx="2"/>'
            f'<text x="{cx + bw/2 + 2:.1f}" y="{y2 - 5:.1f}" text-anchor="middle" font-size="9" font-weight="bold" fill="#0F766E">{v2:.1f}%</text>'
            f'<text x="{cx:.1f}" y="{l_mt + l_h + 18}" text-anchor="middle" font-size="10" fill="#1E293B">{b}</text>'
        )

    # Replacement threshold line at 60k boundary (between index 2 and 3)
    thr_x = l_ml + step * 3.0
    l_thr = (
        f'<line x1="{thr_x:.1f}" y1="{l_mt}" x2="{thr_x:.1f}" y2="{l_mt + l_h}" stroke="#DC2626" stroke-width="1.8" stroke-dasharray="5,4"/>'
        f'<text x="{thr_x - 6:.1f}" y="{l_mt + 15}" text-anchor="end" font-size="9.5" font-weight="bold" fill="#DC2626">Recommended PM Threshold (60k cycles)</text>'
    )

    # Right panel: Robustness under 0%, 2%, 5%, 10% drift + Leakage comparison annotation
    r_ml, r_mt, r_w, r_h = 540, 76, 390, 260
    r_ymin, r_ymax = 0.70, 1.00

    def rsy(v: float) -> float:
        return r_mt + r_h - ((np.clip(v, r_ymin, r_ymax) - r_ymin) / (r_ymax - r_ymin)) * r_h

    r_grid = []
    for tv in [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]:
        y = rsy(tv)
        r_grid.append(
            f'<line x1="{r_ml}" y1="{y:.1f}" x2="{r_ml + r_w}" y2="{y:.1f}" stroke="#E2E8F0" stroke-width="1"/>'
            f'<text x="{r_ml - 7}" y="{y + 4:.1f}" text-anchor="end" font-size="9.8" fill="#475569">{tv:.2f}</text>'
        )

    def rsx(i: int) -> float:
        return r_ml + 40 + (i / max(1, len(robustness) - 1)) * (r_w - 80)

    pts_roc = " ".join(f"{rsx(i):.1f},{rsy(robustness[i]['roc_auc']):.1f}" for i in range(len(robustness)))
    pts_pr = " ".join(f"{rsx(i):.1f},{rsy(robustness[i]['pr_auc']):.1f}" for i in range(len(robustness)))
    r_dots = []
    for i, item in enumerate(robustness):
        x = rsx(i)
        yr = rsy(item["roc_auc"])
        yp = rsy(item["pr_auc"])
        r_dots.append(
            f'<circle cx="{x:.1f}" cy="{yr:.1f}" r="4.2" fill="#1E3A8A"/>'
            f'<text x="{x:.1f}" y="{yr - 8:.1f}" text-anchor="middle" font-size="9.3" font-weight="bold" fill="#1E3A8A">{item["roc_auc"]:.3f}</text>'
            f'<circle cx="{x:.1f}" cy="{yp:.1f}" r="4.2" fill="#0F766E"/>'
            f'<text x="{x:.1f}" y="{yp + 15:.1f}" text-anchor="middle" font-size="9.3" font-weight="bold" fill="#0F766E">{item["pr_auc"]:.3f}</text>'
            f'<text x="{x:.1f}" y="{r_mt + r_h + 18}" text-anchor="middle" font-size="9.8" fill="#1E293B">{item["noise_label"]}</text>'
        )

    leak_box = (
        f'<rect x="{r_ml + 12}" y="{r_mt + r_h - 56}" width="{r_w - 24}" height="44" fill="#FEF2F2" stroke="#FCA5A5" rx="4"/>'
        f'<text x="{r_ml + 22}" y="{r_mt + r_h - 37}" font-size="9.8" font-weight="bold" fill="#991B1B">Leakage Audit (10-Fold CV HistGBDT):</text>'
        f'<text x="{r_ml + 22}" y="{r_mt + r_h - 21}" font-size="9.5" fill="#7F1D1D">Un-dedup Raw (2,798): ROC {leakage_audit["raw_with_dups_cv_roc_auc"]:.4f} vs Clean (2,556): ROC {leakage_audit["clean_dedup_cv_roc_auc"]:.4f}</text>'
    )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <rect width="{W}" height="{H}" fill="#FFFFFF"/>
  <text x="28" y="28" font-family="Helvetica, Arial, sans-serif" font-size="15.5" font-weight="bold" fill="#0F172A">Grinding Disk Operating Windows, Preventive Replacement &amp; Stress Robustness</text>
  <text x="{l_ml}" y="54" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="bold" fill="#334155">(A) Empirical Defect Rate P(Y=1) by B-Side Disk Cycles</text>
  <text x="{r_ml}" y="54" font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="bold" fill="#334155">(B) HistGBDT Sensor Noise Stress Test &amp; Leakage Audit</text>
  {"".join(l_grid)}
  <line x1="{l_ml}" y1="{l_mt + l_h}" x2="{l_ml + l_w}" y2="{l_mt + l_h}" stroke="#94A3B8" stroke-width="1.2"/>
  {"".join(l_bars)}
  {l_thr}
  <rect x="{l_ml + 10}" y="{l_mt + 24}" width="10" height="10" fill="#1E3A8A"/>
  <text x="{l_ml + 24}" y="{l_mt + 33}" font-size="9.8" fill="#334155">CF2-B Disk</text>
  <rect x="{l_ml + 95}" y="{l_mt + 24}" width="10" height="10" fill="#0F766E"/>
  <text x="{l_ml + 109}" y="{l_mt + 33}" font-size="9.8" fill="#334155">TFT-B Disk</text>

  {"".join(r_grid)}
  <line x1="{r_ml}" y1="{r_mt + r_h}" x2="{r_ml + r_w}" y2="{r_mt + r_h}" stroke="#94A3B8" stroke-width="1.2"/>
  <polyline fill="none" stroke="#1E3A8A" stroke-width="2.4" points="{pts_roc}"/>
  <polyline fill="none" stroke="#0F766E" stroke-width="2.4" points="{pts_pr}"/>
  {"".join(r_dots)}
  <rect x="{r_ml + 16}" y="{r_mt + 100}" width="185" height="24" fill="#FFFFFF" fill-opacity="0.94" stroke="#E2E8F0" rx="3"/>
  <line x1="{r_ml + 24}" y1="{r_mt + 112}" x2="{r_ml + 42}" y2="{r_mt + 112}" stroke="#1E3A8A" stroke-width="2.2"/>
  <text x="{r_ml + 47}" y="{r_mt + 116}" font-size="9.5" fill="#1E293B">ROC-AUC</text>
  <line x1="{r_ml + 105}" y1="{r_mt + 112}" x2="{r_ml + 123}" y2="{r_mt + 112}" stroke="#0F766E" stroke-width="2.2"/>
  <text x="{r_ml + 128}" y="{r_mt + 116}" font-size="9.5" fill="#1E293B">PR-AUC</text>
  {leak_box}
</svg>'''
    _svg_to_png(svg, out_png)
