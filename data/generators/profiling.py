"""
profiling.py — Stage 1 normal-transaction and heterogeneity profiling report + SVG plots.

What this file does:
    Computes summary statistics on generated transactions (bank heterogeneity,
    customer segments, payment rails, temporal drift, genuine vs fraud overlap,
    and 6-pattern breakdown), renders clean SVG charts into docs/plots/, and writes
    docs/dataset_profiling_report.md.

Overall design:
    Pure Python + numpy/pandas + html.escape SVG generation so plots render
    deterministically with zero matplotlib/kaleido dependency.

Elements:
    generate_profiling_report(df, accounts_df, stats, docs_dir, plots_dir, bank_names, tx_types) -> str
    _svg_start(w, h, title, subtitle) -> list[str]
    _write_svg(path, lines) -> None
    _plot_bank_volume(bank_stats, bank_names, out_path) -> None
    _plot_bank_amounts(df, bank_names, out_path) -> None
    _plot_bank_rails(bank_stats, bank_names, tx_types, out_path) -> None
    _plot_overlap(df, overlap_amt, overlap_hr, out_path) -> None
    _plot_temporal_drift(temporal_stats, out_path) -> None
    _plot_fraud_patterns(df, out_path) -> None

Final output:
    6 SVG files in docs/plots/ and docs/dataset_profiling_report.md.
"""

import os
from html import escape
import numpy as np
import pandas as pd

_COLORS = {
    "bg": "#0f172a",
    "panel": "#1e293b",
    "grid": "#334155",
    "text": "#f1f5f9",
    "muted": "#94a3b8",
    "blue": "#38bdf8",
    "teal": "#2dd4bf",
    "amber": "#fbbf24",
    "rose": "#fb7185",
    "violet": "#a78bfa",
    "emerald": "#34d399",
}
_PALETTE = ["#38bdf8", "#2dd4bf", "#a78bfa", "#fbbf24", "#fb7185", "#34d399"]


def _svg_start(w: int, h: int, title: str, subtitle: str) -> list[str]:
    """
    Build standard dark-slate SVG header and title block.

    Use:
        Shared header builder for all Stage 1 profiling SVG charts.
    How it works:
        Creates SVG root element, rounded dark-slate background rect, title, and subtitle.
    Concepts:
        Consistent dark-slate visual design with HTML-escaped labels.
    Places used:
        data/generators/profiling.py (_plot_*).
    Output:
        Before: canvas dimensions and titles. After: list of SVG opening lines.
    """
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="{w}" height="{h}" rx="10" fill="{_COLORS["bg"]}"/>',
        f'<text x="28" y="34" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="700" fill="{_COLORS["text"]}">{escape(title)}</text>',
        f'<text x="28" y="54" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="{_COLORS["muted"]}">{escape(subtitle)}</text>',
    ]


def _write_svg(path: str, lines: list[str]) -> None:
    """
    Append closing </svg> tag and write UTF-8 SVG file.

    Use:
        Finalizes and saves each generated SVG chart safely to disk.
    How it works:
        Creates parent directory if missing and writes newline-joined XML tags.
    Concepts:
        Deterministic text-based vector artifact serialization.
    Places used:
        data/generators/profiling.py (_plot_*).
    Output:
        Before: SVG tag list. After: complete SVG file written to path.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines + ["</svg>"]) + "\n")


def _plot_bank_volume(bank_stats: dict, bank_names: list[str], out_path: str) -> None:
    """
    Render horizontal bar chart of transaction volume and fraud prevalence per bank.

    Use:
        Visualizes Contract A/D institutional scale differences across all 5 banks.
    How it works:
        Uses widened 820px viewBox and 420px max bar width so trailing volume/fraud
        labels fit comfortably inside the right canvas margin without text clipping.
    Concepts:
        Non-IID Axis 3 scale visualization with clean right-margin clearance.
    Places used:
        data/generators/profiling.py (generate_profiling_report).
    Output:
        Before: bank_stats dict. After: written bank_volume_and_fraud.svg.
    """
    w, h = 820, 320
    lines = _svg_start(w, h, "Bank Transaction Volume & Fraud Prevalence", "Contract A & D: Deliberately uneven institutional scale across 5 silos")
    max_tx = max(bank_stats[b]["total_tx"] for b in bank_names) or 1
    bar_x, max_bw = 110, 420
    for i, bank in enumerate(bank_names):
        y = 85 + i * 44
        bs = bank_stats[bank]
        tot = bs["total_tx"]
        frd = bs["fraud_tx"]
        pct = (frd / tot * 100.0) if tot else 0.0
        bw = max(4.0, (tot / max_tx) * max_bw)
        lines.append(f'<text x="28" y="{y + 18}" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="600" fill="{_COLORS["text"]}">{escape(bank)}</text>')
        lines.append(f'<rect x="{bar_x}" y="{y + 3}" width="{bw:.1f}" height="22" rx="4" fill="{_PALETTE[i % len(_PALETTE)]}"/>')
        lines.append(f'<text x="{bar_x + bw + 10:.1f}" y="{y + 18}" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="{_COLORS["text"]}">{tot:,} tx ({frd:,} fraud, {pct:.2f}%)</text>')
    _write_svg(out_path, lines)


def _plot_bank_amounts(df: pd.DataFrame, bank_names: list[str], out_path: str) -> None:
    """
    Render log-scale INR amount IQR + median whiskers per bank.

    Use:
        Visualizes Non-IID Axis 2 transaction amount heterogeneity across banks.
    How it works:
        Computes P10/P25/P50/P75/P90 per bank and maps log10(INR) onto [x0, x1].
    Concepts:
        Log-scale box/whisker plotting for right-skewed financial amounts.
    Places used:
        data/generators/profiling.py (generate_profiling_report).
    Output:
        Before: df and bank_names. After: written bank_amount_distributions.svg.
    """
    w, h = 760, 330
    lines = _svg_start(w, h, "Per-Bank INR Amount Distribution (Log Scale)", "P10 - P25 - Median - P75 - P90 per bank silo (Non-IID Axis 2)")
    x0, x1 = 110, 700
    lo_log, hi_log = 2.0, 6.0  # 10^2 (100) to 10^6 (1,000,000)

    def x_pos(val: float) -> float:
        """
        Map an INR amount to horizontal pixel coordinate on the log10 axis.

        Use:
            Positions quantiles cleanly between x0 and x1.
        How it works:
            Clamps log10(max(val, 100.0)) to [lo_log, hi_log] and linearly interpolates.
        Concepts:
            Logarithmic coordinate projection.
        Places used:
            _plot_bank_amounts().
        Output:
            Before: INR float. After: horizontal SVG pixel coordinate float.
        """
        lv = np.clip(np.log10(max(val, 100.0)), lo_log, hi_log)
        return x0 + ((lv - lo_log) / (hi_log - lo_log)) * (x1 - x0)

    for tick in [2, 3, 4, 5, 6]:
        tx = x0 + ((tick - lo_log) / (hi_log - lo_log)) * (x1 - x0)
        lines.append(f'<line x1="{tx:.1f}" y1="75" x2="{tx:.1f}" y2="285" stroke="{_COLORS["grid"]}" stroke-dasharray="3,3"/>')
        lbl = f"INR 10^{tick}"
        lines.append(f'<text x="{tx:.1f}" y="305" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="{_COLORS["muted"]}">{lbl}</text>')

    for i, bank in enumerate(bank_names):
        y = 95 + i * 40
        amts = df.loc[df["bank_id"] == bank, "amount"].values
        q10, q25, q50, q75, q90 = np.percentile(amts, [10, 25, 50, 75, 90])
        col = _PALETTE[i % len(_PALETTE)]
        lines.append(f'<text x="28" y="{y + 5}" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="600" fill="{_COLORS["text"]}">{escape(bank)}</text>')
        lines.append(f'<line x1="{x_pos(q10):.1f}" y1="{y}" x2="{x_pos(q90):.1f}" y2="{y}" stroke="{col}" stroke-width="2"/>')
        bx0, bx1 = x_pos(q25), x_pos(q75)
        lines.append(f'<rect x="{bx0:.1f}" y="{y - 9}" width="{max(2.0, bx1 - bx0):.1f}" height="18" rx="3" fill="{col}" fill-opacity="0.35" stroke="{col}" stroke-width="1.5"/>')
        mx = x_pos(q50)
        lines.append(f'<line x1="{mx:.1f}" y1="{y - 11}" x2="{mx:.1f}" y2="{y + 11}" stroke="{_COLORS["text"]}" stroke-width="2.5"/>')
        lines.append(f'<text x="{x_pos(q90) + 8:.1f}" y="{y + 4}" font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="{_COLORS["muted"]}">med INR {q50:,.0f}</text>')
    _write_svg(out_path, lines)


def _plot_bank_rails(bank_stats: dict, bank_names: list[str], tx_types: list[str], out_path: str) -> None:
    """
    Render stacked bar chart of payment rail mix per bank.

    Use:
        Visualizes Non-IID Axis 1 payment-channel preferences across banks.
    How it works:
        Draws legend and proportional horizontal segments summing to width 580px.
    Concepts:
        Stacked proportional composition chart.
    Places used:
        data/generators/profiling.py (generate_profiling_report).
    Output:
        Before: bank_stats, bank_names, tx_types. After: written bank_rail_mix.svg.
    """
    w, h = 760, 340
    lines = _svg_start(w, h, "Payment Rail Mix by Bank", "Non-IID Axis 1: Distinct channel preferences across institutions")
    x0, bw = 110, 580
    for j, t in enumerate(tx_types):
        lx = 110 + j * 105
        lines.append(f'<rect x="{lx}" y="68" width="10" height="10" rx="2" fill="{_PALETTE[j % len(_PALETTE)]}"/>')
        lines.append(f'<text x="{lx + 15}" y="77" font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="{_COLORS["text"]}">{escape(t)}</text>')

    for i, bank in enumerate(bank_names):
        y = 102 + i * 44
        mix = bank_stats[bank]["type_mix"]
        lines.append(f'<text x="28" y="{y + 18}" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="600" fill="{_COLORS["text"]}">{escape(bank)}</text>')
        cur_x = float(x0)
        for j, t in enumerate(tx_types):
            frac = float(mix.get(t, 0.0))
            seg_w = frac * bw
            if seg_w > 0.5:
                lines.append(f'<rect x="{cur_x:.1f}" y="{y + 2}" width="{seg_w:.1f}" height="24" fill="{_PALETTE[j % len(_PALETTE)]}"/>')
                if seg_w > 34:
                    lines.append(f'<text x="{cur_x + seg_w / 2:.1f}" y="{y + 18}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="10" font-weight="600" fill="#0f172a">{frac * 100:.0f}%</text>')
                cur_x += seg_w
    _write_svg(out_path, lines)


def _plot_overlap(df: pd.DataFrame, overlap_amt: float, overlap_hr: float, out_path: str) -> None:
    """
    Render side-by-side probability histograms comparing genuine vs fraud distributions.

    Use:
        Visually confirms Contract J (>= 0.95) anti-shortcut overlap on amounts and hours.
    How it works:
        Plots 20 quantile amount bins (left) and 24 hourly bins (right) for genuine vs fraud.
    Concepts:
        Histogram intersection diagnostic rendering.
    Places used:
        data/generators/profiling.py (generate_profiling_report).
    Output:
        Before: df and overlap scores. After: written overlap_distributions.svg.
    """
    w, h = 760, 340
    lines = _svg_start(
        w, h,
        "Contract J Distribution Overlap (Genuine vs Fraud)",
        f"Amount Overlap = {overlap_amt:.4f} (>=0.95) | Hour Overlap = {overlap_hr:.4f} (>=0.95)",
    )
    gen = df[df["label"] == 0]
    frd = df[df["label"] == 1]

    comb = df["amount"].values
    edges = np.unique(np.percentile(comb, np.linspace(0, 100, 21)))
    gh, _ = np.histogram(gen["amount"].values, bins=edges)
    fh, _ = np.histogram(frd["amount"].values, bins=edges)
    gp = gh / max(gh.sum(), 1)
    fp = fh / max(fh.sum(), 1)
    max_p = max(float(gp.max()), float(fp.max()), 0.01)

    px, py, pw, ph = 40, 95, 310, 190
    lines.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="6" fill="{_COLORS["panel"]}"/>')
    lines.append(f'<text x="{px + 12}" y="{py + 20}" font-family="Segoe UI, Arial, sans-serif" font-size="12" font-weight="600" fill="{_COLORS["text"]}">Amount Quantile Bins (Overlap {overlap_amt:.4f})</text>')
    bw = (pw - 24) / max(len(gp), 1)
    for k in range(len(gp)):
        bx = px + 12 + k * bw
        gh_px = (gp[k] / max_p) * (ph - 45)
        fh_px = (fp[k] / max_p) * (ph - 45)
        lines.append(f'<rect x="{bx:.1f}" y="{py + ph - 12 - gh_px:.1f}" width="{bw * 0.44:.1f}" height="{gh_px:.1f}" fill="{_COLORS["blue"]}" fill-opacity="0.85"/>')
        lines.append(f'<rect x="{bx + bw * 0.46:.1f}" y="{py + ph - 12 - fh_px:.1f}" width="{bw * 0.44:.1f}" height="{fh_px:.1f}" fill="{_COLORS["rose"]}" fill-opacity="0.85"/>')

    gh2, _ = np.histogram(pd.to_datetime(gen["timestamp"]).dt.hour.values, bins=np.arange(25))
    fh2, _ = np.histogram(pd.to_datetime(frd["timestamp"]).dt.hour.values, bins=np.arange(25))
    gp2 = gh2 / max(gh2.sum(), 1)
    fp2 = fh2 / max(fh2.sum(), 1)
    max_p2 = max(float(gp2.max()), float(fp2.max()), 0.01)

    rx = 395
    lines.append(f'<rect x="{rx}" y="{py}" width="{pw}" height="{ph}" rx="6" fill="{_COLORS["panel"]}"/>')
    lines.append(f'<text x="{rx + 12}" y="{py + 20}" font-family="Segoe UI, Arial, sans-serif" font-size="12" font-weight="600" fill="{_COLORS["text"]}">Hour-of-Day Bins 0-23 (Overlap {overlap_hr:.4f})</text>')
    bw2 = (pw - 24) / 24.0
    for k in range(24):
        bx = rx + 12 + k * bw2
        gh_px = (gp2[k] / max_p2) * (ph - 45)
        fh_px = (fp2[k] / max_p2) * (ph - 45)
        lines.append(f'<rect x="{bx:.1f}" y="{py + ph - 12 - gh_px:.1f}" width="{bw2 * 0.44:.1f}" height="{gh_px:.1f}" fill="{_COLORS["blue"]}" fill-opacity="0.85"/>')
        lines.append(f'<rect x="{bx + bw2 * 0.46:.1f}" y="{py + ph - 12 - fh_px:.1f}" width="{bw2 * 0.44:.1f}" height="{fh_px:.1f}" fill="{_COLORS["rose"]}" fill-opacity="0.85"/>')

    lines.append(f'<rect x="40" y="305" width="12" height="12" rx="2" fill="{_COLORS["blue"]}"/>')
    lines.append(f'<text x="58" y="315" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="{_COLORS["text"]}">Genuine (label=0)</text>')
    lines.append(f'<rect x="190" y="305" width="12" height="12" rx="2" fill="{_COLORS["rose"]}"/>')
    lines.append(f'<text x="208" y="315" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="{_COLORS["text"]}">Fraud (label=1)</text>')
    _write_svg(out_path, lines)


def _plot_temporal_drift(temporal_stats: dict, out_path: str) -> None:
    """
    Render bi-monthly temporal volume and UPI adoption drift.

    Use:
        Visualizes Non-IID Axis 5 longitudinal drift across Jan-Feb, Mar-Apr, and May-Jun.
    How it works:
        Plots vertical volume bars annotated with total TX, UPI fraction, and mean INR.
    Concepts:
        Temporal covariate shift reporting.
    Places used:
        data/generators/profiling.py (generate_profiling_report).
    Output:
        Before: temporal_stats dict. After: written temporal_drift.svg.
    """
    w, h = 760, 290
    lines = _svg_start(w, h, "Temporal Drift Across Bi-Monthly Periods", "Increasing transaction volume, UPI adoption, and mean INR spend")
    periods = list(temporal_stats.keys())
    max_tx = max(temporal_stats[p]["total_tx"] for p in periods) or 1
    for i, p in enumerate(periods):
        ps = temporal_stats[p]
        x = 65 + i * 230
        bh = (ps["total_tx"] / max_tx) * 140
        by = 230 - bh
        lines.append(f'<rect x="{x}" y="{by:.1f}" width="90" height="{bh:.1f}" rx="4" fill="{_COLORS["teal"]}"/>')
        lines.append(f'<text x="{x + 45}" y="{by - 8:.1f}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="12" font-weight="600" fill="{_COLORS["text"]}">{ps["total_tx"]:,}</text>')
        lines.append(f'<text x="{x + 45}" y="252" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="700" fill="{_COLORS["text"]}">{escape(p)}</text>')
        lines.append(f'<text x="{x + 45}" y="270" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="{_COLORS["muted"]}">UPI {ps["upi_frac"]*100:.1f}% | INR {ps["mean_amount"]:,.0f}</text>')
    _write_svg(out_path, lines)


def _plot_fraud_patterns(df: pd.DataFrame, out_path: str) -> None:
    """
    Render horizontal count bar chart across all 6 FedShield behavioural patterns.

    Use:
        Shows row counts per primary fraud_type in dataset_v1.
    How it works:
        Counts fraud_type rows and draws proportional horizontal bars with labels.
    Concepts:
        6-pattern scenario balance verification.
    Places used:
        data/generators/profiling.py (generate_profiling_report).
    Output:
        Before: generated df. After: written fraud_pattern_breakdown.svg.
    """
    w, h = 760, 320
    lines = _svg_start(w, h, "FedShield Six Behavioural Patterns Breakdown", "Counts across all 6 scenario categories in dataset_v1")
    counts = df[df["label"] == 1]["fraud_type"].value_counts().to_dict()
    patterns = list(counts.keys())
    max_c = max(counts.values()) if counts else 1
    bar_x, max_bw = 230, 390
    for i, pat in enumerate(patterns):
        y = 85 + i * 36
        c = counts[pat]
        bw = max(6.0, (c / max_c) * max_bw)
        lines.append(f'<text x="28" y="{y + 16}" font-family="Segoe UI, Arial, sans-serif" font-size="12" font-weight="600" fill="{_COLORS["text"]}">{escape(str(pat))}</text>')
        lines.append(f'<rect x="{bar_x}" y="{y + 2}" width="{bw:.1f}" height="20" rx="4" fill="{_PALETTE[i % len(_PALETTE)]}"/>')
        lines.append(f'<text x="{bar_x + bw + 10:.1f}" y="{y + 16}" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="{_COLORS["text"]}">{c:,} rows</text>')
    _write_svg(out_path, lines)


def generate_profiling_report(
    df: pd.DataFrame,
    accounts_df: pd.DataFrame,
    stats: dict,
    docs_dir: str,
    plots_dir: str,
    bank_names: list[str],
    tx_types: list[str],
) -> str:
    """
    Create Stage 1 profiling plots (SVG) and markdown profiling report.

    Use:
        Fulfills FedShield Phase 1.3 deliverable (summary statistics and plots).
    How it works:
        Renders 6 SVG charts to docs/plots/ and writes docs/dataset_profiling_report.md
        summarizing bank heterogeneity, customer segments, temporal drift, overlaps,
        and pattern distribution.
    Concepts:
        Exploratory data verification of Non-IID & Contract J assumptions.
    Places used:
        data/generators/__main__.py (main).
    Output:
        Before: generated df, accounts_df, stats dict.
        After: written SVG files + markdown report path.
    """
    os.makedirs(plots_dir, exist_ok=True)
    _plot_bank_volume(stats["bank_stats"], bank_names, os.path.join(plots_dir, "bank_volume_and_fraud.svg"))
    _plot_bank_amounts(df, bank_names, os.path.join(plots_dir, "bank_amount_distributions.svg"))
    _plot_bank_rails(stats["bank_stats"], bank_names, tx_types, os.path.join(plots_dir, "bank_rail_mix.svg"))
    _plot_overlap(df, stats["overlap_amount"], stats["overlap_hour"], os.path.join(plots_dir, "overlap_distributions.svg"))
    _plot_temporal_drift(stats["temporal_stats"], os.path.join(plots_dir, "temporal_drift.svg"))
    _plot_fraud_patterns(df, os.path.join(plots_dir, "fraud_pattern_breakdown.svg"))

    seg_counts = accounts_df["customer_segment"].value_counts().to_dict()
    fraud_counts = df[df["label"] == 1]["fraud_type"].value_counts().to_dict()
    cross_gen = stats["cross_bank_genuine_frac"]

    lines = [
        "# FedShield Stage 1 — Dataset Profiling Report (`dataset_v1`)",
        "",
        f"**Generator Version:** `{stats['generator_version']}` | **Seed:** `{stats['seed']}` | **Total Rows:** `{stats['total_rows']:,}` | **Fraud Prevalence:** `{stats['fraud_prevalence']:.4%}`",
        "",
        "---",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Total Transactions:** `{stats['total_rows']:,}` (`{stats['genuine_rows']:,}` genuine, `{stats['fraud_rows']:,}` fraud across 6 patterns)",
        f"- **Accounts:** `{len(accounts_df):,}` across 5 simulated banks (`SBI`, `HDFC`, `ICICI`, `Axis`, `Kotak`)",
        f"- **Cross-bank Genuine Traffic:** `{cross_gen:.2%}` of genuine rows cross bank boundaries",
        f"- **Contract J Amount Overlap:** `{stats['overlap_amount']:.6f}` (threshold `>= 0.95`)",
        f"- **Contract J Hour Overlap:** `{stats['overlap_hour']:.6f}` (threshold `>= 0.95`)",
        f"- **SHA-256 (`dataset_v1/transactions.csv`):** `{stats['v1_tx_sha256']}`",
        "",
        "---",
        "",
        "## 2. Bank Scale & Non-IID Heterogeneity",
        "",
        "![Bank Volume and Fraud](plots/bank_volume_and_fraud.svg)",
        "",
        "| Bank | Accounts | Total TX | Fraud TX | Fraud % | Median INR | Mean INR | TX/Sender | Mean Hour |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b in bank_names:
        bs = stats["bank_stats"][b]
        n_accts = int((accounts_df["bank_id"] == b).sum())
        tot = bs["total_tx"]
        frd = bs["fraud_tx"]
        pct = f"{frd / tot:.2%}" if tot else "0%"
        lines.append(
            f"| {b} | {n_accts:,} | {tot:,} | {frd:,} | {pct} | "
            f"INR {bs['amount_median']:,.2f} | INR {bs['amount_mean']:,.2f} | "
            f"{bs['tx_per_sender']:.2f} | {bs['mean_hour']:.2f} |"
        )

    lines += [
        "",
        "![Per-Bank INR Amount Distributions](plots/bank_amount_distributions.svg)",
        "",
        "![Payment Rail Mix](plots/bank_rail_mix.svg)",
        "",
        "---",
        "",
        "## 3. Customer Segment Distribution",
        "",
        "| Segment | Accounts | Share |",
        "|---|---:|---:|",
    ]
    for seg, cnt in seg_counts.items():
        lines.append(f"| `{seg}` | {cnt:,} | {cnt / len(accounts_df):.2%} |")

    lines += [
        "",
        "---",
        "",
        "## 4. Genuine vs. Fraud Overlap (Anti-Shortcut Check)",
        "",
        "![Contract J Overlap](plots/overlap_distributions.svg)",
        "",
        "---",
        "",
        "## 5. Temporal Drift (`Jan–Jun 2026`)",
        "",
        "![Temporal Drift](plots/temporal_drift.svg)",
        "",
        "| Period | Total TX | Fraud TX | UPI Fraction | Mean Amount (INR) |",
        "|---|---:|---:|---:|---:|",
    ]
    for p_lbl, ps in stats["temporal_stats"].items():
        lines.append(
            f"| {p_lbl} | {ps['total_tx']:,} | {ps['fraud_tx']:,} | {ps['upi_frac']:.4f} | INR {ps['mean_amount']:,.2f} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 6. Six Working Behavioural Patterns",
        "",
        "![Fraud Pattern Breakdown](plots/fraud_pattern_breakdown.svg)",
        "",
        "| Pattern (`fraud_type`) | Rows | Share of Fraud |",
        "|---|---:|---:|",
    ]
    for pat, cnt in fraud_counts.items():
        lines.append(f"| `{pat}` | {cnt:,} | {cnt / max(stats['fraud_rows'], 1):.2%} |")

    report_path = os.path.join(docs_dir, "dataset_profiling_report.md")
    os.makedirs(docs_dir, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return report_path
