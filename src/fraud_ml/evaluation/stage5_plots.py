"""
stage5_plots.py — Pure-Python publication-ready SVG visualization engine for FedShield Stage 5.

What this file does:
    Renders five deterministic, dependency-free dark-slate vector SVG figures summarizing
    held-out `Test_Jun` model comparisons, Precision-Recall curves, 8-round emerging-fraud
    adaptation dynamics, per-bank x 6-pattern heatmaps, and feature-ablation + error diagnostics.

Overall design:
    Matches `data/generators/profiling.py` dark-slate visual identity (`#0f172a` / `#1e293b` /
    `#38bdf8` / `#2dd4bf` / `#a78bfa` / `#fbbf24` / `#fb7185` / `#34d399`) using pure Python
    string construction (`html.escape` for XML safety) with zero matplotlib/kaleido dependencies.
    Gracefully handles missing or empty optional subfields via clean `"No data"` fallback SVGs.

Elements in the file:
    Public entrypoint:
        generate_stage5_plots(test_results, ablation_results, plots_dir="docs/plots") -> dict[str, str]
    Shared SVG & schema helpers:
        _svg_start, _write_svg, _render_fallback_svg, _safe_float, _first_finite,
        _extract_stat, _classify_privacy_badge, _ceil_step, _nice_ticks, _draw_badge,
        _heat_color, _downsample_pr_points
    Chart renderers & normalizers:
        _parse_comparison_rows, _plot_model_comparison, _plot_pr_curves,
        _normalize_round_traces, _draw_round_series, _plot_round_adaptation,
        _clean_bank_key, _extract_bank_metrics, _parse_bank_heatmap_data,
        _draw_heatmap_matrix, _plot_per_bank_heatmap, _parse_ablation_rows,
        _extract_error_breakdowns, _plot_ablation_and_errors

Final output of the file:
    Five validated UTF-8 SVG files written into `plots_dir` and a mapping from short chart keys
    (`model_comparison`, `pr_curves`, `round_adaptation`, `per_bank_heatmap`, `ablation_and_errors`)
    to their output file paths.
"""

from html import escape
import math
import os
from typing import Any, Optional, Sequence

_COLORS: dict[str, str] = {
    "bg": "#0f172a",
    "panel": "#1e293b",
    "panel_alt": "#162032",
    "border": "#334155",
    "grid": "#334155",
    "text": "#f1f5f9",
    "muted": "#94a3b8",
    "subtle": "#64748b",
    "blue": "#38bdf8",
    "teal": "#2dd4bf",
    "amber": "#fbbf24",
    "rose": "#fb7185",
    "violet": "#a78bfa",
    "emerald": "#34d399",
}
_PALETTE: tuple[str, ...] = ("#38bdf8", "#2dd4bf", "#a78bfa", "#fbbf24", "#fb7185", "#34d399")
_FONT: str = "Segoe UI, Arial, sans-serif"

CANONICAL_BANKS: tuple[str, ...] = ("Axis", "HDFC", "ICICI", "Kotak", "SBI")
CANONICAL_PATTERNS: tuple[str, ...] = (
    "abnormal_spending",
    "rapid_burst",
    "possible_account_takeover",
    "fan_out",
    "fan_in",
    "possible_mule_network",
)
_PATTERN_SHORT_LINES: dict[str, tuple[str, str]] = {
    "abnormal_spending": ("abnormal_", "spending"),
    "rapid_burst": ("rapid_", "burst"),
    "possible_account_takeover": ("possible_account", "_takeover*"),
    "fan_out": ("fan_out", ""),
    "fan_in": ("fan_in", ""),
    "possible_mule_network": ("possible_mule_", "network"),
}


def _svg_start(w: int, h: int, title: str, subtitle: str) -> list[str]:
    """
    Build the standard FedShield dark-slate SVG root header, background, and title block.

    Use: Establishes consistent typography, `#0f172a` canvas fill, and XML namespace across charts.
    How it works: Emits `<svg>` with explicit `width`/`height`/`viewBox`, rounded background `<rect>`,
                  escaped bold title at `y=34`, and muted subtitle at `y=54`.
    Concepts: Declarative vector SVG framing and XML-safe `html.escape` text rendering.
    Places used: `_render_fallback_svg()`, all five `_plot_*()` chart builders.
    Output: Before: canvas dimensions and strings. After: list of SVG header lines.
    """
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(w)}" height="{int(h)}" viewBox="0 0 {int(w)} {int(h)}">',
        f'<rect width="{int(w)}" height="{int(h)}" rx="10" fill="{_COLORS["bg"]}"/>',
        f'<text x="28" y="34" font-family="{_FONT}" font-size="18" font-weight="700" fill="{_COLORS["text"]}">{escape(str(title), quote=True)}</text>',
        f'<text x="28" y="54" font-family="{_FONT}" font-size="12" fill="{_COLORS["muted"]}">{escape(str(subtitle), quote=True)}</text>',
    ]


def _write_svg(path: str, lines: Sequence[str]) -> str:
    """
    Append closing `</svg>` tag and write a UTF-8 SVG file cleanly to disk.

    Use: Shared persistence utility guaranteeing directory creation and valid root tag closure.
    How it works: Creates parent directories via `os.makedirs`, appends `</svg>`, writes UTF-8 text.
    Concepts: Deterministic pure-Python vector artifact serialization.
    Places used: `_render_fallback_svg()`, all five `_plot_*()` chart builders.
    Output: Before: output path and SVG element lines. After: written file path string.
    """
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(list(lines) + ["</svg>"]) + "\n")
    return path


def _render_fallback_svg(
    out_path: str,
    title: str,
    subtitle: str,
    message: str = "No data available",
) -> str:
    """
    Render a clean, valid dark-slate `"No data"` fallback SVG when input series are missing or empty.

    Use: Prevents `KeyError`/`ValueError`/`ZeroDivisionError` when optional Stage 5 inputs are absent.
    How it works: Draws standard `_svg_start` header, a centered `#1e293b` panel with dashed border,
                  and escaped fallback message text, then writes via `_write_svg`.
    Concepts: Graceful degradation for partial evaluation dictionaries.
    Places used: `_plot_model_comparison()`, `_plot_pr_curves()`, `_plot_round_adaptation()`,
                 `_plot_per_bank_heatmap()`, `_plot_ablation_and_errors()`.
    Output: Before: output path and fallback text. After: valid fallback SVG path on disk.
    """
    w, h = 820, 300
    lines = _svg_start(w, h, title, subtitle)
    lines.append(
        f'<rect x="28" y="76" width="{w - 56}" height="{h - 104}" rx="8" '
        f'fill="{_COLORS["panel"]}" stroke="{_COLORS["border"]}" stroke-dasharray="6,4"/>'
    )
    lines.append(
        f'<text x="{w / 2:.1f}" y="{(76 + h - 28) / 2 + 5:.1f}" text-anchor="middle" '
        f'font-family="{_FONT}" font-size="14" font-weight="600" fill="{_COLORS["muted"]}">'
        f'{escape(str(message), quote=True)}</text>'
    )
    return _write_svg(out_path, lines)


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    """
    Convert a scalar candidate to a finite Python `float` or return `default`.

    Use: Guards SVG coordinate math against `None`, booleans, strings, `NaN`, and `+/-inf`.
    How it works: Rejects `None`/`bool`, converts via `float()`, and verifies `math.isfinite`.
    Concepts: Defensive numerical sanitization before XML attribute formatting.
    Places used: `_first_finite()`, `_extract_stat()`, `_plot_pr_curves()`, `_heat_color()`,
                 `_extract_bank_metrics()`, `_parse_ablation_rows()`, `_extract_error_breakdowns()`.
    Output: Before: arbitrary value. After: finite `float` or `default`.
    """
    if val is None or isinstance(val, bool):
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) else default


def _first_finite(mapping: Any, keys: Sequence[str]) -> Optional[float]:
    """
    Return the first finite numeric value found in `mapping` across candidate `keys`.

    Use: Safely reads exact zero (`0.0`) fields without truthiness bugs from `a or b` expressions.
    How it works: Iterates `keys`, checks `key in mapping`, and returns the first finite `_safe_float`.
    Concepts: Explicit key-priority lookup preserving valid zero metrics.
    Places used: `_plot_pr_curves()`, `_extract_bank_metrics()`, `_parse_ablation_rows()`.
    Output: Before: candidate mapping and key list. After: first finite `float` or `None`.
    """
    if not isinstance(mapping, dict):
        return None
    for key in keys:
        if key in mapping:
            cand = _safe_float(mapping.get(key))
            if cand is not None:
                return cand
    return None


def _extract_stat(
    entry: dict[str, Any],
    keys: Sequence[str],
    std_keys: Sequence[str] = (),
) -> tuple[Optional[float], float]:
    """
    Extract `(mean, std)` from either `{mean, std}` summary dicts or flat scalar + `*_std` fields.

    Use: Unifies single-seed scalar tables and multi-seed `{mean, std}` summaries across plots.
    How it works: Scans `keys` in priority order; if the value is a dict, reads `mean`/`std`;
                  otherwise casts scalar via `_safe_float` and checks `std_keys` or `f"{k}_std"`.
    Concepts: Polymorphic metric schema adapter for Stage 4/5 single-seed and multi-seed JSONs.
    Places used: `_parse_comparison_rows()`, `_normalize_round_traces()`.
    Output: Before: entry dict and candidate key lists. After: `(mean_or_None, non_negative_std)`.
    """
    if not isinstance(entry, dict):
        return None, 0.0
    for key in keys:
        if key not in entry or entry[key] is None:
            continue
        raw = entry[key]
        if isinstance(raw, dict):
            mean_v = _safe_float(raw.get("mean"))
            std_v = _safe_float(raw.get("std"), 0.0) or 0.0
            if mean_v is not None:
                return mean_v, max(0.0, std_v)
        else:
            mean_v = _safe_float(raw)
            if mean_v is not None:
                std_v = 0.0
                for sk in tuple(std_keys) + (f"{key}_std",):
                    cand = _safe_float(entry.get(sk))
                    if cand is not None:
                        std_v = max(0.0, cand)
                        break
                return mean_v, std_v
    return None, 0.0


def _classify_privacy_badge(arm_name: str, privacy_scope: str) -> tuple[str, str, str]:
    """
    Normalize heterogeneous privacy scope strings into standardized Stage 5 badge labels & colors.

    Use: Renders consistent `LOCAL SILO`, `FEDERATED` (with optional `CKKS`), and `NON-PRIVATE REF`
         badges across the model comparison chart and PR legend.
    How it works: Inspects lowercase `privacy_scope` and `arm_name` substrings for non-private/pooled,
                  local/silo, CKKS, or federated cues, returning `(label, fg_hex, bg_hex)`.
    Concepts: Visual privacy-boundary distinction preventing unfair pooled-vs-federated comparisons.
    Places used: `_plot_model_comparison()`, `_plot_pr_curves()`.
    Output: Before: arm name and scope string. After: `(badge_text, fg_color, bg_color)` tuple.
    """
    combined = f"{privacy_scope} {arm_name}".lower()
    if any(tok in combined for tok in ("non-private", "non_private", "pooled", "centralized")):
        return "NON-PRIVATE REF", _COLORS["rose"], "#3b1724"
    if any(tok in combined for tok in ("local", "silo")):
        return "LOCAL SILO", _COLORS["blue"], "#132c44"
    if "bfv" in combined:
        return "FEDERATED (BFV)", _COLORS["teal"], "#103235"
    if "ckks" in combined:
        return "FEDERATED (CKKS)", _COLORS["teal"], "#103235"
    if any(tok in combined for tok in ("fedavg", "federated", "fedprox", "fl_")):
        return "FEDERATED", _COLORS["emerald"], "#10332a"
    label = privacy_scope.strip().upper()[:22] if privacy_scope.strip() else "CUSTOM"
    return label, _COLORS["amber"], "#332812"


def _ceil_step(val: float, step: float, minimum: float, maximum: Optional[float] = None) -> float:
    """
    Round a positive axis upper bound upward cleanly to a grid-friendly multiple of `step`.

    Use: Computes neat non-cramped axis ceilings across comparison bars, FPR axes, and round curves.
    How it works: Applies `math.ceil(max(val, minimum) / step) * step` and clamps to `maximum`.
    Concepts: Human-readable chart tick scaling.
    Places used: `_plot_model_comparison()`, `_plot_round_adaptation()`.
    Output: Before: raw maximum value and step. After: clean axis upper limit float.
    """
    if not math.isfinite(val):
        val = minimum
    ceiled = math.ceil(max(val, minimum) / step) * step
    if maximum is not None:
        ceiled = min(ceiled, maximum)
    return float(max(ceiled, minimum))


def _nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    """
    Generate `count` evenly spaced tick values spanning `[lo, hi]`.

    Use: Produces consistent gridlines and tick labels for continuous chart axes.
    How it works: Linearly interpolates `count` steps between `lo` and `hi`.
    Concepts: Uniform linear axis subdivision.
    Places used: `_plot_model_comparison()`, `_plot_pr_curves()`, `_plot_round_adaptation()`,
                 `_plot_ablation_and_errors()`.
    Output: Before: bounds `[lo, hi]` and tick count. After: list of float tick positions.
    """
    if count <= 1 or hi <= lo:
        return [lo]
    step = (hi - lo) / (count - 1)
    return [lo + i * step for i in range(count)]


def _draw_badge(
    lines: list[str],
    x: float,
    y: float,
    text: str,
    fg: str,
    bg: str,
    font_size: float = 9.5,
) -> float:
    """
    Draw a rounded privacy-tier badge pill and return its rendered pixel width.

    Use: Highlights privacy assumptions (`LOCAL SILO`, `FEDERATED`, `NON-PRIVATE REF`) visually.
    How it works: Estimates pill width from character count, emits tinted `<rect>` with matching
                  stroke, and centers bold escaped text vertically inside the pill.
    Concepts: Compact inline SVG badge component.
    Places used: `_plot_model_comparison()`, `_plot_pr_curves()`.
    Output: Before: coordinates, text, and colors. After: pill SVG elements appended & width returned.
    """
    clean = str(text)
    pw = max(62.0, len(clean) * (font_size * 0.62) + 14.0)
    ph = font_size + 7.0
    lines.append(
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{pw:.1f}" height="{ph:.1f}" rx="4" '
        f'fill="{bg}" stroke="{fg}" stroke-width="1" stroke-opacity="0.7"/>'
    )
    lines.append(
        f'<text x="{x + pw / 2:.1f}" y="{y + ph - 4.5:.1f}" text-anchor="middle" '
        f'font-family="{_FONT}" font-size="{font_size:.1f}" font-weight="700" fill="{fg}">'
        f'{escape(clean, quote=True)}</text>'
    )
    return pw


def _parse_comparison_rows(test_results: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Normalize `test_results["multi_seed_comparison"]` or `test_results["comparison_table"]` into rows.

    Use: Accepts list-of-dicts, `comparison_table_summary` wrappers, or arm-keyed dicts uniformly.
    How it works: Prefers `multi_seed_comparison` when non-empty (preserving multi-seed `std`),
                  falls back to `comparison_table`, and parses Overall AP, Known Macro Recall,
                  Recipient Emerging Recall, and Test FPR per arm.
    Concepts: Schema-resilient tabular extraction for Stage 5 model comparisons.
    Places used: `_plot_model_comparison()`.
    Output: Before: raw `test_results` dict. After: normalized list of arm metric dicts.
    """
    raw = test_results.get("multi_seed_comparison")
    if isinstance(raw, dict) and "comparison_table_summary" in raw:
        raw = raw["comparison_table_summary"]
    if not raw:
        raw = test_results.get("comparison_table")

    items: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw, list):
        for idx, row in enumerate(raw):
            if isinstance(row, dict):
                name = str(row.get("arm_name") or row.get("name") or f"arm_{idx}")
                items.append((name, row))
    elif isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, dict):
                name = str(v.get("arm_name") or k)
                items.append((name, v))

    parsed: list[dict[str, Any]] = []
    for name, row in items:
        ap, ap_std = _extract_stat(
            row,
            ("overall_ap", "test_ap", "mean_recipient_ap", "average_precision", "ap"),
            ("overall_ap_std", "test_ap_std", "mean_recipient_ap_std", "ap_std"),
        )
        known, known_std = _extract_stat(
            row,
            ("mean_recipient_known_macro_recall", "known_macro_recall", "mean_known_macro_recall"),
            ("mean_recipient_known_macro_recall_std", "known_macro_recall_std"),
        )
        emg, emg_std = _extract_stat(
            row,
            ("mean_recipient_emerging_recall", "emerging_recall", "recipient_emerging_recall"),
            ("mean_recipient_emerging_recall_std", "emerging_recall_std"),
        )
        fpr, fpr_std = _extract_stat(
            row,
            ("test_fpr", "mean_recipient_fpr", "overall_fpr", "fpr"),
            ("test_fpr_std", "mean_recipient_fpr_std", "overall_fpr_std", "fpr_std"),
        )
        if ap is None and known is None and emg is None and fpr is None:
            continue
        parsed.append(
            {
                "arm_name": name,
                "privacy_scope": str(row.get("privacy_scope", "")),
                "ap": (ap or 0.0, ap_std),
                "known": (known or 0.0, known_std),
                "emerging": (emg or 0.0, emg_std),
                "fpr": (fpr or 0.0, fpr_std),
            }
        )
    return parsed


def _plot_model_comparison(test_results: dict[str, Any], out_path: str) -> str:
    """
    Render grouped horizontal bars for `Test_Jun` arms (AP, Known Recall, Emerging Recall, Test FPR).

    Use: Produces `<plots_dir>/stage5_model_comparison.svg` comparing privacy-bounded arms vs refs.
    How it works: Normalizes `comparison_table` / `multi_seed_comparison`, splits metrics into a
                  left `[0, max_score]` grouped bar panel (Overall AP, Known Macro Recall,
                  Recipient Emerging Recall) and an aligned right Test FPR panel with a dashed
                  `2.0%` budget line, drawing privacy badge pills and optional `+/- std` whiskers.
    Concepts: Dual-scale aligned multi-metric comparison avoiding FPR visual compression.
    Places used: `generate_stage5_plots()`.
    Output: Before: `test_results` dict and output path. After: written SVG file path.
    """
    title = "Stage 5 Test_Jun Model Comparison"
    subtitle = "Overall AP, Known Macro Recall, Recipient Emerging Recall & Test FPR (2% Target Budget)"
    rows = _parse_comparison_rows(test_results)
    if not rows:
        return _render_fallback_svg(out_path, title, subtitle, "No comparison_table data available")

    w = 1080
    y_top = 114
    row_h = 74
    h = max(330, y_top + len(rows) * row_h + 44)
    lines = _svg_start(w, h, title, subtitle)

    legend_items = (
        ("Overall AP", _COLORS["blue"]),
        ("Known Macro Recall", _COLORS["teal"]),
        ("Recipient Emerging Recall", _COLORS["violet"]),
        ("Test FPR <= 2%", _COLORS["emerald"]),
        ("Test FPR > 2%", _COLORS["rose"]),
    )
    lx = 28.0
    for lbl, col in legend_items:
        lines.append(f'<rect x="{lx:.1f}" y="72" width="11" height="11" rx="2" fill="{col}"/>')
        lines.append(f'<text x="{lx + 16:.1f}" y="82" font-family="{_FONT}" font-size="11" fill="{_COLORS["text"]}">{escape(lbl, quote=True)}</text>')
        lx += 28.0 + len(lbl) * 6.5 + 10.0

    mx0, mx1 = 272.0, 712.0
    fx0, fx1 = 830.0, 1006.0
    mw, fw = mx1 - mx0, fx1 - fx0
    y_end = float(y_top + len(rows) * row_h - 8)

    lines.append(f'<rect x="{mx0 - 10:.1f}" y="{y_top - 14:.1f}" width="{mw + 96:.1f}" height="{y_end - y_top + 22:.1f}" rx="8" fill="{_COLORS["panel"]}"/>')
    lines.append(f'<rect x="{fx0 - 10:.1f}" y="{y_top - 14:.1f}" width="{fw + 58:.1f}" height="{y_end - y_top + 22:.1f}" rx="8" fill="{_COLORS["panel"]}"/>')

    max_score_raw = max((r[k][0] + r[k][1]) for r in rows for k in ("ap", "known", "emerging"))
    max_score = _ceil_step(max_score_raw * 1.12, 0.1, minimum=0.3, maximum=1.0)
    max_fpr_raw = max((r["fpr"][0] + r["fpr"][1]) for r in rows)
    max_fpr = _ceil_step(max(max_fpr_raw * 1.2, 0.025), 0.01, minimum=0.03, maximum=1.0)

    for tick in _nice_ticks(0.0, max_score, 5):
        tx = mx0 + (tick / max_score) * mw
        lines.append(f'<line x1="{tx:.1f}" y1="{y_top - 6:.1f}" x2="{tx:.1f}" y2="{y_end:.1f}" stroke="{_COLORS["grid"]}" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{tx:.1f}" y="{y_end + 18:.1f}" text-anchor="middle" font-family="{_FONT}" font-size="10.5" fill="{_COLORS["muted"]}">{tick:.2f}</text>')

    for tick in _nice_ticks(0.0, max_fpr, 4):
        tx = fx0 + (tick / max_fpr) * fw
        lines.append(f'<line x1="{tx:.1f}" y1="{y_top - 6:.1f}" x2="{tx:.1f}" y2="{y_end:.1f}" stroke="{_COLORS["grid"]}" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{tx:.1f}" y="{y_end + 18:.1f}" text-anchor="middle" font-family="{_FONT}" font-size="10.5" fill="{_COLORS["muted"]}">{tick * 100:.1f}%</text>')

    ref_x = fx0 + min(1.0, 0.02 / max_fpr) * fw
    lines.append(f'<line x1="{ref_x:.1f}" y1="{y_top - 8:.1f}" x2="{ref_x:.1f}" y2="{y_end + 2:.1f}" stroke="{_COLORS["amber"]}" stroke-width="1.8" stroke-dasharray="5,4"/>')
    lines.append(f'<text x="{ref_x:.1f}" y="{y_top - 18:.1f}" text-anchor="middle" font-family="{_FONT}" font-size="10.5" font-weight="700" fill="{_COLORS["amber"]}">2.0% Budget</text>')
    lines.append(f'<text x="{(mx0 + mx1) / 2:.1f}" y="{y_top - 18:.1f}" text-anchor="middle" font-family="{_FONT}" font-size="10.5" font-weight="600" fill="{_COLORS["muted"]}">Detection &amp; Ranking Score (0.00 - {max_score:.2f})</text>')

    metric_specs = (("ap", _COLORS["blue"]), ("known", _COLORS["teal"]), ("emerging", _COLORS["violet"]))
    for i, row in enumerate(rows):
        ry = float(y_top + i * row_h)
        if i > 0:
            lines.append(f'<line x1="28" y1="{ry - 6:.1f}" x2="{w - 28}" y2="{ry - 6:.1f}" stroke="{_COLORS["grid"]}" stroke-opacity="0.45"/>')

        arm_lbl = row["arm_name"][:32]
        lines.append(f'<text x="28" y="{ry + 21:.1f}" font-family="{_FONT}" font-size="12" font-weight="700" fill="{_COLORS["text"]}">{escape(arm_lbl, quote=True)}</text>')
        b_lbl, b_fg, b_bg = _classify_privacy_badge(row["arm_name"], row["privacy_scope"])
        _draw_badge(lines, 28.0, ry + 29.0, b_lbl, b_fg, b_bg, font_size=9.0)

        for m_idx, (m_key, col) in enumerate(metric_specs):
            val, std = row[m_key]
            by = ry + m_idx * 18.0 + 3.0
            bw = max(2.0, min(mw, (max(0.0, val) / max_score) * mw))
            lines.append(f'<rect x="{mx0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="14" rx="3" fill="{col}" fill-opacity="0.9"/>')
            end_x = mx0 + bw
            if std > 1e-6:
                lo_x = mx0 + max(0.0, (val - std) / max_score) * mw
                hi_x = mx0 + min(1.0, (val + std) / max_score) * mw
                cy = by + 7.0
                lines.append(f'<line x1="{lo_x:.1f}" y1="{cy:.1f}" x2="{hi_x:.1f}" y2="{cy:.1f}" stroke="{_COLORS["text"]}" stroke-width="1.3"/>')
                lines.append(f'<line x1="{hi_x:.1f}" y1="{cy - 3:.1f}" x2="{hi_x:.1f}" y2="{cy + 3:.1f}" stroke="{_COLORS["text"]}" stroke-width="1.3"/>')
                end_x = max(end_x, hi_x)
            val_txt = f"{val:.3f}+/-{std:.3f}" if std > 1e-6 else f"{val:.3f}"
            lines.append(f'<text x="{end_x + 6:.1f}" y="{by + 11:.1f}" font-family="{_FONT}" font-size="10" fill="{_COLORS["text"]}">{escape(val_txt, quote=True)}</text>')

        fpr_v, fpr_s = row["fpr"]
        fpr_col = _COLORS["emerald"] if fpr_v <= 0.0205 else _COLORS["rose"]
        fbw = max(2.0, min(fw, (max(0.0, fpr_v) / max_fpr) * fw))
        fby = ry + 18.0
        lines.append(f'<rect x="{fx0:.1f}" y="{fby:.1f}" width="{fbw:.1f}" height="22" rx="4" fill="{fpr_col}" fill-opacity="0.9"/>')
        f_end = fx0 + fbw
        if fpr_s > 1e-6:
            lo_x = fx0 + max(0.0, (fpr_v - fpr_s) / max_fpr) * fw
            hi_x = fx0 + min(1.0, (fpr_v + fpr_s) / max_fpr) * fw
            cy = fby + 11.0
            lines.append(f'<line x1="{lo_x:.1f}" y1="{cy:.1f}" x2="{hi_x:.1f}" y2="{cy:.1f}" stroke="{_COLORS["text"]}" stroke-width="1.3"/>')
            f_end = max(f_end, hi_x)
        lines.append(f'<text x="{f_end + 6:.1f}" y="{fby + 15:.1f}" font-family="{_FONT}" font-size="11" font-weight="600" fill="{_COLORS["text"]}">{fpr_v * 100:.2f}%</text>')

    return _write_svg(out_path, lines)


def _downsample_pr_points(
    recall: Sequence[Any],
    precision: Sequence[Any],
    max_points: int = 300,
) -> list[tuple[float, float]]:
    """
    Sanitize, sort by ascending recall, and thin large Precision-Recall curves losslessly.

    Use: Keeps SVG files lightweight (<50 KB) even when fed raw 17k-point `Test_Jun` sklearn curves.
    How it works: Filters finite pairs clamped to `[0, 1]`, sorts ascending by recall, and retains
                  endpoints plus vertices exceeding a minimum L1 change threshold.
    Concepts: Arc-preserving polyline decimation for Precision-Recall curves.
    Places used: `_plot_pr_curves()`.
    Output: Before: raw precision & recall sequences. After: cleaned list of `(recall, precision)` tuples.
    """
    pts: list[tuple[float, float]] = []
    for r_raw, p_raw in zip(recall, precision):
        r_v = _safe_float(r_raw)
        p_v = _safe_float(p_raw)
        if r_v is not None and p_v is not None:
            pts.append((min(1.0, max(0.0, r_v)), min(1.0, max(0.0, p_v))))
    if len(pts) < 2:
        return pts
    pts.sort(key=lambda pair: (pair[0], -pair[1]))
    if len(pts) <= max_points:
        return pts

    step_tol = max(0.002, 1.8 / max_points)
    thinned = [pts[0]]
    last_r, last_p = pts[0]
    for r_v, p_v in pts[1:-1]:
        if abs(r_v - last_r) >= step_tol or abs(p_v - last_p) >= step_tol:
            thinned.append((r_v, p_v))
            last_r, last_p = r_v, p_v
    thinned.append(pts[-1])
    if len(thinned) > max_points:
        stride = max(1, len(thinned) // max_points)
        thinned = thinned[::stride]
        if thinned[-1] != pts[-1]:
            thinned.append(pts[-1])
    return thinned


def _plot_pr_curves(test_results: dict[str, Any], out_path: str) -> str:
    """
    Render multi-series `Test_Jun` Precision-Recall curves with random baseline and AP legend.

    Use: Produces `<plots_dir>/stage5_pr_curves.svg` from `test_results["pr_curves"]`.
    How it works: Validates and thins each series `(precision, recall, ap, privacy_tag)`, infers or
                  reads positive prevalence for the dashed random-classifier baseline, plots vector
                  polylines (dashed for non-private references), and builds a clean right-hand legend.
    Concepts: Imbalanced fraud detection AUPRC visualization with explicit privacy markers.
    Places used: `generate_stage5_plots()`.
    Output: Before: `test_results` dict and output path. After: written SVG file path.
    """
    title = "Stage 5 Test_Jun Precision-Recall Curves"
    subtitle = "Held-out Jun 2026 ranking performance (canonical seed=42; 3-seed means in model_comparison) vs. random baseline"
    raw_curves = test_results.get("pr_curves")
    if not isinstance(raw_curves, dict) or not raw_curves:
        return _render_fallback_svg(out_path, title, subtitle, "No pr_curves data available")

    valid_series: list[dict[str, Any]] = []
    endpoint_prevs: list[float] = []
    for name, payload in raw_curves.items():
        if not isinstance(payload, dict):
            continue
        rec_seq = payload.get("recall") or []
        prec_seq = payload.get("precision") or []
        pts = _downsample_pr_points(rec_seq, prec_seq)
        if len(pts) < 2:
            continue
        ap_val = _safe_float(payload.get("ap"))
        if ap_val is None:
            ap_val = sum((pts[i][0] - pts[i - 1][0]) * pts[i][1] for i in range(1, len(pts)))
        if pts[-1][0] >= 0.98 and pts[-1][1] <= 0.5:
            endpoint_prevs.append(pts[-1][1])
        valid_series.append(
            {
                "name": str(name),
                "pts": pts,
                "ap": float(ap_val),
                "privacy_tag": str(payload.get("privacy_tag", "")),
            }
        )

    if not valid_series:
        return _render_fallback_svg(out_path, title, subtitle, "No valid PR curve points available")

    prev = _first_finite(test_results, ("baseline_prevalence", "test_prevalence", "prevalence"))
    if prev is None and endpoint_prevs:
        endpoint_prevs.sort()
        prev = endpoint_prevs[len(endpoint_prevs) // 2]
    if prev is None:
        prev = 0.013

    w, h = 1040, max(500, 120 + len(valid_series) * 58)
    px0, py0, px1, py1 = 78.0, 86.0, 622.0, float(h - 62)
    pw, ph = px1 - px0, py1 - py0
    lines = _svg_start(w, h, title, subtitle)

    lines.append(f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{pw:.1f}" height="{ph:.1f}" rx="6" fill="{_COLORS["panel"]}" stroke="{_COLORS["border"]}"/>')
    for tick in _nice_ticks(0.0, 1.0, 6):
        gx = px0 + tick * pw
        gy = py1 - tick * ph
        lines.append(f'<line x1="{gx:.1f}" y1="{py0:.1f}" x2="{gx:.1f}" y2="{py1:.1f}" stroke="{_COLORS["grid"]}" stroke-dasharray="3,3"/>')
        lines.append(f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px1:.1f}" y2="{gy:.1f}" stroke="{_COLORS["grid"]}" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{gx:.1f}" y="{py1 + 18:.1f}" text-anchor="middle" font-family="{_FONT}" font-size="11" fill="{_COLORS["muted"]}">{tick:.1f}</text>')
        lines.append(f'<text x="{px0 - 10:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-family="{_FONT}" font-size="11" fill="{_COLORS["muted"]}">{tick:.1f}</text>')

    lines.append(f'<text x="{(px0 + px1) / 2:.1f}" y="{py1 + 40:.1f}" text-anchor="middle" font-family="{_FONT}" font-size="12" font-weight="600" fill="{_COLORS["text"]}">Recall</text>')
    lines.append(f'<text x="24" y="{(py0 + py1) / 2:.1f}" text-anchor="middle" transform="rotate(-90 24 {(py0 + py1) / 2:.1f})" font-family="{_FONT}" font-size="12" font-weight="600" fill="{_COLORS["text"]}">Precision</text>')

    by = py1 - min(1.0, max(0.0, prev)) * ph
    lines.append(f'<line x1="{px0:.1f}" y1="{by:.1f}" x2="{px1:.1f}" y2="{by:.1f}" stroke="{_COLORS["muted"]}" stroke-width="1.6" stroke-dasharray="6,4"/>')
    lines.append(f'<text x="{px1 - 8:.1f}" y="{max(py0 + 14, by - 7):.1f}" text-anchor="end" font-family="{_FONT}" font-size="10.5" font-weight="600" fill="{_COLORS["muted"]}">Random Baseline ({prev:.3f})</text>')

    lx, ly, lw = 644.0, py0, 370.0
    lh = max(140.0, 48.0 + len(valid_series) * 54.0)
    lines.append(f'<rect x="{lx:.1f}" y="{ly:.1f}" width="{lw:.1f}" height="{lh:.1f}" rx="8" fill="{_COLORS["panel"]}" stroke="{_COLORS["border"]}"/>')
    lines.append(f'<text x="{lx + 14:.1f}" y="{ly + 24:.1f}" font-family="{_FONT}" font-size="12.5" font-weight="700" fill="{_COLORS["text"]}">Models &amp; Average Precision</text>')

    for idx, s in enumerate(valid_series):
        col = _PALETTE[idx % len(_PALETTE)]
        b_lbl, b_fg, b_bg = _classify_privacy_badge(s["name"], s["privacy_tag"])
        is_ref = b_lbl == "NON-PRIVATE REF"
        dash_attr = ' stroke-dasharray="7,4"' if is_ref else ""
        stroke_w = "2.7" if ("tuned" in s["name"].lower() or idx == 0) else "2.1"
        coords = " ".join(f"{px0 + r * pw:.1f},{py1 - p * ph:.1f}" for r, p in s["pts"])
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="{stroke_w}"{dash_attr} points="{coords}"/>')

        ey = ly + 42.0 + idx * 54.0
        lines.append(f'<line x1="{lx + 14:.1f}" y1="{ey + 6:.1f}" x2="{lx + 38:.1f}" y2="{ey + 6:.1f}" stroke="{col}" stroke-width="2.8"{dash_attr}/>')
        lines.append(f'<text x="{lx + 46:.1f}" y="{ey + 10:.1f}" font-family="{_FONT}" font-size="11.5" font-weight="700" fill="{_COLORS["text"]}">{escape(s["name"][:36], quote=True)}</text>')
        lines.append(f'<text x="{lx + lw - 12:.1f}" y="{ey + 10:.1f}" text-anchor="end" font-family="{_FONT}" font-size="11" font-weight="700" fill="{col}">AP {s["ap"]:.4f}</text>')
        _draw_badge(lines, lx + 46.0, ey + 17.0, b_lbl, b_fg, b_bg, font_size=8.5)

    return _write_svg(out_path, lines)


def _normalize_round_traces(test_results: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """
    Normalize `test_results["round_traces"]` into `{strategy_name: [ordered_round_dicts]}`.

    Use: Supports multi-strategy `round_traces` dicts (`fedavg_baseline`, `fedavg_tuned`), nested
         `round_trace` wrappers, or single-list `round_trace` inputs seamlessly.
    How it works: Extracts round IDs (`R1..R8`), emerging recall `(mean, std)`, and known macro
                  recall `(mean, std)` per entry via `_extract_stat`.
    Concepts: Uniform round trajectory normalization across single-seed and multi-seed logs.
    Places used: `_plot_round_adaptation()`.
    Output: Before: raw `test_results` dict. After: `{series_name: list_of_round_dicts}`.
    """
    raw = test_results.get("round_traces")
    if raw is None and isinstance(test_results.get("round_trace"), list):
        raw = {"fedavg_baseline": test_results["round_trace"]}
    if not raw:
        return {}
    if isinstance(raw, list):
        raw = {"fedavg_tuned": raw}
    if not isinstance(raw, dict):
        return {}

    out: dict[str, list[dict[str, Any]]] = {}
    for arm_name, payload in raw.items():
        seq = payload.get("round_trace") if isinstance(payload, dict) else payload
        if not isinstance(seq, list) or not seq:
            continue
        norm_pts: list[dict[str, Any]] = []
        for idx, item in enumerate(seq):
            if not isinstance(item, dict):
                continue
            rid = str(item.get("round_id") or item.get("round") or f"R{idx + 1}")
            if rid.isdigit():
                rid = f"R{rid}"
            emg_m, emg_s = _extract_stat(
                item,
                ("mean_recipient_emerging_recall", "recipient_emerging_recall", "emerging_recall"),
                ("mean_recipient_emerging_recall_std", "recipient_emerging_recall_std", "emerging_recall_std"),
            )
            kn_m, kn_s = _extract_stat(
                item,
                ("mean_recipient_known_macro_recall", "known_macro_recall", "mean_known_macro_recall", "known_recall"),
                ("mean_recipient_known_macro_recall_std", "known_macro_recall_std", "mean_known_macro_recall_std"),
            )
            if emg_m is None and kn_m is None:
                continue
            norm_pts.append(
                {
                    "round_id": rid,
                    "emg_mean": emg_m,
                    "emg_std": emg_s,
                    "known_mean": kn_m,
                    "known_std": kn_s,
                }
            )
        if norm_pts:
            out[str(arm_name)] = norm_pts
    return out


def _draw_round_series(
    lines: list[str],
    pts: Sequence[dict[str, Any]],
    round_x: dict[str, float],
    mean_key: str,
    std_key: str,
    py0: float,
    py1: float,
    y_min: float,
    y_max: float,
    color: str,
    is_dashed: bool,
    annotate_rounds: set[str],
) -> None:
    """
    Draw optional `mean +/- std` error band polygon, polyline, markers, and callouts on a round panel.

    Use: Shared panel curve renderer avoiding duplicated logic between emerging and known panels.
    How it works: Maps valid points to `(x, y)` coordinates inside `[py0, py1]`, emits translucent
                  shaded polygon when `std > 1e-6`, draws main line and dots, and labels key rounds.
    Concepts: Reusable two-panel time-series primitive with multi-seed dispersion shading.
    Places used: `_plot_round_adaptation()`.
    Output: Before: panel geometry and series data. After: SVG elements appended to `lines`.
    """
    valid = [p for p in pts if p.get(mean_key) is not None and p["round_id"] in round_x]
    if not valid:
        return
    span = max(1e-6, y_max - y_min)
    ph = py1 - py0

    y_coords = [
        py1 - ((min(y_max, max(y_min, float(p[mean_key]))) - y_min) / span) * ph
        for p in valid
    ]

    if any((p.get(std_key) or 0.0) > 1e-6 for p in valid) and len(valid) >= 2:
        upper = [
            f"{round_x[p['round_id']]:.1f},"
            f"{py1 - ((min(y_max, max(y_min, float(p[mean_key]) + float(p[std_key]))) - y_min) / span) * ph:.1f}"
            for p in valid
        ]
        lower = [
            f"{round_x[p['round_id']]:.1f},"
            f"{py1 - ((min(y_max, max(y_min, float(p[mean_key]) - float(p[std_key]))) - y_min) / span) * ph:.1f}"
            for p in reversed(valid)
        ]
        lines.append(f'<polygon fill="{color}" fill-opacity="0.18" stroke="none" points="{" ".join(upper + lower)}"/>')

    coords = " ".join(f"{round_x[p['round_id']]:.1f},{cy:.1f}" for p, cy in zip(valid, y_coords))
    dash = ' stroke-dasharray="6,4"' if is_dashed else ""
    lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.6"{dash} points="{coords}"/>')

    for p, cy in zip(valid, y_coords):
        cx = round_x[p["round_id"]]
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.2" fill="{color}" stroke="{_COLORS["bg"]}" stroke-width="1.3"/>')
        if p["round_id"] in annotate_rounds:
            ly = max(py0 + 13.0, cy - 9.0)
            lines.append(f'<text x="{cx:.1f}" y="{ly:.1f}" text-anchor="middle" font-family="{_FONT}" font-size="10" font-weight="600" fill="{color}">{p[mean_key]:.3f}</text>')


def _plot_round_adaptation(test_results: dict[str, Any], out_path: str) -> str:
    """
    Render two-panel `R1..R8` adaptation chart comparing `fedavg_baseline` vs `fedavg_tuned`.

    Use: Produces `<plots_dir>/stage5_round_adaptation.svg` highlighting delayed emergence transfer
         (`R4` onset, `R5` confirmation release) and known-pattern retention (`R4` baseline line).
    How it works: Normalizes `test_results["round_traces"]`, renders top emerging-recall trajectories
                  with `+/- std` bands and vertical `R4`/`R5` dashed markers, and renders bottom
                  known-pattern macro recall trajectories alongside the horizontal `R4` baseline line.
    Concepts: Delayed-label federated adaptation dynamics & catastrophic forgetting diagnostics.
    Places used: `generate_stage5_plots()`.
    Output: Before: `test_results` dict and output path. After: written SVG file path.
    """
    title = "Stage 5 Round-by-Round Adaptation Dynamics (R1-R8)"
    subtitle = "fedavg_baseline vs. fedavg_tuned on Test_Jun (Emerging Transfer & Known Retention)"
    traces = _normalize_round_traces(test_results)
    if not traces:
        return _render_fallback_svg(out_path, title, subtitle, "No round_traces data available")

    ordered_rounds: list[str] = []
    for pts in traces.values():
        for p in pts:
            if p["round_id"] not in ordered_rounds:
                ordered_rounds.append(p["round_id"])
    if not ordered_rounds:
        return _render_fallback_svg(out_path, title, subtitle, "No valid round points available")

    w, h = 940, 620
    px0, px1 = 78.0, 906.0
    pw = px1 - px0
    top_y0, top_y1 = 112.0, 324.0
    bot_y0, bot_y1 = 378.0, 566.0
    lines = _svg_start(w, h, title, subtitle)

    series_colors = {"fedavg_baseline": _COLORS["amber"], "fedavg_tuned": _COLORS["emerald"]}
    lx = 28.0
    for idx, s_name in enumerate(traces.keys()):
        col = series_colors.get(s_name, _PALETTE[idx % len(_PALETTE)])
        is_base = "baseline" in s_name.lower() or "before" in s_name.lower()
        dash = ' stroke-dasharray="6,4"' if is_base else ""
        lines.append(f'<line x1="{lx:.1f}" y1="78" x2="{lx + 24:.1f}" y2="78" stroke="{col}" stroke-width="2.8"{dash}/>')
        lines.append(f'<text x="{lx + 30:.1f}" y="82" font-family="{_FONT}" font-size="11.5" font-weight="700" fill="{_COLORS["text"]}">{escape(s_name, quote=True)}</text>')
        lx += 36.0 + len(s_name) * 6.8 + 16.0
    has_std = any((p["emg_std"] > 1e-6 or p["known_std"] > 1e-6) for pts in traces.values() for p in pts)
    if has_std:
        lines.append(f'<rect x="{lx:.1f}" y="72" width="16" height="11" rx="2" fill="{_COLORS["emerald"]}" fill-opacity="0.24"/>')
        lines.append(f'<text x="{lx + 22:.1f}" y="82" font-family="{_FONT}" font-size="11" fill="{_COLORS["muted"]}">+/-1 std band</text>')

    lines.append(f'<rect x="{px0:.1f}" y="{top_y0:.1f}" width="{pw:.1f}" height="{top_y1 - top_y0:.1f}" rx="6" fill="{_COLORS["panel"]}" stroke="{_COLORS["border"]}"/>')
    lines.append(f'<rect x="{px0:.1f}" y="{bot_y0:.1f}" width="{pw:.1f}" height="{bot_y1 - bot_y0:.1f}" rx="6" fill="{_COLORS["panel"]}" stroke="{_COLORS["border"]}"/>')
    lines.append(f'<text x="{px0 + 12:.1f}" y="{top_y0 + 18:.1f}" font-family="{_FONT}" font-size="12" font-weight="700" fill="{_COLORS["text"]}">Mean Recipient Emerging Recall</text>')
    lines.append(f'<text x="{px0 + 12:.1f}" y="{bot_y0 + 18:.1f}" font-family="{_FONT}" font-size="12" font-weight="700" fill="{_COLORS["text"]}">Known-Pattern Macro Recall (Retention)</text>')

    n_r = len(ordered_rounds)
    x_pad = 36.0
    step_x = (pw - 2 * x_pad) / max(n_r - 1, 1)
    round_x = {rid: (px0 + pw / 2 if n_r == 1 else px0 + x_pad + i * step_x) for i, rid in enumerate(ordered_rounds)}

    for rid, rx in round_x.items():
        lines.append(f'<line x1="{rx:.1f}" y1="{top_y0 + 26:.1f}" x2="{rx:.1f}" y2="{top_y1:.1f}" stroke="{_COLORS["grid"]}" stroke-opacity="0.5"/>')
        lines.append(f'<line x1="{rx:.1f}" y1="{bot_y0 + 26:.1f}" x2="{rx:.1f}" y2="{bot_y1:.1f}" stroke="{_COLORS["grid"]}" stroke-opacity="0.5"/>')
        lines.append(f'<text x="{rx:.1f}" y="{bot_y1 + 20:.1f}" text-anchor="middle" font-family="{_FONT}" font-size="11.5" font-weight="600" fill="{_COLORS["text"]}">{escape(rid, quote=True)}</text>')

    event_markers = (("R4", "R4: Emergence Onset", _COLORS["amber"], -6.0, "end"), ("R5", "R5: Confirmation Release", _COLORS["teal"], 6.0, "start"))
    for rid, elbl, ecol, dx, anchor in event_markers:
        if rid in round_x:
            ex = round_x[rid]
            lines.append(f'<line x1="{ex:.1f}" y1="{top_y0 + 24:.1f}" x2="{ex:.1f}" y2="{top_y1:.1f}" stroke="{ecol}" stroke-width="1.8" stroke-dasharray="5,4"/>')
            lines.append(f'<line x1="{ex:.1f}" y1="{bot_y0 + 24:.1f}" x2="{ex:.1f}" y2="{bot_y1:.1f}" stroke="{ecol}" stroke-width="1.3" stroke-dasharray="4,4" stroke-opacity="0.65"/>')
            lines.append(f'<text x="{ex + dx:.1f}" y="{top_y0 + 36:.1f}" text-anchor="{anchor}" font-family="{_FONT}" font-size="10.5" font-weight="700" fill="{ecol}">{escape(elbl, quote=True)}</text>')

    emg_vals = [(p["emg_mean"] + p["emg_std"]) for pts in traces.values() for p in pts if p["emg_mean"] is not None]
    emg_max = _ceil_step((max(emg_vals) * 1.15) if emg_vals else 0.3, 0.1, minimum=0.2, maximum=1.0)
    for tick in _nice_ticks(0.0, emg_max, 5):
        gy = top_y1 - (tick / emg_max) * (top_y1 - (top_y0 + 32.0))
        lines.append(f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px1:.1f}" y2="{gy:.1f}" stroke="{_COLORS["grid"]}" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{px0 - 8:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-family="{_FONT}" font-size="10.5" fill="{_COLORS["muted"]}">{tick:.2f}</text>')

    kn_vals = [p["known_mean"] for pts in traces.values() for p in pts if p["known_mean"] is not None]
    kn_hi_vals = [(p["known_mean"] + p["known_std"]) for pts in traces.values() for p in pts if p["known_mean"] is not None]
    kn_min = max(0.0, math.floor((min(kn_vals) - 0.06) * 20) / 20) if kn_vals and min(kn_vals) >= 0.15 else 0.0
    kn_max = _ceil_step((max(kn_hi_vals) + 0.04) if kn_hi_vals else 0.5, 0.1, minimum=max(0.3, kn_min + 0.2), maximum=1.0)
    for tick in _nice_ticks(kn_min, kn_max, 5):
        gy = bot_y1 - ((tick - kn_min) / max(1e-6, kn_max - kn_min)) * (bot_y1 - (bot_y0 + 32.0))
        lines.append(f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px1:.1f}" y2="{gy:.1f}" stroke="{_COLORS["grid"]}" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{px0 - 8:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-family="{_FONT}" font-size="10.5" fill="{_COLORS["muted"]}">{tick:.2f}</text>')

    ref_arm_name = "fedavg_tuned" if "fedavg_tuned" in traces else next(iter(traces.keys()))
    ref_pts = traces[ref_arm_name]
    r4_kn = next((p["known_mean"] for p in ref_pts if p["round_id"] == "R4" and p["known_mean"] is not None), None)
    if r4_kn is not None:
        ry = bot_y1 - ((r4_kn - kn_min) / max(1e-6, kn_max - kn_min)) * (bot_y1 - (bot_y0 + 32.0))
        lines.append(f'<line x1="{px0:.1f}" y1="{ry:.1f}" x2="{px1:.1f}" y2="{ry:.1f}" stroke="{_COLORS["muted"]}" stroke-width="1.5" stroke-dasharray="6,4"/>')
        lines.append(f'<text x="{px0 + 10:.1f}" y="{max(bot_y0 + 34.0, ry - 6.0):.1f}" text-anchor="start" font-family="{_FONT}" font-size="10" font-weight="600" fill="{_COLORS["muted"]}">{escape(f"R4 Reference ({ref_arm_name}: {r4_kn:.3f})", quote=True)}</text>')

    ann_rounds = {ordered_rounds[0], ordered_rounds[-1], "R4", "R5", "R8"}
    for idx, (s_name, pts) in enumerate(traces.items()):
        col = series_colors.get(s_name, _PALETTE[idx % len(_PALETTE)])
        is_base = "baseline" in s_name.lower() or "before" in s_name.lower()
        _draw_round_series(lines, pts, round_x, "emg_mean", "emg_std", top_y0 + 32.0, top_y1, 0.0, emg_max, col, is_base, ann_rounds)
        _draw_round_series(lines, pts, round_x, "known_mean", "known_std", bot_y0 + 32.0, bot_y1, kn_min, kn_max, col, is_base, {ordered_rounds[-1]})

    return _write_svg(out_path, lines)


def _heat_color(val: Optional[float], vmin: float = 0.0, vmax: float = 1.0) -> tuple[str, str]:
    """
    Interpolate a continuous dark-slate -> sky-blue -> teal -> emerald tile color with high-contrast text.

    Use: Colors heatmap matrix tiles proportionally to `[0, 1]` recall/AP values while preserving legibility.
    How it works: Normalizes `val` in `[vmin, vmax]`, piecewise-linearly interpolates RGB stops
                  (`#1e293b` -> `#0369a1` -> `#0d9488` -> `#34d399`), and selects dark vs light text.
    Concepts: Perceptually legible dark-theme sequential heatmap palette.
    Places used: `_plot_per_bank_heatmap()`, `_draw_heatmap_matrix()`.
    Output: Before: optional float score. After: `(tile_fill_hex, text_fill_hex)` tuple.
    """
    if val is None or not math.isfinite(val):
        return _COLORS["panel"], _COLORS["muted"]
    t = min(1.0, max(0.0, (val - vmin) / max(1e-6, vmax - vmin)))
    stops = (
        (0.0, (30, 41, 59)),
        (0.33, (3, 105, 161)),
        (0.67, (13, 148, 136)),
        (1.0, (52, 211, 153)),
    )
    rgb = stops[-1][1]
    for idx in range(1, len(stops)):
        t0, c0 = stops[idx - 1]
        t1, c1 = stops[idx]
        if t <= t1:
            frac = (t - t0) / max(1e-6, t1 - t0)
            rgb = tuple(int(round(c0[k] + frac * (c1[k] - c0[k]))) for k in range(3))
            break
    lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    text_hex = _COLORS["bg"] if lum >= 145 else _COLORS["text"]
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}", text_hex


def _clean_bank_key(raw_key: Any) -> str:
    """
    Normalize bank identifier keys such as `"Axis [Source]"` or `"axis"` to canonical names.

    Use: Resolves bank labels consistently across heatmap input schemas.
    How it works: Strips `[...]` suffix annotations and matches case-insensitively against `CANONICAL_BANKS`.
    Concepts: Canonical entity key normalization.
    Places used: `_parse_bank_heatmap_data()`.
    Output: Before: raw bank key string. After: canonical bank string (`Axis`, `HDFC`, etc.).
    """
    base = str(raw_key).split("[")[0].strip()
    for b in CANONICAL_BANKS:
        if base.lower() == b.lower():
            return b
    return base


def _extract_bank_metrics(bank_payload: Any) -> dict[str, Optional[float]]:
    """
    Extract the 6 per-pattern recalls plus Overall AP from one bank's breakdown payload.

    Use: Supports both `evaluate_scope_with_patterns` dicts and flat `{pattern: float}` maps.
    How it works: Looks up each canonical pattern in `per_pattern`, `known.per_pattern`, `emerging`,
                  or top-level keys, and extracts Overall AP via `_first_finite`.
    Concepts: Heterogeneous per-bank metric dictionary normalization.
    Places used: `_parse_bank_heatmap_data()`.
    Output: Before: bank breakdown dict. After: `{pattern_or_overall_ap: Optional[float]}` map.
    """
    res: dict[str, Optional[float]] = {pat: None for pat in CANONICAL_PATTERNS}
    res["overall_ap"] = None
    if not isinstance(bank_payload, dict):
        return res

    per_pat = bank_payload.get("per_pattern") if isinstance(bank_payload.get("per_pattern"), dict) else {}
    known_pat = ((bank_payload.get("known") or {}).get("per_pattern")) if isinstance(bank_payload.get("known"), dict) else {}
    for pat in CANONICAL_PATTERNS:
        cand: Any = None
        if pat in per_pat:
            cand = per_pat[pat]
        elif isinstance(known_pat, dict) and pat in known_pat:
            cand = known_pat[pat]
        elif pat == "possible_account_takeover" and isinstance(bank_payload.get("emerging"), dict):
            cand = bank_payload["emerging"].get("recall_at_op")
        elif pat in bank_payload:
            cand = bank_payload[pat]

        if isinstance(cand, dict):
            res[pat] = _first_finite(cand, ("recall", "recall_at_op"))
        else:
            res[pat] = _safe_float(cand)

    overall_blk = bank_payload.get("overall") if isinstance(bank_payload.get("overall"), dict) else {}
    ap_val = _first_finite(overall_blk, ("average_precision", "ap"))
    if ap_val is None:
        ap_val = _first_finite(bank_payload, ("overall_ap", "average_precision", "ap"))
    res["overall_ap"] = ap_val
    return res


def _parse_bank_heatmap_data(
    breakdown: Any,
) -> tuple[str, dict[str, dict[str, Optional[float]]], str, dict[str, dict[str, Optional[float]]]]:
    """
    Resolve `(tuned_name, tuned_by_bank, local_name, local_by_bank)` from `bank_pattern_breakdown`.

    Use: Handles either arm-keyed (`{arm: {bank: ...}}`) or bank-keyed (`{bank: {arm: ...}}`) dicts.
    How it works: Detects top-level keys matching `CANONICAL_BANKS` vs arm aliases (`fedavg_tuned`,
                  `local_only_before`, `recipient_local_only_before`, etc.), normalizing bank labels.
    Concepts: Bidirectional matrix schema adapter (`arm -> bank` or `bank -> arm`).
    Places used: `_plot_per_bank_heatmap()`.
    Output: Before: raw breakdown dict. After: 4-tuple of primary/baseline arm names and bank maps.
    """
    if not isinstance(breakdown, dict) or not breakdown:
        return "fedavg_tuned", {}, "local_only_before", {}

    bank_lc = {b.lower() for b in CANONICAL_BANKS}
    is_bank_top = any(_clean_bank_key(k).lower() in bank_lc for k in breakdown.keys())

    by_arm: dict[str, dict[str, dict[str, Optional[float]]]] = {}
    if is_bank_top:
        for bk_raw, bk_val in breakdown.items():
            if not isinstance(bk_val, dict):
                continue
            bk = _clean_bank_key(bk_raw)
            for arm_k, arm_v in bk_val.items():
                by_arm.setdefault(str(arm_k), {})[bk] = _extract_bank_metrics(arm_v)
    else:
        for arm_k, arm_v in breakdown.items():
            if not isinstance(arm_v, dict):
                continue
            inner = arm_v.get("by_bank") if isinstance(arm_v.get("by_bank"), dict) else arm_v
            bank_map: dict[str, dict[str, Optional[float]]] = {}
            for bk_raw, bk_val in inner.items():
                bk = _clean_bank_key(bk_raw)
                if bk in CANONICAL_BANKS or isinstance(bk_val, dict):
                    bank_map[bk] = _extract_bank_metrics(bk_val)
            if bank_map:
                by_arm[str(arm_k)] = bank_map

    tuned_name = next(
        (
            a
            for a in (
                "fedavg_tuned",
                "bfv_fedavg_tuned",
                "bfv_fedavg_after",
                "ckks_fedavg_tuned",
                "fedavg_after",
                "ckks_fedavg_after",
            )
            if a in by_arm
        ),
        "",
    )
    local_name = next((a for a in ("local_only_before", "recipient_local_only_before", "local_before") if a in by_arm), "")
    if not tuned_name and by_arm:
        tuned_name = next((k for k in by_arm if k != local_name), "")
    return tuned_name or "fedavg_tuned", by_arm.get(tuned_name, {}), local_name or "local_only_before", by_arm.get(local_name, {})


def _draw_heatmap_matrix(
    lines: list[str],
    y_head: float,
    heading: str,
    cols: Sequence[str],
    col_xs: Sequence[float],
    tile_w: float,
    tile_h: float,
    gap: float,
    arm_map: dict[str, dict[str, Optional[float]]],
    ref_map: Optional[dict[str, dict[str, Optional[float]]]],
) -> None:
    """
    Render one labeled 5-bank x 7-metric heatmap matrix block into `lines`.

    Use: Eliminates duplication between the `fedavg_tuned` and `local_only_before` heatmap blocks.
    How it works: Emits wrapped pattern/AP column headers, bank row labels (`Axis [Source]` highlighted),
                  color-scaled rounded tiles via `_heat_color`, and formatted score/delta numbers.
    Concepts: Parameterized matrix subplot rendering with high-contrast foreground selection.
    Places used: `_plot_per_bank_heatmap()`.
    Output: Before: layout coordinates and arm score maps. After: matrix SVG nodes appended to `lines`.
    """
    lines.append(f'<text x="28" y="{y_head:.1f}" font-family="{_FONT}" font-size="13.5" font-weight="700" fill="{_COLORS["text"]}">{escape(heading, quote=True)}</text>')
    hdr_y = y_head + 18.0
    for j, c_key in enumerate(cols):
        cx = col_xs[j] + tile_w / 2.0
        is_emg = c_key == "possible_account_takeover"
        hdr_col = _COLORS["violet"] if is_emg else (_COLORS["blue"] if c_key == "overall_ap" else _COLORS["muted"])
        if c_key == "overall_ap":
            l1, l2 = "Overall AP", "(AUPRC)"
            lines.append(f'<line x1="{col_xs[j] - 9:.1f}" y1="{hdr_y - 4:.1f}" x2="{col_xs[j] - 9:.1f}" y2="{hdr_y + 28 + len(CANONICAL_BANKS) * (tile_h + gap):.1f}" stroke="{_COLORS["border"]}" stroke-dasharray="4,3"/>')
        else:
            l1, l2 = _PATTERN_SHORT_LINES.get(c_key, (c_key, ""))
        lines.append(f'<text x="{cx:.1f}" y="{hdr_y + 8:.1f}" text-anchor="middle" font-family="{_FONT}" font-size="10.5" font-weight="700" fill="{hdr_col}">{escape(l1, quote=True)}</text>')
        if l2:
            lines.append(f'<text x="{cx:.1f}" y="{hdr_y + 20:.1f}" text-anchor="middle" font-family="{_FONT}" font-size="10" font-weight="600" fill="{hdr_col}">{escape(l2, quote=True)}</text>')

    grid_y = hdr_y + 30.0
    for r_idx, bank in enumerate(CANONICAL_BANKS):
        ry = grid_y + r_idx * (tile_h + gap)
        b_lbl = "Axis [Source]" if bank == "Axis" else bank
        b_col = _COLORS["amber"] if bank == "Axis" else _COLORS["text"]
        lines.append(f'<text x="28" y="{ry + 24:.1f}" font-family="{_FONT}" font-size="12" font-weight="700" fill="{b_col}">{escape(b_lbl, quote=True)}</text>')

        b_vals = arm_map.get(bank, {})
        r_vals = ref_map.get(bank, {}) if ref_map is not None else {}
        for j, c_key in enumerate(cols):
            tx = col_xs[j]
            val = b_vals.get(c_key)
            fill_c, txt_c = _heat_color(val, 0.0, 1.0)
            border_c = _COLORS["violet"] if c_key == "possible_account_takeover" else _COLORS["border"]
            sw = "1.5" if c_key == "possible_account_takeover" else "0.8"
            lines.append(f'<rect x="{tx:.1f}" y="{ry:.1f}" width="{tile_w:.1f}" height="{tile_h:.1f}" rx="5" fill="{fill_c}" stroke="{border_c}" stroke-width="{sw}"/>')
            cx = tx + tile_w / 2.0
            if val is None:
                lines.append(f'<text x="{cx:.1f}" y="{ry + 24:.1f}" text-anchor="middle" font-family="{_FONT}" font-size="11" fill="{_COLORS["muted"]}">N/A</text>')
            else:
                ref_v = r_vals.get(c_key) if ref_map is not None else None
                if ref_v is not None:
                    delta = val - ref_v
                    lines.append(f'<text x="{cx:.1f}" y="{ry + 17:.1f}" text-anchor="middle" font-family="{_FONT}" font-size="12" font-weight="700" fill="{txt_c}">{val:.3f}</text>')
                    lines.append(f'<text x="{cx:.1f}" y="{ry + 31:.1f}" text-anchor="middle" font-family="{_FONT}" font-size="9.5" font-weight="600" fill="{txt_c}" fill-opacity="0.9">({delta:+.3f})</text>')
                else:
                    lines.append(f'<text x="{cx:.1f}" y="{ry + 24:.1f}" text-anchor="middle" font-family="{_FONT}" font-size="12" font-weight="700" fill="{txt_c}">{val:.3f}</text>')


def _plot_per_bank_heatmap(test_results: dict[str, Any], out_path: str) -> str:
    """
    Render stacked 5-bank x (6-pattern + Overall AP) heatmaps for `fedavg_tuned` vs `local_only_before`.

    Use: Produces `<plots_dir>/stage5_per_bank_heatmap.svg` from `test_results["bank_pattern_breakdown"]`.
    How it works: Normalizes breakdown data for all 5 banks across the 6 FedShield patterns + Overall AP,
                  renders color-scaled tiles for `fedavg_tuned` (including `+/- delta` vs baseline)
                  above `local_only_before`, highlighting `Axis [Source]` and `possible_account_takeover`.
    Concepts: Cross-silo equity and per-pattern generalization heatmap visualization.
    Places used: `generate_stage5_plots()`.
    Output: Before: `test_results` dict and output path. After: written SVG file path.
    """
    title = "Stage 5 Per-Bank & Per-Pattern Heatmap (Test_Jun)"
    subtitle = "6 FedShield behavioural patterns recall + Overall AP across 5 silos (* = emerging target)"
    tuned_name, tuned_map, local_name, local_map = _parse_bank_heatmap_data(test_results.get("bank_pattern_breakdown"))
    if not tuned_map and not local_map:
        return _render_fallback_svg(out_path, title, subtitle, "No bank_pattern_breakdown data available")

    w, h = 980, 672
    lines = _svg_start(w, h, title, subtitle)

    sx = 658.0
    lines.append(f'<text x="{sx - 8:.1f}" y="42" text-anchor="end" font-family="{_FONT}" font-size="10.5" fill="{_COLORS["muted"]}">Scale 0.00 - 1.00</text>')
    for k in range(11):
        fill_c, _ = _heat_color(k / 10.0)
        lines.append(f'<rect x="{sx + k * 24:.1f}" y="29" width="24" height="14" fill="{fill_c}"/>')
    lines.append(f'<text x="{sx:.1f}" y="55" font-family="{_FONT}" font-size="9.5" fill="{_COLORS["muted"]}">0.00</text>')
    lines.append(f'<text x="{sx + 264:.1f}" y="55" text-anchor="end" font-family="{_FONT}" font-size="9.5" fill="{_COLORS["muted"]}">1.00</text>')

    cols = list(CANONICAL_PATTERNS) + ["overall_ap"]
    x_left, tile_w, tile_h, gap = 148.0, 108.0, 39.0, 5.0
    col_xs = [x_left + j * (tile_w + gap) + (14.0 if j == len(cols) - 1 else 0.0) for j in range(len(cols))]

    _draw_heatmap_matrix(
        lines, 88.0, f"{tuned_name} (Test_Jun) - Score & Delta vs. {local_name}",
        cols, col_xs, tile_w, tile_h, gap, tuned_map, local_map if local_map else None,
    )
    _draw_heatmap_matrix(
        lines, 384.0, f"{local_name} (Test_Jun Baseline)",
        cols, col_xs, tile_w, tile_h, gap, local_map, None,
    )
    return _write_svg(out_path, lines)


def _parse_ablation_rows(ablation_results: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Extract feature-group ablation delta entries (`delta_ap`, `delta_ato`) from `ablation_results`.

    Use: Supports direct delta dicts/lists or raw ablated scores paired with a `full_model` reference.
    How it works: Checks common container keys (`feature_ablation`, `feature_group_ablation`, `ablations`,
                  `groups`), resolves reference scores if present, and emits sorted group delta dicts.
    Concepts: Resilient ablation table parsing for left-panel delta-bar charts.
    Places used: `_plot_ablation_and_errors()`.
    Output: Before: `ablation_results` dict. After: list of `{group, delta_ap, delta_ato}` dicts.
    """
    raw = None
    for k in ("feature_ablation", "feature_group_ablation", "ablations", "groups"):
        if ablation_results.get(k):
            raw = ablation_results[k]
            break
    if not raw:
        return []

    ref = ablation_results.get("full_model") or ablation_results.get("full_feature_model") or ablation_results.get("baseline") or {}
    ref_ap = _first_finite(ref, ("overall_ap", "ap", "average_precision"))
    ref_ato = _first_finite(ref, ("emerging_ato_recall", "emerging_recall", "mean_recipient_emerging_recall"))

    items: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw, list):
        for idx, row in enumerate(raw):
            if isinstance(row, dict):
                g_name = str(row.get("group") or row.get("group_name") or row.get("feature_group") or row.get("name") or f"group_{idx + 1}")
                items.append((g_name, row))
    elif isinstance(raw, dict):
        for g_key, g_val in raw.items():
            if isinstance(g_val, dict):
                g_name = str(g_val.get("group") or g_val.get("group_name") or g_key)
                items.append((g_name, g_val))

    out: list[dict[str, Any]] = []
    for g_name, row in items:
        d_ap = _first_finite(row, ("delta_overall_ap", "delta_ap", "overall_ap_delta", "ap_drop"))
        if d_ap is None and ref_ap is not None:
            abs_ap = _first_finite(row, ("overall_ap", "ap", "average_precision"))
            if abs_ap is not None:
                d_ap = abs_ap - ref_ap

        d_ato = _first_finite(row, ("delta_emerging_ato_recall", "delta_emerging_recall", "delta_ato_recall", "emerging_recall_drop"))
        if d_ato is None and ref_ato is not None:
            abs_ato = _first_finite(row, ("emerging_ato_recall", "emerging_recall", "mean_recipient_emerging_recall"))
            if abs_ato is not None:
                d_ato = abs_ato - ref_ato

        if d_ap is None and d_ato is None:
            continue
        out.append({"group": g_name, "delta_ap": d_ap or 0.0, "delta_ato": d_ato or 0.0})

    out.sort(key=lambda r: -(abs(r["delta_ap"]) + abs(r["delta_ato"])))
    return out


def _extract_error_breakdowns(ablation_results: dict[str, Any]) -> tuple[dict[str, int], dict[str, int], dict[str, dict[str, int]]]:
    """
    Extract `fn_by_pattern`, `fp_by_hard_negative_flag`, and `by_bank` error counts safely.

    Use: Normalizes top-level or nested `error_analysis` / `errors` dictionaries into clean integer maps.
    How it works: Scans `ablation_results` and nested error containers, extracting integer FN/FP counts
                  from either scalar values or `{fn, fp}` sub-dicts.
    Concepts: Defensive schema lookup for Stage 5 Test_Jun error diagnostics.
    Places used: `_plot_ablation_and_errors()`.
    Output: Before: `ablation_results` dict. After: `(fn_by_pattern, fp_by_flag, by_bank)` tuple.
    """
    containers: list[dict[str, Any]] = [ablation_results]
    for k in ("error_analysis", "errors", "error_breakdown", "fedavg_tuned"):
        if isinstance(ablation_results.get(k), dict):
            containers.append(ablation_results[k])

    fn_pat: dict[str, int] = {}
    fp_flag: dict[str, int] = {}
    by_bank: dict[str, dict[str, int]] = {}

    for c in containers:
        if not fn_pat and isinstance(c.get("fn_by_pattern"), dict):
            for pat, val in c["fn_by_pattern"].items():
                cnt = val.get("fn", val.get("count")) if isinstance(val, dict) else val
                f_val = _safe_float(cnt)
                if f_val is not None:
                    fn_pat[str(pat)] = max(0, int(round(f_val)))
        if not fp_flag and isinstance(c.get("fp_by_hard_negative_flag"), dict):
            for flg, val in c["fp_by_hard_negative_flag"].items():
                cnt = val.get("fp", val.get("count")) if isinstance(val, dict) else val
                f_val = _safe_float(cnt)
                if f_val is not None:
                    fp_flag[str(flg)] = max(0, int(round(f_val)))
        if not by_bank and isinstance(c.get("by_bank"), dict):
            for bk, val in c["by_bank"].items():
                if isinstance(val, dict):
                    fp_v = _safe_float(val.get("fp", 0), 0.0) or 0.0
                    fn_v = _safe_float(val.get("fn", 0), 0.0) or 0.0
                    by_bank[str(bk)] = {"fp": max(0, int(round(fp_v))), "fn": max(0, int(round(fn_v)))}
                else:
                    fp_v = _safe_float(val)
                    if fp_v is not None:
                        by_bank[str(bk)] = {"fp": max(0, int(round(fp_v))), "fn": 0}
    return fn_pat, fp_flag, by_bank


def _plot_ablation_and_errors(ablation_results: dict[str, Any], out_path: str) -> str:
    """
    Render two-panel diagnostic figure for feature-group ablation drops and FN/FP error analysis.

    Use: Produces `<plots_dir>/stage5_ablation_and_errors.svg` from `ablation_results`.
    How it works: Left panel draws signed paired horizontal delta bars (`Delta Overall AP` and
                  `Delta Emerging ATO Recall`) around a `0.000` reference line across ablated groups;
                  Right panel renders `fn_by_pattern` bars and `fp_by_hard_negative_flag` / `by_bank`
                  breakdowns for `fedavg_tuned` on `Test_Jun`.
    Concepts: Causal feature importance ablation combined with operational error-mode decomposition.
    Places used: `generate_stage5_plots()`.
    Output: Before: `ablation_results` dict and output path. After: written SVG file path.
    """
    title = "Stage 5 Feature-Group Ablation & Error Diagnostics"
    subtitle = "Left: Ablation delta vs. full-feature model | Right: Test_Jun FN/FP breakdown (fedavg_tuned)"
    abl_rows = _parse_ablation_rows(ablation_results) if isinstance(ablation_results, dict) else []
    fn_pat, fp_flag, by_bank = _extract_error_breakdowns(ablation_results) if isinstance(ablation_results, dict) else ({}, {}, {})

    if not abl_rows and not fn_pat and not fp_flag and not by_bank:
        return _render_fallback_svg(out_path, title, subtitle, "No ablation_results or error data available")

    w = 1120
    left_h = 108 + max(len(abl_rows), 1) * 48 + 44
    right_h = 108 + max(len(fn_pat), 1) * 28 + max(len(fp_flag), len(by_bank), 1) * 28 + 140
    h = max(540, left_h, right_h)
    lines = _svg_start(w, h, title, subtitle)

    lx, ly, lw, lh = 28.0, 76.0, 534.0, float(h - 102)
    lines.append(f'<rect x="{lx:.1f}" y="{ly:.1f}" width="{lw:.1f}" height="{lh:.1f}" rx="8" fill="{_COLORS["panel"]}" stroke="{_COLORS["border"]}"/>')
    lines.append(f'<text x="{lx + 16:.1f}" y="{ly + 24:.1f}" font-family="{_FONT}" font-size="13" font-weight="700" fill="{_COLORS["text"]}">Feature-Group Ablation Impact</text>')

    if not abl_rows:
        lines.append(f'<text x="{lx + lw / 2:.1f}" y="{ly + lh / 2:.1f}" text-anchor="middle" font-family="{_FONT}" font-size="13" fill="{_COLORS["muted"]}">No feature ablation data</text>')
    else:
        lines.append(f'<rect x="{lx + 16:.1f}" y="{ly + 36:.1f}" width="10" height="10" rx="2" fill="{_COLORS["blue"]}"/>')
        lines.append(f'<text x="{lx + 32:.1f}" y="{ly + 45:.1f}" font-family="{_FONT}" font-size="10.5" fill="{_COLORS["text"]}">Delta Overall AP</text>')
        lines.append(f'<rect x="{lx + 145:.1f}" y="{ly + 36:.1f}" width="10" height="10" rx="2" fill="{_COLORS["violet"]}"/>')
        lines.append(f'<text x="{lx + 161:.1f}" y="{ly + 45:.1f}" font-family="{_FONT}" font-size="10.5" fill="{_COLORS["text"]}">Delta Emerging ATO Recall</text>')

        bx0, bx1 = lx + 232.0, lx + lw - 46.0
        bw_span = bx1 - bx0
        vals = [v for r in abl_rows for v in (r["delta_ap"], r["delta_ato"])]
        vmin = min(0.0, min(vals) * 1.18)
        vmax = max(0.0, max(vals) * 1.18)
        if vmax - vmin < 1e-4:
            vmin, vmax = -0.05, 0.01
        v_span = vmax - vmin
        zero_x = bx0 + ((0.0 - vmin) / v_span) * bw_span

        plot_top = ly + 64.0
        plot_bot = plot_top + len(abl_rows) * 48.0
        for tick in _nice_ticks(vmin, vmax, 5):
            tx = bx0 + ((tick - vmin) / v_span) * bw_span
            lines.append(f'<line x1="{tx:.1f}" y1="{plot_top:.1f}" x2="{tx:.1f}" y2="{plot_bot:.1f}" stroke="{_COLORS["grid"]}" stroke-dasharray="3,3"/>')
            lines.append(f'<text x="{tx:.1f}" y="{plot_bot + 16:.1f}" text-anchor="middle" font-family="{_FONT}" font-size="9.5" fill="{_COLORS["muted"]}">{tick:+.3f}</text>')
        lines.append(f'<line x1="{zero_x:.1f}" y1="{plot_top - 4:.1f}" x2="{zero_x:.1f}" y2="{plot_bot + 2:.1f}" stroke="{_COLORS["muted"]}" stroke-width="1.5"/>')

        for idx, row in enumerate(abl_rows):
            ry = plot_top + idx * 48.0 + 4.0
            lines.append(f'<text x="{lx + 16:.1f}" y="{ry + 22:.1f}" font-family="{_FONT}" font-size="11" font-weight="600" fill="{_COLORS["text"]}">{escape(row["group"][:24], quote=True)}</text>')
            for m_idx, (m_key, col) in enumerate((("delta_ap", _COLORS["blue"]), ("delta_ato", _COLORS["violet"]))):
                dv = row[m_key]
                by = ry + m_idx * 17.0
                vx = bx0 + ((dv - vmin) / v_span) * bw_span
                rect_x = min(zero_x, vx)
                rect_w = max(2.0, abs(vx - zero_x))
                lines.append(f'<rect x="{rect_x:.1f}" y="{by:.1f}" width="{rect_w:.1f}" height="13" rx="3" fill="{col}" fill-opacity="0.9"/>')
                lbl_x = (rect_x - 4.0) if dv < 0 else (rect_x + rect_w + 4.0)
                anchor = "end" if dv < 0 else "start"
                lines.append(f'<text x="{lbl_x:.1f}" y="{by + 10.5:.1f}" text-anchor="{anchor}" font-family="{_FONT}" font-size="9.5" font-weight="600" fill="{_COLORS["text"]}">{dv:+.3f}</text>')

    rx, ry, rw, rh = 582.0, 76.0, 510.0, float(h - 102)
    lines.append(f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{rh:.1f}" rx="8" fill="{_COLORS["panel"]}" stroke="{_COLORS["border"]}"/>')
    lines.append(f'<text x="{rx + 16:.1f}" y="{ry + 24:.1f}" font-family="{_FONT}" font-size="13" font-weight="700" fill="{_COLORS["text"]}">Test_Jun Error Breakdown (fedavg_tuned)</text>')

    cur_y = ry + 48.0
    if fn_pat:
        lines.append(f'<text x="{rx + 16:.1f}" y="{cur_y:.1f}" font-family="{_FONT}" font-size="11.5" font-weight="700" fill="{_COLORS["rose"]}">False Negatives by Fraud Pattern</text>')
        cur_y += 14.0
        sorted_fn = sorted(fn_pat.items(), key=lambda kv: (-kv[1], kv[0]))
        max_fn = max(max(v for _, v in sorted_fn), 1)
        tot_fn = max(sum(v for _, v in sorted_fn), 1)
        bar_x, bar_max_w = rx + 200.0, rw - 292.0
        for pat, cnt in sorted_fn:
            bw = max(3.0, (cnt / max_fn) * bar_max_w)
            lines.append(f'<text x="{rx + 16:.1f}" y="{cur_y + 13:.1f}" font-family="{_FONT}" font-size="10.5" fill="{_COLORS["text"]}">{escape(pat[:25], quote=True)}</text>')
            lines.append(f'<rect x="{bar_x:.1f}" y="{cur_y + 2:.1f}" width="{bw:.1f}" height="15" rx="3" fill="{_COLORS["rose"]}" fill-opacity="0.9"/>')
            lines.append(f'<text x="{bar_x + bw + 6:.1f}" y="{cur_y + 13:.1f}" font-family="{_FONT}" font-size="10.5" font-weight="600" fill="{_COLORS["text"]}">{cnt:,} ({cnt / tot_fn * 100:.0f}%)</text>')
            cur_y += 24.0
        cur_y += 14.0

    if fp_flag:
        lines.append(f'<text x="{rx + 16:.1f}" y="{cur_y:.1f}" font-family="{_FONT}" font-size="11.5" font-weight="700" fill="{_COLORS["amber"]}">False Positives by Hard-Negative Flag</text>')
        cur_y += 14.0
        sorted_fp = sorted(fp_flag.items(), key=lambda kv: (-kv[1], kv[0]))
        max_fp = max(max(v for _, v in sorted_fp), 1)
        tot_fp = max(sum(v for _, v in sorted_fp), 1)
        bar_x, bar_max_w = rx + 200.0, rw - 292.0
        fp_display_map = {"both_zscore_ge2_and_new_benef": "new_benef + zscore>=2"}
        for flg, cnt in sorted_fp:
            is_hard = any(t in flg.lower() for t in ("hard", "true", "fan", "1", "new_beneficiary", "new_benef"))
            col = _COLORS["amber"] if is_hard else _COLORS["blue"]
            bw = max(3.0, (cnt / max_fp) * bar_max_w)
            disp_flg = fp_display_map.get(flg, flg)[:28]
            lines.append(f'<text x="{rx + 16:.1f}" y="{cur_y + 13:.1f}" font-family="{_FONT}" font-size="10.5" fill="{_COLORS["text"]}">{escape(disp_flg, quote=True)}</text>')
            lines.append(f'<rect x="{bar_x:.1f}" y="{cur_y + 2:.1f}" width="{bw:.1f}" height="15" rx="3" fill="{col}" fill-opacity="0.9"/>')
            lines.append(f'<text x="{bar_x + bw + 6:.1f}" y="{cur_y + 13:.1f}" font-family="{_FONT}" font-size="10.5" font-weight="600" fill="{_COLORS["text"]}">{cnt:,} ({cnt / tot_fp * 100:.0f}%)</text>')
            cur_y += 24.0
        cur_y += 14.0

    if by_bank and (cur_y + 72.0) <= (ry + rh):
        lines.append(f'<text x="{rx + 16:.1f}" y="{cur_y:.1f}" font-family="{_FONT}" font-size="11.5" font-weight="700" fill="{_COLORS["teal"]}">Per-Bank FP / FN Counts</text>')
        cur_y += 12.0
        items = list(by_bank.items())[:5]
        card_w = (rw - 32.0 - (len(items) - 1) * 8.0) / max(len(items), 1)
        for idx, (bk, counts) in enumerate(items):
            cx = rx + 16.0 + idx * (card_w + 8.0)
            lines.append(f'<rect x="{cx:.1f}" y="{cur_y:.1f}" width="{card_w:.1f}" height="44" rx="5" fill="{_COLORS["panel_alt"]}" stroke="{_COLORS["border"]}"/>')
            lines.append(f'<text x="{cx + card_w / 2:.1f}" y="{cur_y + 15:.1f}" text-anchor="middle" font-family="{_FONT}" font-size="10.5" font-weight="700" fill="{_COLORS["text"]}">{escape(bk[:10], quote=True)}</text>')
            lines.append(f'<text x="{cx + card_w / 2:.1f}" y="{cur_y + 32:.1f}" text-anchor="middle" font-family="{_FONT}" font-size="9.5" fill="{_COLORS["muted"]}">FP {counts["fp"]} | FN {counts["fn"]}</text>')

    if not fn_pat and not fp_flag and not by_bank:
        lines.append(f'<text x="{rx + rw / 2:.1f}" y="{ry + rh / 2:.1f}" text-anchor="middle" font-family="{_FONT}" font-size="13" fill="{_COLORS["muted"]}">No FN/FP error breakdown data</text>')

    return _write_svg(out_path, lines)


def generate_stage5_plots(
    test_results: dict[str, Any],
    ablation_results: dict[str, Any],
    plots_dir: str = "docs/plots",
) -> dict[str, str]:
    """
    Generate all five Stage 5 publication-ready vector SVG charts and return their file paths.

    Use: Primary Stage 5 visualization entrypoint called after frozen `Test_Jun` evaluation and
         ablation/error analysis complete.
    How it works: Creates `plots_dir` if absent, delegates safely to each chart builder (rendering
                  clean `"No data"` fallback SVGs whenever optional subfields are missing or empty),
                  and returns a dictionary mapping canonical chart keys to written `.svg` paths.
    Concepts: Dependency-free dark-slate vector SVG reporting across Stage 5 test diagnostics.
    Places used: Stage 5 experiment & evaluation reporting scripts.
    Output: Before: `test_results` dict, `ablation_results` dict, `plots_dir`. After: dict mapping
            `model_comparison`, `pr_curves`, `round_adaptation`, `per_bank_heatmap`, and
            `ablation_and_errors` to written SVG file paths.
    """
    os.makedirs(plots_dir, exist_ok=True)
    safe_test = test_results if isinstance(test_results, dict) else {}
    safe_abl = ablation_results if isinstance(ablation_results, dict) else {}
    return {
        "model_comparison": _plot_model_comparison(safe_test, os.path.join(plots_dir, "stage5_model_comparison.svg")),
        "pr_curves": _plot_pr_curves(safe_test, os.path.join(plots_dir, "stage5_pr_curves.svg")),
        "round_adaptation": _plot_round_adaptation(safe_test, os.path.join(plots_dir, "stage5_round_adaptation.svg")),
        "per_bank_heatmap": _plot_per_bank_heatmap(safe_test, os.path.join(plots_dir, "stage5_per_bank_heatmap.svg")),
        "ablation_and_errors": _plot_ablation_and_errors(safe_abl, os.path.join(plots_dir, "stage5_ablation_and_errors.svg")),
    }
