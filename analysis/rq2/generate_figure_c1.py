#!/usr/bin/env python3
"""Figure C1 — within- vs cross-department edge-based reciprocity (RQ2).

Reads only the frozen RQ2 outputs in ../results/ and writes Figure C1 to this
directory (SVG, PDF, PNG). Paths are resolved from this file's location, so
the script runs from any working directory.

Every number drawn in the figure is formatted from the JSON files; before
saving, the script cross-checks them (counts, rates, delta, and the bootstrap
percentile intervals re-derived from the draws file) and exits non-zero on any
mismatch. After saving, the SVG text is re-read and checked for each label.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results" / "rq2"
OUT_STEM = HERE.parents[1] / "figures" / "rq2" / "figure_c1_reciprocity"

# 16:9, sized for a slide; scales down to report text width.
FIG_W, FIG_H = 10.0, 5.625
PNG_DPI = 320  # 10 x 5.625 in -> 3200 x 1800 px, exact 16:9

INK = "#1f2328"
MUTED = "#5b6470"
GRID = "#e3e6ea"
COLORS = {"within": "#1f5f8b", "cross": "#b4532a"}
LABELS = {"within": "Within-department", "cross": "Cross-department"}


def load() -> dict:
    rec = json.loads((RESULTS / "rq2_reciprocity.json").read_text())
    boot = json.loads((RESULTS / "rq2_bootstrap_summary.json").read_text())
    draws = np.genfromtxt(RESULTS / "rq2_bootstrap_draws.tsv", delimiter="\t", names=True)
    return {"rec": rec, "boot": boot, "draws": draws}


def check_inputs(d: dict) -> list[str]:
    rec, boot, draws = d["rec"], d["boot"], d["draws"]
    fails: list[str] = []

    def chk(name: str, ok: bool) -> None:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
        if not ok:
            fails.append(name)

    q = boot["settings"]["percentile_quantiles"]
    chk("B == number of draws", boot["settings"]["B"] == draws.shape[0])
    for cat, col in (("within", "rate_within"), ("cross", "rate_cross")):
        c = rec["categories"][cat]
        chk(f"{cat}: reciprocated/total == reciprocity",
            c["reciprocated_directed_edges"] / c["total_directed_edges"] == c["reciprocity"])
        chk(f"{cat}: point estimate equal in both JSONs",
            c["reciprocity"] == boot["point_estimates"][col])
        lo, hi = np.percentile(draws[col], q)
        iv = boot["intervals"][col]
        chk(f"{cat}: percentile CI re-derived from draws",
            abs(lo - iv["ci_low"]) < 1e-12 and abs(hi - iv["ci_high"]) < 1e-12)
    rw = rec["categories"]["within"]["reciprocity"]
    rc = rec["categories"]["cross"]["reciprocity"]
    chk("delta_R == R_within - R_cross", rw - rc == rec["delta_R"])
    chk("delta_R equal in both JSONs", rec["delta_R"] == boot["point_estimates"]["delta_R"])
    lo, hi = np.percentile(draws["delta_R"], q)
    iv = boot["intervals"]["delta_R"]
    chk("delta_R percentile CI re-derived from draws",
        abs(lo - iv["ci_low"]) < 1e-12 and abs(hi - iv["ci_high"]) < 1e-12)
    pp = boot["intervals"]["delta_R_percentage_points"]
    chk("delta_R pp CI == 100 x decimal CI",
        abs(pp["ci_low"] - 100 * iv["ci_low"]) < 1e-9 and abs(pp["ci_high"] - 100 * iv["ci_high"]) < 1e-9)
    return fails


def labels(d: dict) -> dict:
    """All figure strings, formatted from the JSON values only."""
    rec, boot = d["rec"], d["boot"]
    out = {}
    for cat, col in (("within", "rate_within"), ("cross", "rate_cross")):
        c = rec["categories"][cat]
        iv = boot["intervals"][col]
        out[cat] = {
            "R": c["reciprocity"],
            "lo": iv["ci_low"],
            "hi": iv["ci_high"],
            "est": f"{c['reciprocity']:.2%}",
            "ci": f"Resampling range: {iv['ci_low']:.2%}–{iv['ci_high']:.2%}",
            "frac": f"{c['reciprocated_directed_edges']:,} / {c['total_directed_edges']:,}",
        }
    pp = rec["delta_R_percentage_points"]
    ppi = boot["intervals"]["delta_R_percentage_points"]
    out["delta"] = f"\u0394R = {pp:+.2f} percentage points"
    out["delta_ci"] = f"Exploratory {boot['settings']['ci_level']:.0%} resampling range: [{ppi['ci_low']:.2f}, {ppi['ci_high']:.2f}]"
    s = boot["settings"]
    out["note"] = (
        f"Points: observed rates. Whiskers: middle {s['ci_level']:.0%} of {s['B']:,} dyad-level bootstrap draws (seed {s['seed']}); not confidence intervals.\n"
        "R = reciprocated directed edges / all directed edges in the category; "
        "a mutual pair contributes two reciprocated edges."
    )
    return out


def register_fonts() -> None:
    """Register system fonts directly (matplotlib's cache may predate them)."""
    for d in ("/usr/share/fonts/liberation", "/usr/share/fonts/truetype/liberation"):
        for f in sorted(Path(d).glob("LiberationSans-*.ttf")) if Path(d).is_dir() else []:
            font_manager.fontManager.addfont(str(f))


def draw(L: dict) -> plt.Figure:
    register_fonts()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",  # keep text as editable text in SVG / PPT
        "pdf.fonttype": 42,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": MUTED,
        "text.color": INK,
    })
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes([0.085, 0.175, 0.895, 0.785])

    xs = {"within": 0.0, "cross": 1.0}
    for cat, x in xs.items():
        v, col = L[cat], COLORS[cat]
        ax.errorbar(x, v["R"], yerr=[[v["R"] - v["lo"]], [v["hi"] - v["R"]]], fmt="o",
                    color=col, ms=7.5, mec="white", mew=1.2, elinewidth=1.8, capsize=7,
                    capthick=1.8, zorder=4)
        ax.text(x, v["R"] - 0.075, v["est"], ha="center", va="top", fontsize=15,
                fontweight="bold", color=col)
        ax.text(x, v["R"] - 0.145, v["ci"], ha="center", va="top", fontsize=10.5, color=INK)
        ax.text(x, 0.25, v["frac"], ha="center", va="center", fontsize=13.5, color=INK)
        ax.text(x, 0.185, "reciprocated / all\ndirected edges", ha="center", va="top",
                fontsize=9.5, color=MUTED, linespacing=1.25)

    # delta bracket above the two estimates
    yb = max(L["within"]["hi"], L["cross"]["hi"]) + 0.07
    ax.plot([0, 0, 1, 1], [L["within"]["hi"] + 0.025, yb, yb, L["cross"]["hi"] + 0.025],
            color=INK, lw=1.0, zorder=3)
    ax.text(0.5, yb + 0.058, L["delta"], ha="center", va="bottom", fontsize=14, fontweight="bold")
    ax.text(0.5, yb + 0.018, L["delta_ci"] + " pp", ha="center", va="bottom", fontsize=10.5, color=INK)

    ax.set_xlim(-0.75, 1.75)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 1], [LABELS["within"], LABELS["cross"]], fontsize=13)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.tick_params(axis="y", labelsize=11, length=3)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.set_ylabel("Edge-based reciprocity, R", fontsize=12.5, labelpad=8)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    fig.text(0.085, 0.03, L["note"], fontsize=9, color=MUTED, va="bottom", linespacing=1.35)
    return fig


def check_svg(svg: Path, L: dict) -> list[str]:
    text = svg.read_text(encoding="utf-8")
    texts = " ".join(re.sub(r"<[^>]+>", "", m) for m in re.findall(r"<text[^>]*>.*?</text>", text, re.S))
    texts = texts.replace("&#916;", "\u0394").replace("&#8722;", "\u2212")
    want = [L["within"]["frac"], L["cross"]["frac"], L["within"]["est"], L["cross"]["est"],
            L["within"]["ci"], L["cross"]["ci"], L["delta"], L["delta_ci"],
            "6,504 / 8,645", "11,226 / 16,284", "\u0394R = +6.30 percentage points"]
    fails = []
    for w in want:
        ok = w in texts
        print(f"  {'PASS' if ok else 'FAIL'}  SVG contains {w!r}")
        if not ok:
            fails.append(w)
    bad = "reply" in texts.lower()
    print(f"  {'PASS' if not bad else 'FAIL'}  no 'reply' wording anywhere in the figure")
    if bad:
        fails.append("reply rate wording")
    return fails


def main() -> int:
    d = load()
    print("Input consistency checks:")
    fails = check_inputs(d)
    if fails:
        print(f"ABORT: {len(fails)} input check(s) failed", file=sys.stderr)
        return 1
    L = labels(d)
    fig = draw(L)
    meta = {"Creator": "generate_figure_c1.py (matplotlib)"}
    fig.savefig(OUT_STEM.with_suffix(".svg"), metadata={"Creator": meta["Creator"], "Date": None})
    fig.savefig(OUT_STEM.with_suffix(".pdf"), metadata={"Creator": meta["Creator"], "CreationDate": None})
    fig.savefig(OUT_STEM.with_suffix(".png"), dpi=PNG_DPI, facecolor="white")
    plt.close(fig)
    print("Output checks:")
    fails = check_svg(OUT_STEM.with_suffix(".svg"), L)
    for ext in (".svg", ".pdf", ".png"):
        p = OUT_STEM.with_suffix(ext)
        print(f"  wrote {p} ({p.stat().st_size:,} bytes)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
