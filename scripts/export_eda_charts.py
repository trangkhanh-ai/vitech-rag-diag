"""Export high-resolution Stage 1.5 EDA figures for the project README.

Reads `data/chunks_stage1.jsonl` and writes two publication-style PNG figures
into `assets/` so README visuals stay 100% reproducible from the chunk corpus.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.chunker import DocChunk, keyword_hit_frequencies

CHUNKS_PATH = ROOT_DIR / "data" / "chunks_stage1.jsonl"
ASSETS_DIR = ROOT_DIR / "assets"


def load_chunks(path: Path) -> list[DocChunk]:
    return [DocChunk(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.tick_params(colors="#334155", labelsize=9)
    ax.set_facecolor("#ffffff")
    ax.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.35, color="#94a3b8")
    ax.set_axisbelow(True)


def export_corpus_overview(chunks: list[DocChunk], out_path: Path) -> None:
    by_doc: dict[str, list[DocChunk]] = {}
    for ch in chunks:
        by_doc.setdefault(ch.doc_id, []).append(ch)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6), facecolor="#ffffff")

    # Panel A: Token-length distribution
    pt_tokens = [c.approx_tokens for c in chunks if c.library == "pytorch"]
    fa_tokens = [c.approx_tokens for c in chunks if c.library == "fastapi"]
    bins = list(range(0, 560, 40))

    ax1.hist(
        [pt_tokens, fa_tokens],
        bins=bins,
        stacked=True,
        label=[f"PyTorch v2.5.1 ({len(pt_tokens)} chunks)", f"FastAPI 0.115.6 ({len(fa_tokens)} chunks)"],
        color=["#2563eb", "#10b981"],
        edgecolor="#ffffff",
        linewidth=0.8,
        alpha=0.92,
    )
    ax1.axvline(450, color="#f59e0b", linestyle="--", linewidth=1.8, label="Soft cap (450 tok)")
    ax1.axvline(512, color="#dc2626", linestyle=":", linewidth=2.0, label="512-tok embed limit")
    ax1.set_title("Chunk Token-Length Distribution (0 / 192 > 512 Tokens)", fontweight="bold", fontsize=11, color="#0f172a", pad=10)
    ax1.set_xlabel("Approximate Model Tokens", fontsize=9.5, color="#334155")
    ax1.set_ylabel("Number of Chunks", fontsize=9.5, color="#334155")
    style_axes(ax1)
    ax1.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35, color="#94a3b8")
    ax1.grid(axis="x", visible=False)
    ax1.legend(frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0", fontsize=8.5, loc="upper left")

    # Panel B: Trap coverage by document
    doc_ids = list(by_doc.keys())
    y_pos = list(range(len(doc_ids)))
    bar_h = 0.25
    neg_vals = [sum(1 for x in by_doc[d] if x.trap_counts["negation"] > 0) for d in doc_ids]
    exc_vals = [sum(1 for x in by_doc[d] if x.trap_counts["exception"] > 0) for d in doc_ids]
    con_vals = [sum(1 for x in by_doc[d] if x.trap_counts["constraint"] > 0) for d in doc_ids]

    ax2.barh([y - bar_h for y in y_pos], neg_vals, height=bar_h, label="Negation", color="#ef4444", alpha=0.92)
    ax2.barh(y_pos, exc_vals, height=bar_h, label="Exception", color="#f59e0b", alpha=0.92)
    ax2.barh([y + bar_h for y in y_pos], con_vals, height=bar_h, label="Constraint", color="#3b82f6", alpha=0.92)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(doc_ids, fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_title("Chunks Containing Trap Signals per Document", fontweight="bold", fontsize=11, color="#0f172a", pad=10)
    ax2.set_xlabel("Chunks with >= 1 Matched Cue", fontsize=9.5, color="#334155")
    style_axes(ax2)
    ax2.legend(frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0", fontsize=8.5, loc="lower right")

    plt.tight_layout(pad=1.6)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def export_trap_density(chunks: list[DocChunk], out_path: Path) -> None:
    freqs = keyword_hit_frequencies(chunks)
    cat_colors = {"negation": "#ef4444", "exception": "#f59e0b", "constraint": "#3b82f6"}

    phrase_rows: list[tuple[str, int, str]] = []
    for cat in ("negation", "exception", "constraint"):
        for phrase, cnt in freqs[cat][:4]:
            phrase_rows.append((f"{phrase}  [{cat[:3]}]", cnt, cat_colors[cat]))
    phrase_rows.sort(key=lambda x: x[1], reverse=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6), facecolor="#ffffff")

    # Panel A: Top matched trap phrases
    labels = [r[0] for r in phrase_rows]
    counts = [r[1] for r in phrase_rows]
    colors = [r[2] for r in phrase_rows]
    bars = ax1.barh(range(len(labels)), counts, color=colors, alpha=0.9, height=0.68)
    for bar, cnt in zip(bars, counts):
        ax1.text(
            cnt + 0.3,
            bar.get_y() + bar.get_height() / 2,
            str(cnt),
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#334155",
        )
    ax1.set_yticks(range(len(labels)))
    ax1.set_yticklabels(labels, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(counts) + 2.5)
    ax1.set_title("Top Matched Trap Cues Across 192 Chunks", fontweight="bold", fontsize=11, color="#0f172a", pad=10)
    ax1.set_xlabel("Number of Chunks Containing Cue", fontsize=9.5, color="#334155")
    style_axes(ax1)

    # Panel B: Length vs. Density scatter
    for cat, marker in (("negation", "o"), ("exception", "^"), ("constraint", "s")):
        pts = [c for c in chunks if c.approx_tokens >= 60 and c.trap_counts[cat] > 0]
        ax2.scatter(
            [c.approx_tokens for c in pts],
            [c.trap_density[cat] for c in pts],
            s=[34 + 28 * c.trap_counts[cat] for c in pts],
            color=cat_colors[cat],
            marker=marker,
            alpha=0.78,
            edgecolors="#ffffff",
            linewidth=0.5,
            label=f"{cat.title()} (n={len(pts)})",
        )

    # Annotate two standout verified gold chunks
    by_id = {c.chunk_id: c for c in chunks}
    for cid, cat, dx, dy in (
        ("fastapi_deps_yield_c008", "exception", 18, 0.08),
        ("fastapi_cors_c007", "constraint", 18, 0.09),
    ):
        c = by_id[cid]
        ax2.annotate(
            cid,
            xy=(c.approx_tokens, c.trap_density[cat]),
            xytext=(c.approx_tokens + dx, c.trap_density[cat] + dy),
            fontsize=8,
            color="#0f172a",
            arrowprops=dict(arrowstyle="->", color="#64748b", lw=0.9),
        )

    ax2.set_title("Chunk Length vs. Per-Category Trap Density", fontweight="bold", fontsize=11, color="#0f172a", pad=10)
    ax2.set_xlabel("Chunk Length (approx_tokens)", fontsize=9.5, color="#334155")
    ax2.set_ylabel("Trap Density (unique matches / 100 tokens)", fontsize=9.5, color="#334155")
    style_axes(ax2)
    ax2.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35, color="#94a3b8")
    ax2.legend(frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0", fontsize=8.5, loc="upper right")

    plt.tight_layout(pad=1.6)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks(CHUNKS_PATH)
    out1 = ASSETS_DIR / "stage1_corpus_eda.png"
    out2 = ASSETS_DIR / "stage1_trap_density.png"
    export_corpus_overview(chunks, out1)
    export_trap_density(chunks, out2)
    print(f"Exported {out1} ({out1.stat().st_size} bytes)")
    print(f"Exported {out2} ({out2.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
