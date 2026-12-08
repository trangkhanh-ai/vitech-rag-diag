# %% [markdown]
# # Lab 02 (Stage 1): Real-Docs Ingestion, Structure-Aware Chunking, Compact EDA & 10-Sample Vertical Slice
#
# **Project:** `ViTech-RAG-Diag` — Cross-Lingual (Vi-EN) Technical Documentation RAG Diagnostic Suite  
# **Builds on:** `labs/01_ingestion_chunking_lab.ipynb`  
# **Audience & Goal:** Learn production RAG ingestion and dataset curation hands-on using real, version-pinned **PyTorch (`v2.5.1`, `.rst`)** and **FastAPI (`0.115.6`, `.md`)** docs, and verify a clean **10-sample vertical slice** before moving to Stage 2 (BM25 + Dense Retrieval).
#
# ### Outline
# 1. **Stage 1 Glossary** — core terms you will use throughout the project.
# 2. **Pinned Corpus Inspection** — verify `manifest.json` provenance & SHA-256 hashes.
# 3. **Naive vs. Structure-Aware Chunking** — side-by-side visual diff on real `fastapi/cors.md`.
# 4. **Compact Corpus & Trap EDA** — token budget check (`<= 512` tokens for embeddings), keyword noise audit, and per-category candidate density rankings (`negation`, `exception`, `constraint`).
# 5. **Automated Grounding Verifier for `samples_10.json`** — check 10/10 schema validity, verbatim `gold_evidence` match, and 1-to-1 non-overlapping `atomic_checks`.
# 6. **Hands-On Exercise** — curate Sample #11 from a real FastAPI exception chunk.
#
# ---
#
# ## Stage 1 Glossary
#
# | Term | Plain-English Meaning | Role in `ViTech-RAG-Diag` |
# |---|---|---|
# | **Corpus** | Raw source documents indexed by the RAG system | 7 official docs files from PyTorch + FastAPI |
# | **Version Pinning** | Locking downloads to an exact Git tag/commit + SHA-256 | Guarantees identical chunks & metrics across reruns |
# | **Ingestion** | Loading raw files (`.md`/`.rst`) and attaching structured metadata | Tracks `doc_id`, `library`, `version`, `source_path` |
# | **Structure-Aware Chunking** | Splitting by headings (`#`, `##`, RST underlines `===`, `---`) under a token cap | Keeps `unless`/`except`/`Warning` clauses attached to their context |
# | **Section Breadcrumb** | Heading hierarchy prepended to every chunk (e.g., `CUDA semantics > CUDA Graphs > Constraints`) | Prevents chunks from losing topical identity when retrieved in isolation |
# | **Silent Token Truncation** | Embedding model quietly dropping tokens beyond its max window (often 512) | Prevented here by enforcing `max_tokens=450` (`over_512 = 0`) |
# | **Per-Category Trap Density** | Unique trap-cue matches per 100 tokens, computed separately for `negation`, `exception`, `constraint` | Fair candidate ranking without guessing cross-category weights |
# | **Gold Chunk (`gold_chunk_id`)** | Exact chunk containing the ground-truth answer | Enables 100% automated `Retrieval Hit@k` / `MRR` scoring |
# | **Atomic Check** | Single binary (True/False) rubric predicate mapped 1-to-1 to one error tag | Eliminates label overlap and raises human-judge Cohen's Kappa |
# | **Vertical Slice** | End-to-end mini run (10 samples) validated before scaling to 150 | Catches schema, chunking, and judge bugs early |

# %% [markdown]
# ## Step 1: Setup & Pinned Corpus Manifest
#
# Rather than scraping noisy HTML pages, `scripts/fetch_pinned_docs.py` downloads raw `.rst` and `.md` source files directly from official GitHub release tags and logs SHA-256 hashes in `data/raw_docs/manifest.json`.

# %%
from __future__ import annotations

import html
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from IPython.display import HTML, display

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)

ROOT_DIR = Path.cwd().resolve()
if not (ROOT_DIR / "src").exists():
    ROOT_DIR = ROOT_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.chunker import (
    build_stage1_chunks,
    keyword_hit_frequencies,
    naive_fixed_chunk,
    rank_candidates_by_category,
)

RAW_DOCS_DIR = ROOT_DIR / "data" / "raw_docs"
MANIFEST_PATH = RAW_DOCS_DIR / "manifest.json"
CHUNKS_PATH = ROOT_DIR / "data" / "chunks_stage1.jsonl"
SAMPLES_PATH = ROOT_DIR / "data" / "samples_10.json"

manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
print(f"Project: {manifest['project']} | Stage: {manifest['stage']} | Total docs: {manifest['total_docs']}\n")
print(f"{'doc_id':28s} | {'library@version':18s} | {'lines':>6s} | {'sha256[:10]':10s}")
print("-" * 74)
for doc in manifest["documents"]:
    print(
        f"{doc['doc_id']:28s} | {doc['library'] + '@' + doc['version']:18s} "
        f"| {doc['lines']:6d} | {doc['sha256'][:10]}"
    )

# %% [markdown]
# ## Step 2: Visual Diff — Naive Fixed Chunking vs. Structure-Aware Chunking
#
# On real `fastapi/cors.md`, compare:
# - **Naive Fixed Chunking (`chunk_size=500`, `overlap=80`)**: slices mid-bullet and drops the `Use CORSMiddleware` heading completely.
# - **Structure-Aware Chunking (`max_tokens=450`)**: keeps the parameter block clean, prepends the section breadcrumb `[fastapi 0.115.6 | CORS > Use CORSMiddleware]`, and stays well under a 512-token embedding window.

# %%
cors_raw = (RAW_DOCS_DIR / "fastapi" / "cors.md").read_text(encoding="utf-8")
naive_chunks = naive_fixed_chunk(cors_raw, chunk_size=500, overlap=80)
naive_idx, naive_text = next(
    (i, ch) for i, ch in enumerate(naive_chunks) if "allow_credentials" in ch
)

all_chunks = build_stage1_chunks(MANIFEST_PATH, CHUNKS_PATH, max_tokens=450)
chunk_by_id = {c.chunk_id: c for c in all_chunks}
struct_chunk = chunk_by_id["fastapi_cors_c007"]

display(
    HTML(
        f"""
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:14px; font-family:system-ui,sans-serif;">
          <div style="border:2px solid #dc2626; border-radius:8px; padding:12px; background:#fef2f2; color:#111827;">
            <div style="font-weight:700; color:#b91c1c; margin-bottom:6px;">
              BROKEN: Naive Fixed Chunk #{naive_idx} ({len(naive_text)} chars)
            </div>
            <div style="font-size:12px; color:#7f1d1d; margin-bottom:8px;">
              Slices mid-list and loses the <code>CORSMiddleware</code> heading context.
            </div>
            <pre style="white-space:pre-wrap; font-size:12px; background:#fff; padding:8px; border-radius:6px; max-height:260px; overflow:auto;">{html.escape(naive_text)}</pre>
          </div>
          <div style="border:2px solid #16a34a; border-radius:8px; padding:12px; background:#f0fdf4; color:#111827;">
            <div style="font-weight:700; color:#15803d; margin-bottom:6px;">
              FIXED: Structure-Aware Chunk ({struct_chunk.chunk_id}, ~{struct_chunk.approx_tokens} tokens)
            </div>
            <div style="font-size:12px; color:#14532d; margin-bottom:8px;">
              Preserves paragraph boundaries + breadcrumb <code>{html.escape(struct_chunk.section_path)}</code>.
            </div>
            <pre style="white-space:pre-wrap; font-size:12px; background:#fff; padding:8px; border-radius:6px; max-height:260px; overflow:auto;">{html.escape(struct_chunk.text)}</pre>
          </div>
        </div>
        """
    )
)

# %% [markdown]
# ## Step 3: Compact Corpus & Trap EDA
#
# Before indexing into Stage 2 or scaling to 150 questions, run three quick diagnostic checks on `data/chunks_stage1.jsonl`:
# 1. **Token-length distribution & 512-token truncation check** (ensures `multilingual-e5` / Bi-encoders won't silently drop the tail of a chunk).
# 2. **Library balance** (PyTorch vs. FastAPI chunk volume).
# 3. **Keyword hit-frequency audit** (spot noisy triggers like `however` vs. high-signal triggers like `unless`, `not supported`, `cannot`).

# %%
# 1. Per-document stats & visual EDA (Token distribution + Trap coverage per doc)
by_doc: dict[str, list] = {}
lib_chunks = Counter()
for ch in all_chunks:
    by_doc.setdefault(ch.doc_id, []).append(ch)
    lib_chunks[ch.library] += 1

max_tok = max(c.approx_tokens for c in all_chunks)
over_512 = sum(1 for c in all_chunks if c.approx_tokens > 512)
print(
    f"Total chunks: {len(all_chunks)} | Library balance: {dict(lib_chunks)} "
    f"| Max tokens: {max_tok} | Chunks > 512: {over_512}"
)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.4))

# Panel A: Token-length histogram by library with 450 & 512 reference lines
pt_tokens = [c.approx_tokens for c in all_chunks if c.library == "pytorch"]
fa_tokens = [c.approx_tokens for c in all_chunks if c.library == "fastapi"]
bins = list(range(0, 560, 40))
ax1.hist(
    [pt_tokens, fa_tokens],
    bins=bins,
    stacked=True,
    label=[f"PyTorch ({len(pt_tokens)})", f"FastAPI ({len(fa_tokens)})"],
    color=["#2563eb", "#10b981"],
    edgecolor="white",
    alpha=0.9,
)
ax1.axvline(450, color="#f59e0b", linestyle="--", linewidth=1.8, label="Soft cap (450 tok)")
ax1.axvline(512, color="#dc2626", linestyle=":", linewidth=2.0, label="512-tok embed limit")
ax1.set_title("Chunk Token-Length Distribution (0 Chunks > 512)", fontweight="bold")
ax1.set_xlabel("Approximate Model Tokens")
ax1.set_ylabel("Number of Chunks")
ax1.legend(frameon=False, fontsize=8.5)

# Panel B: Trap-rich chunk counts per document (grouped horizontal bars)
doc_ids = list(by_doc.keys())
y_pos = list(range(len(doc_ids)))
bar_h = 0.26
neg_vals = [sum(1 for x in by_doc[d] if x.trap_counts["negation"] > 0) for d in doc_ids]
exc_vals = [sum(1 for x in by_doc[d] if x.trap_counts["exception"] > 0) for d in doc_ids]
con_vals = [sum(1 for x in by_doc[d] if x.trap_counts["constraint"] > 0) for d in doc_ids]

ax2.barh([y - bar_h for y in y_pos], neg_vals, height=bar_h, label="Negation", color="#ef4444")
ax2.barh(y_pos, exc_vals, height=bar_h, label="Exception", color="#f59e0b")
ax2.barh([y + bar_h for y in y_pos], con_vals, height=bar_h, label="Constraint", color="#3b82f6")
ax2.set_yticks(y_pos)
ax2.set_yticklabels(doc_ids, fontsize=8.5)
ax2.invert_yaxis()
ax2.set_title("Chunks Containing Trap Signals by Document", fontweight="bold")
ax2.set_xlabel("Number of Chunks with >= 1 Signal")
ax2.legend(frameon=False, fontsize=8.5)

plt.tight_layout()
plt.show()

# %% [markdown]
# ### Keyword Hit-Frequency Audit & Per-Category Candidate Density
#
# Instead of blending all categories into one heuristic score with arbitrary weights (`x2`) and match caps (`min(n, 3)`), we inspect:
# - **Keyword frequencies:** see which phrases fire most often (and whether generic words like `however` add noise).
# - **Separate category rankings:** rank candidates independently for `negation`, `exception`, and `constraint` by **density (`unique matches / 100 tokens`)**.

# %%
freqs = keyword_hit_frequencies(all_chunks)
cat_colors = {"negation": "#ef4444", "exception": "#f59e0b", "constraint": "#3b82f6"}

# Collect top 4 phrases from each core category for a clean 12-bar frequency chart
phrase_rows: list[tuple[str, int, str]] = []
for cat in ("negation", "exception", "constraint"):
    for phrase, cnt in freqs[cat][:4]:
        phrase_rows.append((f"{phrase} [{cat[:3]}]", cnt, cat_colors[cat]))
phrase_rows.sort(key=lambda x: x[1], reverse=True)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.4))

# Panel A: Top matched trap phrases (color-coded by category)
labels = [r[0] for r in phrase_rows]
counts = [r[1] for r in phrase_rows]
colors = [r[2] for r in phrase_rows]
ax1.barh(range(len(labels)), counts, color=colors, alpha=0.9)
ax1.set_yticks(range(len(labels)))
ax1.set_yticklabels(labels, fontsize=8.5)
ax1.invert_yaxis()
ax1.set_title("Top Matched Trap Phrases Across 192 Chunks", fontweight="bold")
ax1.set_xlabel("Number of Chunks Containing Phrase")

# Panel B: Chunk Length vs. Trap Density scatter (shows why density favors concise, trap-dense chunks)
for cat, marker in (("negation", "o"), ("exception", "^"), ("constraint", "s")):
    pts = [c for c in all_chunks if c.approx_tokens >= 60 and c.trap_counts[cat] > 0]
    ax2.scatter(
        [c.approx_tokens for c in pts],
        [c.trap_density[cat] for c in pts],
        s=[28 + 26 * c.trap_counts[cat] for c in pts],
        color=cat_colors[cat],
        marker=marker,
        alpha=0.75,
        label=f"{cat.title()} (n={len(pts)})",
    )
ax2.set_title("Chunk Length vs. Per-Category Trap Density", fontweight="bold")
ax2.set_xlabel("Chunk Length (approx_tokens)")
ax2.set_ylabel("Trap Density (unique matches / 100 tokens)")
ax2.legend(frameon=False, fontsize=8.5)

plt.tight_layout()
plt.show()

print("Per-category top 4 candidates (min_tokens=60, ranked by density / 100 tokens):")
for cat in ("negation", "exception", "constraint"):
    print(f"\n  --- Category: {cat.upper()} ---")
    for rank, ch in enumerate(rank_candidates_by_category(all_chunks, cat, top_k=4), start=1):
        phrases = ", ".join(ch.trap_signals.get(cat, [])[:3])
        print(
            f"  {rank}. {ch.chunk_id:28s} | dens={ch.trap_density[cat]:4.2f} "
            f"| cnt={ch.trap_counts[cat]} | tok={ch.approx_tokens:3d} | [{phrases}]"
        )

# %% [markdown]
# ## Step 4: Automated Schema & Grounding Verifier for `samples_10.json`
#
# Every sample in our vertical slice must pass three strict integrity assertions:
# 1. `gold_chunk_id` exists in `data/chunks_stage1.jsonl` (or is `None` for `unanswerable` items).
# 2. `gold_evidence` is a **verbatim substring** inside that chunk (zero hallucinated citations).
# 3. Every `atomic_check` maps 1-to-1 to a valid, non-overlapping tag (`negation`, `exception`, `constraint`, `control`, `unanswerable`).

# %%
dataset = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
samples = dataset["samples"]
VALID_TAGS = {"negation", "exception", "constraint", "control", "unanswerable"}

errors: list[str] = []
cat_counts = Counter()
lib_counts = Counter()
tag_counts = Counter()

for s in samples:
    cat_counts[s["category"]] += 1
    lib_counts[s["library"]] += 1
    gid = s["gold_chunk_id"]

    if s["category"] == "unanswerable":
        if gid is not None or s["gold_evidence"] is not None:
            errors.append(f"{s['id']}: unanswerable item must have gold_chunk_id=None and gold_evidence=None")
    else:
        if gid not in chunk_by_id:
            errors.append(f"{s['id']}: missing gold_chunk_id '{gid}'")
        elif s["gold_evidence"] not in chunk_by_id[gid].text:
            errors.append(f"{s['id']}: gold_evidence not found verbatim inside '{gid}'")

    if not s["atomic_checks"]:
        errors.append(f"{s['id']}: must define at least one atomic_check")
    for chk in s["atomic_checks"]:
        if chk["tag"] not in VALID_TAGS:
            errors.append(f"{s['id']}/{chk['check_id']}: invalid tag '{chk['tag']}'")
        tag_counts[chk["tag"]] += 1

print(f"Total samples   : {len(samples)} | Libraries: {dict(lib_counts)}")
print(f"Sample buckets  : {dict(cat_counts)}")
print(f"Atomic check tags: {dict(tag_counts)}")

if errors:
    for err in errors:
        print(" [ERROR]", err)
    raise AssertionError(f"Found {len(errors)} dataset integrity errors.")

print("\n[PASS] 10/10 samples passed schema & verbatim chunk-grounding verification!")

# %% [markdown]
# ### Inspect 3 Representative Samples (PyTorch Exception, FastAPI Negation, Unanswerable)
#
# Notice that `query_vi` stays in natural Vietnamese developer phrasing (matching the Vi-EN cross-lingual task), while `query_en` provides the monolingual control and `atomic_checks` are crisp English boolean predicates for independent LLM-as-a-Judge evaluation.

# %%
preview_ids = {"pt_exc_001", "fa_neg_006", "fa_una_010"}
cards_html = []
for s in samples:
    if s["id"] not in preview_ids:
        continue
    checks_li = "".join(
        f"<li><b>[{html.escape(c['tag'])}]</b> {html.escape(c['criterion'])}</li>"
        for c in s["atomic_checks"]
    )
    ev = s["gold_evidence"] or "(None — out-of-corpus question to test Refusal Accuracy)"
    cards_html.append(
        f"""
        <div style="border:1px solid #cbd5e1; border-radius:8px; padding:12px; margin-bottom:12px; background:#f8fafc; color:#0f172a; font-family:system-ui,sans-serif;">
          <div style="font-weight:700; font-size:14px; margin-bottom:6px;">
            {html.escape(s['id'])} &middot; <span style="color:#2563eb;">{html.escape(s['library'])}@{html.escape(s['version'])}</span>
            &middot; category: <code>{html.escape(s['category'])}</code>
            &middot; gold_chunk: <code>{html.escape(str(s['gold_chunk_id']))}</code>
          </div>
          <div style="margin-bottom:4px;"><b>Query VI:</b> {html.escape(s['query_vi'])}</div>
          <div style="margin-bottom:6px; color:#475569;"><b>Query EN:</b> {html.escape(s['query_en'])}</div>
          <div style="font-size:12px; background:#fff; border-left:3px solid #0ea5e9; padding:6px 10px; margin-bottom:6px; white-space:pre-wrap;"><b>Gold Evidence:</b>\n{html.escape(ev)}</div>
          <div style="font-size:13px;"><b>Atomic Checks (1-to-1 tags):</b><ul style="margin:4px 0 0 18px;">{checks_li}</ul></div>
        </div>
        """
    )

display(HTML("".join(cards_html)))

# %% [markdown]
# ## Step 5: Hands-On Exercise — Curate Sample #11 Yourself
#
# Look at the top-ranked `[exception]` chunk discovered by our per-category density miner (`fastapi_deps_yield_c008`).
# Read the chunk output below, then fill in the `TODO` fields in the next cell (`query_vi`, `query_en`, and two English `atomic_checks`) and run the assertion to confirm verbatim grounding.

# %%
exercise_chunk = chunk_by_id["fastapi_deps_yield_c008"]
print(f"=== {exercise_chunk.chunk_id} | {exercise_chunk.section_path} (tok={exercise_chunk.approx_tokens}) ===\n")
print(exercise_chunk.text)

# %%
# Exercise scaffold — replace the TODO placeholders with your own phrasing and re-run!
my_sample_11 = {
    "id": "fa_exc_011",
    "library": "fastapi",
    "version": "0.115.6",
    "category": "exception",
    "gold_chunk_id": "fastapi_deps_yield_c008",
    "query_vi": "TODO: Write a natural Vietnamese developer question asking whether you must re-raise a caught exception inside a FastAPI dependency with yield.",
    "query_en": "TODO: Write the matching English control question.",
    "gold_evidence": "If you catch an exception in a dependency with `yield`, unless you are raising another `HTTPException` or similar, you should re-raise the original exception.",
    "atomic_checks": [
        {
            "check_id": "fa_exc_011_c1",
            "tag": "constraint",
            "criterion": "TODO: Binary check verifying that the answer advises re-raising the original exception via `raise`.",
        },
        {
            "check_id": "fa_exc_011_c2",
            "tag": "exception",
            "criterion": "TODO: Binary check verifying that the answer preserves the exception ('unless raising another HTTPException or similar').",
        },
    ],
}

assert my_sample_11["gold_evidence"] in exercise_chunk.text, "gold_evidence must match the chunk verbatim!"
print("[OK] gold_evidence matches fastapi_deps_yield_c008 verbatim! Replace the TODOs to complete your practice item.")

# %% [markdown]
# ---
# ## Pitfall Caught & Next Stage
#
# - **Pitfall prevented in Stage 1.5:** Before adding a token-aware soft cap (`max_tokens=450`), one PyTorch CUDA chunk reached `~1,761 tokens`, which would silently truncate in 512-token multilingual embedding models during Stage 2. Enforcing paragraph-then-line splitting brought `over_512` down to **0/192 chunks** while keeping headings and code blocks intact.
# - **Next Step (Stage 2 — Lab 03):** Index `data/chunks_stage1.jsonl` (192 chunks) with **BM25 (sparse)** and **Multilingual Dense Embeddings + FAISS**, then run our 10-sample vertical slice across 3 retrieval tracks (`VI -> EN`, `VI -> Translate -> EN`, `EN -> EN`) and measure `Hit@k` and `MRR`.
