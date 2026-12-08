# ViTech-RAG-Diag — Project Notes & Engineering Log

> **Last Updated:** December 8, 2026  
> **Current Milestone:** Stage 1.5 Complete (Version-Pinned Docs, Token-Capped Structure-Aware Chunker, Compact Visual EDA, Verified 10-Sample Vertical Slice)  
> **Next Milestone:** Stage 2 — Retrieval Lab 03 (`BM25` vs. Multilingual Dense Embeddings + FAISS across 3 retrieval tracks)

---

## 1. Problem Statement & Core Value

Vietnamese developers routinely query AI assistants in **Vietnamese** while consulting **English official documentation** (e.g., PyTorch, FastAPI, CUDA). In this cross-lingual technical setting, compact open-weight SLMs (`3B–8B`) frequently produce fluent Vietnamese answers that fail silently in production due to:

1. **Retrieval Mismatch (`Retrieval Miss`):** Cross-lingual search misses the exact section containing the caveat or constraint.
2. **Negation Flip:** Inverting `not allowed`, `not supported`, or `does not` into an affirmative claim.
3. **Exception Drop:** Answering the main rule while dropping `unless`, `except`, or `only if` clauses.
4. **Constraint Omission:** Dropping preconditions such as `contiguous` memory layout, `async def` vs. `def` threadpool semantics, or version-specific breaking changes (e.g., FastAPI `0.106.0`).
5. **Language Drift:** Slipping from Vietnamese into English mid-response or copying English doc sentences verbatim.

**Project Goal:** Build a reproducible, open-source **Diagnostic Evaluation Harness & 150-Case Vi–EN Technical RAG Suite** (starting from a fully verified **10-sample vertical slice**) that isolates *where* failures occur (Retriever vs. Translation vs. Decoder), validates automated scoring against human annotation (`Cohen's Kappa`), and measures one hypothesis-driven mitigation before/after.

---

## 2. Methodological Design Decisions

### 2.1 Four-Track Causal Ablation (Per Model)
Every evaluated SLM runs all questions across **4 controlled tracks** (4 tracks per model, *not* 4 models) to isolate retrieval, translation, and decoder failures:

| Track | Search Query | Retrieved / Provided Context | Expected Output Language | Diagnostic Purpose |
|---|---|---|---|---|
| **1. `VI -> EN` (Direct)** | `query_vi` | Top-k from multilingual retriever | Vietnamese | Default cross-lingual baseline |
| **2. `VI -> Translate -> EN`** | Translated `query_vi` (EN) | Top-k from English/multilingual retriever | Vietnamese | Isolates whether query translation fixes retrieval misses |
| **3. `EN -> EN` (Monolingual)** | `query_en` | Top-k from retriever | English | Upper bound without Vietnamese language friction |
| **4. `Oracle Evidence`** | *(Skipped)* | Exact `gold_chunk` injected directly | Vietnamese | Isolates pure decoder comprehension, constraint retention, and language drift |

### 2.2 Non-Overlapping Error Taxonomy & Sanity Controls
To prevent double-counting and circular evaluation, scoring is structured into three cleanly separated layers:

1. **Core Trap Checks (`atomic_checks`, strictly 1-to-1 tag mapping):**
   - `negation`: Absolute polarity inversion (`Yes` vs. `No`, `not allowed`, `does not`).
   - `exception`: Main rule stated, but conditional exclusion (`unless`, `except`, `only if`) dropped.
   - `constraint`: Missing technical precondition, default value, execution order, scope, or version requirement.
   - *Post-MVP Analysis Idea (v2):* Without expanding the core taxonomy, attach an optional `subtype` tag under `constraint` (`version_shift`, `execution_order`, `default_value`, `scope`, `non_deterministic`) after running the 150-case suite to break down which constraint type fails hardest (e.g., pretrain-vs-docs `version_shift` conflicts).
2. **Sanity Controls (Scored Separately):**
   - `control`: Straightforward affirmative technical questions without traps — establishes baseline reading accuracy so drops on trap items cannot be dismissed as general model weakness.
   - `unanswerable`: Out-of-corpus questions (e.g., non-existent API parameters) — measures **Refusal Accuracy** vs. hallucination.
3. **100% Automated System Metrics:**
   - `Retrieval Miss`: Checks whether `gold_chunk_id` appears in Top-k (`Hit@1`, `Hit@3`, `Hit@5`, `MRR`).
   - `Language Drift`: Strips inline code / backticked API identifiers (e.g., `` `contiguous()` ``, `` `CORSMiddleware` ``) and measures non-Vietnamese prose leakage.

### 2.3 Anti-Circularity & Statistical Rigor
- **Decoupled Model Families:**
  - *Target SLMs (`3B–8B`):* `Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`, and a second family comparator (`meta-llama/Llama-3.1-8B-Instruct` or `Qwen/Qwen2.5-Coder-7B-Instruct` / `mistralai/Mistral-7B-Instruct-v0.3`).
  - *Judge Model:* Independent frontier API model (e.g., Gemini Flash or GPT-4o-mini) — never from the evaluated SLM family.
  - *Ground Truth:* 100% human-reviewed/edited items + 40–50 sample human audit on final 150-case runs to report **Cohen's Kappa ($\kappa$)**.
- **Statistical Honesty:** Always report raw counts alongside percentages (`k/n`) and run a **paired McNemar's test** on the Week-4 before/after mitigation.
- **Scoping Rule for v1:** Curated items target single self-contained sections (`gold_chunk_id`) with verbatim `gold_evidence` substrings. Multi-section/cross-chunk synthesis is explicitly scoped out as a known limitation for v1.

---

## 3. Compute & Tooling Architecture (Hybrid Local + Cloud)

| Workload | Environment | Rationale |
|---|---|---|
| Doc fetching, structure-aware chunking, EDA, BM25, FAISS, dense embeddings, eval harness, human audit, plotting | **Local** (Lenovo LOQ, RTX 3050 6GB VRAM, 12GB RAM, Windows 11) | Embeddings (`~0.6–1.3 GB` VRAM in fp16) and BM25/FAISS run in seconds locally. |
| Full-scale SLM batch inference (`150 × 4 tracks = 600 runs/model`, 3 models = `1,800` runs) | **Kaggle 2× T4** (30 GB VRAM free tier, 30 hrs/week) | Runs 3B–8B SLMs in native fp16 (`vLLM` / batch inference) without 4-bit quantization confounds or Colab disconnects. |
| Independent LLM-as-a-Judge scoring | **External API** (Gemini Flash / GPT-4o-mini) | Zero local VRAM usage and strict model-family separation from Qwen/Llama SLMs. |
| Interactive Labs | **Jupyter Notebooks** (`jupytext` `.py` -> `.ipynb` + `python -m nbconvert --execute --inplace`) | Clean Git diffs + verified real outputs on every commit. |

---

## 4. Stage 1 & Stage 1.5 Engineering Log (Completed)

### 4.1 Version-Pinned English Documentation Corpus
Downloaded via `scripts/fetch_pinned_docs.py` directly from official GitHub release tags (avoiding noisy HTML scraping) and tracked with SHA-256 hashes in `data/raw_docs/manifest.json`:

- **PyTorch (`v2.5.1`, `.rst`):**
  1. `docs/source/tensor_view.rst` (101 lines)
  2. `docs/source/notes/cuda.rst` (1,301 lines)
  3. `docs/source/notes/autograd.rst` (959 lines)
- **FastAPI (`0.115.6`, `.md`):**
  4. `docs/en/docs/async.md` (445 lines)
  5. `docs/en/docs/tutorial/dependencies/dependencies-with-yield.md` (276 lines)
  6. `docs/en/docs/tutorial/cors.md` (87 lines)
  7. `docs/en/docs/tutorial/background-tasks.md` (87 lines)

**Why English source docs (never community Vietnamese translations)?**
1. Preserves the real `VI -> EN` cross-lingual evaluation setting (`Retrieval Miss`, `Query Translation`, `Language Drift`).
2. Official English docs are complete, authoritative, and up-to-date (community translations often lag behind `0.106+`/`0.110+` changes or introduce translation drift).
3. Reflects real engineering practice where cutting-edge docs (PyTorch, CUDA, TensorRT, FastAPI) are English-first.

### 4.2 Two-Tier Structure-Aware Chunker (`src/chunker.py`)
Upgraded during Stage 1.5 to eliminate truncation risk and heuristic bias:

- **Tier 1 (Structure-Aware Parsing):**
  - Markdown (`.md`): Tracks `#`–`####` heading stack while ignoring `#` comments inside fenced code blocks (```` ``` ````).
  - reStructuredText (`.rst`): Dynamically infers heading hierarchy from underline characters (`=`, `-`, `^`, `~`, etc.) via `_is_rst_underline()`, and strips pure directive preambles (`.. currentmodule::`, `.. meta::`) via `_is_rst_metadata_stub()`.
- **Tier 2 (Token-Aware Soft Cap, `max_tokens=450`):**
  - Sections exceeding `450` approximate tokens split on blank-line paragraph boundaries, falling back to line boundaries for oversized lists/code blocks.
  - Every chunk is prepended with a breadcrumb header (`[library version | section_path]`) so it remains self-contextualized when retrieved in isolation.
  - **Impact:** Eliminated the `~1,761`-token outlier from Stage 1.0, reducing chunks exceeding 512 tokens from multiple outliers down to **0 / 192 chunks** (preventing silent embedding truncation in Stage 2).
- **Per-Category Trap Density Mining:**
  - Replaced arbitrary `×2` cross-category weights and match caps (`min(n, 3)`) with independent per-category metrics: `trap_counts[cat]` (unique matched phrases) and `trap_density[cat] = (trap_counts / approx_tokens) * 100` (with `min_tokens=60` noise guard).
  - Fixed a greedy `before .*` regex bug and expanded indirect technical failure cues (`raise an error`, `runtime error`, `fail`, `ignored`, `no effect`, `drawback`, `limitation`), surfacing **13 / 192** additional high-signal constraint chunks (including `CUDA Graphs > Constraints`, `In-place operations with autograd`, and `Inference Mode`).

### 4.3 Stage 1.5 Verified Corpus EDA (`labs/02_stage1_real_docs_chunking_and_10_samples.ipynb`)
- **Total chunks:** `192` (`pytorch`: `126`, `fastapi`: `66`)
- **Token-length distribution:** `001–150`: `27` | `151–300`: `66` | `301–450`: `99` | `451–512`: `0` | `>512`: **`0`** (`max_tokens = 450`)
- **Visualizations rendered in Lab 02:** 4 Matplotlib PNG charts (token-length histogram with `450`/`512` thresholds, per-doc trap coverage grouped bars, top matched trap phrases horizontal bars, and chunk-length vs. trap-density scatter plot).

### 4.4 Verified 10-Sample Vertical Slice (`data/samples_10.json`, schema `v1.1`)
- **Composition:** 10 hand-verified samples (5 PyTorch + 5 FastAPI): `3 exception`, `3 negation`, `2 constraint`, `1 control`, `1 unanswerable` (`19` total English 1-to-1 `atomic_checks`).
- **Auto-Remapping Resilience:** Because every answerable sample stores a verbatim `gold_evidence` substring, changing `max_tokens` later automatically remaps `100%` of `gold_chunk_id`s without manual re-labeling (already verified when transitioning from `131` -> `192` chunks).
- **Automated Grounding Check:** `10/10` samples pass strict schema and verbatim substring verification against `data/chunks_stage1.jsonl`.

---

## 5. Roadmap (Stages 2–5)

- [x] **Stage 1 & 1.5 (Completed):** Version-pinned 7-doc corpus, two-tier token-capped structure-aware chunker, compact visual EDA, and 10-sample verified vertical slice (`Lab 02`).
- [ ] **Stage 2 (Next — Retrieval, `Lab 03`):** Build `src/retriever.py` comparing `BM25` (sparse) vs. multilingual dense embeddings (`intfloat/multilingual-e5-base` + `Qwen/Qwen3-Embedding-0.6B` or `BAAI/bge-m3`) + `FAISS IndexFlatIP` across `VI -> EN`, `VI -> Translate -> EN`, and `EN -> EN`. Measure `Hit@1/3/5`, `MRR`, `Retrieval Miss`, and inspect similarity distributions for `unanswerable` queries.
- [ ] **Stage 3 (Generation & Oracle, `Lab 04`):** Run 4 tracks (adding `Oracle Evidence`) on 1 SLM for the 10-sample vertical slice; implement code-stripped automated `Language Drift` detector and inspect failure cases manually.
- [ ] **Stage 4 (Evaluation & Audit, `Lab 05`):** Implement decoupled LLM-as-a-Judge scoring over English `atomic_checks`, calibrate rubric prompts against manual labels on the 10-sample slice, and compute `Cohen's Kappa`.
- [ ] **Stage 5 (Scale to 150 Cases, Mitigation & Release):** Expand `fetch_pinned_docs.py` and curate 150 verified samples -> publish dataset to Hugging Face -> batch-run 3 SLMs (`3B–8B`) on Kaggle `2× T4` -> audit 40–50 samples for final $\kappa$ -> implement **1 hypothesis-driven mitigation** with paired McNemar's test -> publish final diagnostic report.
