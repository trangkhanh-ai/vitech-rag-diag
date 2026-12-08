# ViTech-RAG-Diag

**Cross-Lingual (Vi–EN) Technical Documentation RAG Diagnostic Evaluation Harness & Benchmark Suite**

> **Status:** Stage 1.5 Complete (`192` token-capped chunks from `7` version-pinned PyTorch & FastAPI docs, visual EDA, and `10/10` verified vertical-slice samples). **Next:** Stage 2 — Retrieval (`BM25` vs. Multilingual Dense Embeddings + `FAISS`).

---

## Why This Project Exists

Most student RAG projects stop at wrapping a vector database around PDFs. In real engineering workflows, the hardest challenge is **failure diagnostics**: knowing *where* a RAG pipeline silently breaks and proving whether a targeted fix actually works.

When Vietnamese developers ask technical questions in **Vietnamese** against **English official documentation** (e.g., PyTorch, FastAPI, CUDA), compact open-weight SLMs (`3B–8B`) often reply fluently in Vietnamese while failing silently in production:

* **Example (`fastapi/cors.md`):** Docs explicitly state *"Also, `allow_origins` cannot be set to `['*']` for credentials to be allowed, origins must be specified."* A small model frequently answers *"Yes, you can enable both"* (`Negation Flip`), drops the exception clause (`Exception Drop`), or switches into English mid-sentence (`Language Drift`).

**ViTech-RAG-Diag** builds a reproducible, open-source evaluation harness and curated Vi–EN technical QA suite (built iteratively from a **10-sample vertical slice** up to **150 hand-verified cases**) to isolate retrieval, translation, and decoder failures—then test a hypothesis-driven mitigation with statistical rigor.

---

## Experimental Design

### 1. Four-Track Causal Ablation (Per Model)

Each evaluated SLM runs the exact same diagnostic queries across **4 controlled tracks** to pinpoint the true bottleneck:

| Track | Search Query | Context Given to SLM | Target Output | What It Isolates |
|---|---|---|---|---|
| **1. `VI -> EN` (Direct)** | Vietnamese (`query_vi`) | Top-k retrieved English chunks | Vietnamese | Real-world cross-lingual baseline |
| **2. `VI -> Translate -> EN`** | Translated English query | Top-k retrieved English chunks | Vietnamese | Effect of query translation on retrieval |
| **3. `EN -> EN` (Upper Bound)** | Native English (`query_en`) | Top-k retrieved English chunks | English | Monolingual ceiling without VI–EN gap |
| **4. `Oracle Evidence`** | *(Bypassed)* | Exact `gold_chunk` injected | Vietnamese | Pure decoder faithfulness & language drift |

### 2. Non-Overlapping Error Taxonomy & Sanity Controls

To avoid label overlap and circular LLM-as-a-Judge evaluation, metrics are split cleanly into three layers:

| Layer | Label / Metric | Definition | Measurement Method |
|---|---|---|---|
| **Automated System** | `Retrieval Miss` | `gold_chunk_id` missing from Top-k (`Hit@k`, `MRR`) | 100% deterministic code |
| **Automated System** | `Language Drift` | English leakage after stripping code/API identifiers | 100% deterministic code |
| **Core Trap Checks** *(1-to-1 per `atomic_check`)* | `negation` | Polarity flip (`not allowed`, `does not`, `cannot`) | Independent frontier Judge + human $\kappa$ |
| **Core Trap Checks** | `exception` | Main rule kept, but `unless`/`except`/`only if` dropped | Independent frontier Judge + human $\kappa$ |
| **Core Trap Checks** | `constraint` | Missing precondition (`contiguous`, `threadpool`, version) | Independent frontier Judge + human $\kappa$ |
| **Sanity Controls** | `control` | Straightforward affirmative docs QA (no traps) | Baseline accuracy comparator |
| **Sanity Controls** | `unanswerable` | Out-of-corpus question (e.g., fake parameter) | Refusal accuracy vs. hallucination |

* **Anti-Circularity:** Target SLMs (`3B–8B`, e.g., `Qwen2.5-3B/7B-Instruct`, `Llama-3.1-8B-Instruct`) are strictly separated from the independent Judge API model and verified via a 40–50 sample human audit (`Cohen's Kappa`).

---

## Current Verified Progress (Stage 1.5)

All artifacts in Stage 1 & 1.5 are reproducible and verified end-to-end:

* **Version-Pinned English Corpus (`data/raw_docs/manifest.json`):**
  * **PyTorch (`v2.5.1`, `.rst`):** `tensor_view.rst`, `notes/cuda.rst`, `notes/autograd.rst`
  * **FastAPI (`0.115.6`, `.md`):** `async.md`, `dependencies-with-yield.md`, `cors.md`, `background-tasks.md`
* **Two-Tier Structure-Aware Chunker (`src/chunker.py` -> `data/chunks_stage1.jsonl`):**
  * Splits by Markdown headings (`#`–`####`, code-fence aware) and RST title underlines (`=`, `-`, `^`, `~`), strips RST directive preambles, prepends section breadcrumbs, and enforces a token-aware soft cap (`max_tokens=450`).
  * **Verified Output:** `192` chunks (`126` PyTorch, `66` FastAPI), `max_tokens = 450`, **`0 / 192` chunks exceeding 512 tokens** (zero silent embedding truncation risk).
  * **Per-Category Trap Density Miner:** Ranks candidate chunks independently per category (`negation`, `exception`, `constraint`) by `unique_matches / 100 tokens` (`min_tokens=60`), including indirect failure cues (`raise an error`, `runtime error`, `fail`, `ignored`, `drawback`, `limitation`).
* **Verified 10-Sample Vertical Slice (`data/samples_10.json`, schema `v1.1`):**
  * `5` PyTorch + `5` FastAPI samples (`3 exception`, `3 negation`, `2 constraint`, `1 control`, `1 unanswerable`, `19` English `atomic_checks`).
  * **10/10 pass** on automated schema & verbatim `gold_evidence` chunk-grounding checks.
* **Hands-On Visual Labs (`labs/`):**
  * `01_ingestion_chunking_lab.ipynb`: Core RAG ingestion & chunking failure modes (pure Python visual diffs).
  * `02_stage1_real_docs_chunking_and_10_samples.ipynb`: Real PyTorch/FastAPI chunking diff, 4-chart Matplotlib corpus/trap EDA, automated dataset verifier, and practice curation exercise.

---

## Repository Structure

```text
RAG/
├── README.md
├── .gitignore
├── docs/
│   └── PROJECT_NOTES.md                        # Full engineering decisions, taxonomy & roadmap log
├── scripts/
│   └── fetch_pinned_docs.py                    # Downloads exact GitHub tag docs + SHA-256 manifest
├── src/
│   └── chunker.py                              # Structure-aware .md/.rst chunker & trap density miner
├── data/
│   ├── raw_docs/
│   │   ├── manifest.json                       # Pinned versions, raw URLs, byte counts, SHA-256 hashes
│   │   ├── pytorch/                            # PyTorch v2.5.1 official .rst docs
│   │   └── fastapi/                            # FastAPI 0.115.6 official .md docs
│   ├── chunks_stage1.jsonl                     # 192 verified token-capped chunks (0 > 512 tokens)
│   └── samples_10.json                         # 10 hand-verified Vi-EN diagnostic samples (schema v1.1)
└── labs/
    ├── 01_ingestion_chunking_lab.ipynb         # Lab 01: Ingestion & chunking failure modes
    ├── 02_stage1_real_docs_chunking_and_10_samples.py    # Jupytext source for Lab 02
    └── 02_stage1_real_docs_chunking_and_10_samples.ipynb # Executed Lab 02 with visual EDA charts
```

---

## Quickstart & Reproducibility

### 1. Re-fetch version-pinned documentation (optional — already cached in `data/raw_docs/`)
```bash
python scripts/fetch_pinned_docs.py
```

### 2. Rebuild structure-aware chunks & inspect per-category trap candidates
```bash
python src/chunker.py
```

### 3. Re-generate and execute Lab 02 top-to-bottom
```bash
python -m jupytext --to notebook labs/02_stage1_real_docs_chunking_and_10_samples.py
python -m nbconvert --to notebook --execute --inplace labs/02_stage1_real_docs_chunking_and_10_samples.ipynb
```

---

## Roadmap

- [x] **Stage 1 & 1.5 — Corpus, Structure-Aware Chunker, Visual EDA & 10-Sample Slice**
- [ ] **Stage 2 — Retrieval (`Lab 03`):** `src/retriever.py` comparing `BM25` vs. multilingual dense embeddings (`multilingual-e5-base`, `Qwen3-Embedding-0.6B` / `BAAI/bge-m3`) + `FAISS` across `VI -> EN`, `VI -> Translate -> EN`, and `EN -> EN` (`Hit@k`, `MRR`, `Retrieval Miss`).
- [ ] **Stage 3 — Generation & Oracle (`Lab 04`):** 4-track runner including `Oracle Evidence` + code-stripped `Language Drift` detector on the 10-sample vertical slice.
- [ ] **Stage 4 — Decoupled Judge & Human Audit (`Lab 05`):** Rubric-based LLM-as-a-Judge scoring over `atomic_checks` + `Cohen's Kappa` calibration.
- [ ] **Stage 5 — Full 150-Case Release & Mitigation:** Expand corpus & curate 150 samples (publish to Hugging Face), run 3 SLMs (`3B–8B`) in fp16 on Kaggle `2× T4`, human-audit 40–50 samples, implement one targeted mitigation with paired McNemar's test, and publish final findings.

---

For detailed architectural rationale, hardware partitioning (Local RTX 3050 + Kaggle `2× T4`), and post-MVP `subtype` experiment ideas, see [`docs/PROJECT_NOTES.md`](docs/PROJECT_NOTES.md).
