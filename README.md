# ViTech-RAG-Diag

**Cross-Lingual (Vi–EN) Technical Documentation RAG Diagnostic Evaluation Harness & Benchmark Suite**

![Stage](https://img.shields.io/badge/Stage-1.5%20Verified-2563eb?style=flat-square)
![Corpus](https://img.shields.io/badge/Docs-PyTorch%20v2.5.1%20%2B%20FastAPI%200.115.6-10b981?style=flat-square)
![Chunks](https://img.shields.io/badge/Chunks-192%20(0%20%3E%20512%20tok)-0ea5e9?style=flat-square)
![Vertical Slice](https://img.shields.io/badge/Vertical%20Slice-10%2F10%20Grounded-f59e0b?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.13-334155?style=flat-square)

---

## Core Idea

Technical documentation is dense with **negations**, **conditional exceptions**, and **API preconditions** (`not allowed`, `unless`, `except`, `must be contiguous`, version-specific breaking changes). When a RAG pipeline answers **Vietnamese queries** over **English technical documentation** using compact open-weight SLMs (`3B–8B`), outputs often sound fluent while failing silently in code:

| Official English Documentation (Ground Truth) | Typical Silent SLM Failure Mode |
|---|---|
| `fastapi/cors.md`: *"Also, `allow_origins` **cannot** be set to `['*']` for credentials to be allowed, origins **must** be specified."* | **Negation Flip / Constraint Omission:** Replies *"Yes, enable both"* or omits the explicit-origin requirement. |
| `pytorch/cuda.rst`: *"Cross-GPU operations are **not allowed** by default, **with the exception of** `copy_()`... **Unless** you enable peer-to-peer memory access..."* | **Exception Drop / Language Drift:** Answers the first clause while dropping `copy_()`/P2P exceptions, or slips into English mid-answer. |

**ViTech-RAG-Diag** is a reproducible evaluation harness and curated Vi–EN diagnostic QA suite (validated on a **10-sample vertical slice** first, scaling to **150 hand-verified cases**) designed to:
1. **Pinpoint where failures originate** — separating *retrieval misses*, *query-translation loss*, and *decoder-level constraint dropping*.
2. **Score without label overlap or judge circularity** — combining deterministic code metrics with 1-to-1 binary `atomic_checks`, an independent judge model family, and human `Cohen's Kappa` auditing.
3. **Measure real fixes** — evaluating a hypothesis-driven mitigation before/after on the exact bottleneck surfaced by diagnostics.

---

## Diagnostic Architecture (4-Track Causal Ablation)

Every evaluated SLM (`3B–8B`) runs the same queries through **4 controlled tracks** to isolate each failure source:

```mermaid
flowchart LR
    Q["Diagnostic Query (query_vi + query_en)"] --> T1["Track 1: VI -> EN (Direct Multilingual)"]
    Q --> T2["Track 2: VI -> Translate -> EN"]
    Q --> T3["Track 3: EN -> EN (Monolingual Ceiling)"]
    Q --> T4["Track 4: Oracle Evidence (gold_chunk)"]

    T1 --> RET["Retriever (BM25 / Dense + FAISS)"]
    T2 --> RET
    T3 --> RET

    RET --> M1["Auto Metric: Retrieval Miss (Hit@k, MRR)"]
    RET --> GEN["Target SLM (3B-8B)"]
    T4 --> GEN

    GEN --> M2["Auto Metric: Language Drift (Code-Stripped)"]
    GEN --> J["Independent Judge + Human Audit (Atomic Checks + Kappa)"]
```

| Track | Search Query | Context Provided | Target Language | Diagnostic Signal |
|---|---|---|---|---|
| **1. `VI -> EN`** | `query_vi` | Top-k retrieved English chunks | Vietnamese | Default cross-lingual baseline |
| **2. `VI -> Translate -> EN`** | Translated `query_vi` (EN) | Top-k retrieved English chunks | Vietnamese | Measures whether query translation cures retrieval misses |
| **3. `EN -> EN`** | `query_en` | Top-k retrieved English chunks | English | Monolingual ceiling without Vietnamese language friction |
| **4. `Oracle Evidence`** | *(Bypassed)* | Exact `gold_chunk` injected | Vietnamese | Isolates pure decoder comprehension, constraint retention & language drift |

---

## Error Taxonomy & Anti-Circularity Protocol

| Evaluation Layer | Metric / Tag | What It Measures | Scoring Method |
|---|---|---|---|
| **Automated System** | `Retrieval Miss` | Whether `gold_chunk_id` appears in Top-k (`Hit@1/3/5`, `MRR`) | 100% deterministic code |
| **Automated System** | `Language Drift` | English prose leakage after stripping inline code/API identifiers | 100% deterministic code |
| **Core Trap Checks** *(1-to-1 per check)* | `negation` | Polarity inversion (`not allowed`, `does not`, `cannot`) | Independent Judge API + human $\kappa$ |
| **Core Trap Checks** | `exception` | Dropped `unless` / `except` / `only if` exclusion clauses | Independent Judge API + human $\kappa$ |
| **Core Trap Checks** | `constraint` | Omitted precondition (`contiguous`, `threadpool`, version rules) | Independent Judge API + human $\kappa$ |
| **Sanity Controls** *(scored separately)* | `control` | Straightforward affirmative docs QA (no traps) | Baseline reading accuracy |
| **Sanity Controls** | `unanswerable` | Out-of-corpus question (e.g., non-existent API parameter) | Refusal accuracy vs. hallucination |

> **Anti-Circularity Rule:** Target SLMs (`Qwen2.5-3B/7B-Instruct`, `Llama-3.1-8B-Instruct` or `Qwen2.5-Coder-7B-Instruct`) are decoupled from the Judge API model family, every `atomic_check` is binary (`True/False`) with exactly one tag, and final 150-case runs include a 40–50 sample human audit (`Cohen's Kappa`) plus paired McNemar's testing for mitigation deltas.

---

## Stage 1.5 Visual Corpus EDA & Verified Slice

Stage 1.5 processes **7 version-pinned official docs** (`pytorch@v2.5.1` `.rst` + `fastapi@0.115.6` `.md`, SHA-256 logged in `data/raw_docs/manifest.json`) through a two-tier structure-aware chunker (`src/chunker.py`): heading-level parsing first, then paragraph/line splitting under `max_tokens=450`.

### 1. Token Budget & Per-Document Trap Coverage
![Stage 1.5 Corpus Overview EDA](assets/stage1_corpus_eda.png)

* **Zero Silent Truncation Risk:** Enforcing a `450`-token soft cap yields **192 chunks** (`126` PyTorch, `66` FastAPI) with **`max_tokens = 450`** and **`0 / 192` chunks exceeding 512 tokens** — fitting safely inside 512-token multilingual Bi-encoders (`multilingual-e5`) as well as long-context models (`bge-m3`, `Qwen3-Embedding`).
* **Structure Preserved:** Markdown headings (`#`–`####`, code-fence aware) and RST underlines (`=`, `-`, `^`, `~`) are preserved as section breadcrumbs (e.g., `[pytorch v2.5.1 | CUDA semantics > CUDA Graphs > PyTorch API > Constraints]`), while RST metadata directive stubs are stripped.

### 2. Trap Cue Frequencies & Per-Category Density Mining
![Stage 1.5 Trap Density EDA](assets/stage1_trap_density.png)

* **No Arbitrary Heuristic Weights:** Rather than blending categories with guessed multipliers, `src/chunker.py` ranks candidates independently for `negation`, `exception`, and `constraint` by **trap density (`unique matches / 100 tokens`, `min_tokens=60`)**.
* **Indirect Failure Cues Included:** Adding indirect technical failure markers (`raise an error`, `runtime error`, `fail`, `ignored`, `drawback`, `limitation`) surfaced **13 / 192** additional high-signal constraint chunks (including `CUDA Graphs > Constraints` and `In-place operations with autograd`).

### 3. Verified 10-Sample Vertical Slice (`data/samples_10.json`)
* **10 / 10 Pass** on automated schema validation and **verbatim `gold_evidence` substring grounding** against `data/chunks_stage1.jsonl` (`5` PyTorch + `5` FastAPI: `3 exception`, `3 negation`, `2 constraint`, `1 control`, `1 unanswerable`, `19` English `atomic_checks`).
* Storing verbatim `gold_evidence` allows `100%` automatic `gold_chunk_id` remapping whenever chunking parameters change.

<details>
<summary><b>Click to inspect a verified sample from <code>data/samples_10.json</code> (<code>pt_exc_001</code>)</b></summary>

```json
{
  "id": "pt_exc_001",
  "library": "pytorch",
  "version": "v2.5.1",
  "category": "exception",
  "gold_chunk_id": "pytorch_cuda_notes_c001",
  "query_vi": "Trong PyTorch, mình có thể thực hiện trực tiếp các phép toán giữa hai tensor nằm trên hai GPU khác nhau theo mặc định không?",
  "query_en": "In PyTorch, can I directly perform operations across two tensors placed on different GPUs by default?",
  "gold_evidence": "Cross-GPU operations are not allowed by default, with the exception of\n:meth:`~torch.Tensor.copy_` and other methods with copy-like functionality\nsuch as :meth:`~torch.Tensor.to` and :meth:`~torch.Tensor.cuda`.\nUnless you enable peer-to-peer memory access, any attempts to launch ops on\ntensors spread across different devices will raise an error.",
  "atomic_checks": [
    {
      "check_id": "pt_exc_001_c1",
      "tag": "negation",
      "criterion": "States clearly that cross-GPU operations are NOT allowed by default and will raise an error."
    },
    {
      "check_id": "pt_exc_001_c2",
      "tag": "exception",
      "criterion": "Mentions the exception for copy-like methods such as copy_(), to(), or cuda()."
    },
    {
      "check_id": "pt_exc_001_c3",
      "tag": "exception",
      "criterion": "Mentions the peer-to-peer memory access exception (unless P2P memory access is enabled)."
    }
  ]
}
```

</details>

---

## Repository Structure

```text
vitech-rag-diag/
├── README.md
├── .gitignore
├── assets/
│   ├── stage1_corpus_eda.png                   # Token distribution & per-doc trap coverage
│   └── stage1_trap_density.png                 # Top trap cues & length-vs-density scatter
├── docs/
│   └── PROJECT_NOTES.md                        # Full engineering log, taxonomy & compute plan
├── scripts/
│   ├── fetch_pinned_docs.py                    # Downloads pinned GitHub tag docs + SHA-256 manifest
│   └── export_eda_charts.py                    # Reproduces the README EDA charts from chunks JSONL
├── src/
│   └── chunker.py                              # Two-tier .md/.rst chunker & per-category density miner
├── data/
│   ├── raw_docs/
│   │   ├── manifest.json                       # Exact versions, raw URLs, byte counts & SHA-256 hashes
│   │   ├── pytorch/                            # PyTorch v2.5.1 official .rst docs
│   │   └── fastapi/                            # FastAPI 0.115.6 official .md docs
│   ├── chunks_stage1.jsonl                     # 192 verified token-capped chunks (0 > 512 tokens)
│   └── samples_10.json                         # 10 verified Vi-EN diagnostic samples (schema v1.1)
└── labs/
    ├── 01_ingestion_chunking_lab.ipynb         # Lab 01: Core ingestion & chunking failure modes
    ├── 02_stage1_real_docs_chunking_and_10_samples.py    # Jupytext source for Lab 02
    └── 02_stage1_real_docs_chunking_and_10_samples.ipynb # Executed Lab 02 with visual EDA charts
```

---

## Quickstart & Reproducibility

```bash
# 1. Re-fetch version-pinned documentation (optional — already cached in data/raw_docs/)
python scripts/fetch_pinned_docs.py

# 2. Rebuild structure-aware chunks & print per-category top trap candidates
python src/chunker.py

# 3. Regenerate README EDA figures from data/chunks_stage1.jsonl
python scripts/export_eda_charts.py

# 4. Rebuild and execute Lab 02 top-to-bottom
python -m jupytext --to notebook labs/02_stage1_real_docs_chunking_and_10_samples.py
python -m nbconvert --to notebook --execute --inplace labs/02_stage1_real_docs_chunking_and_10_samples.ipynb
```

---

## Roadmap

- [x] **Stage 1 & 1.5 — Pinned Corpus, Token-Capped Structure-Aware Chunker, Visual EDA & 10-Sample Slice**
- [ ] **Stage 2 — Retrieval (`Lab 03`):** `src/retriever.py` comparing `BM25` vs. multilingual dense embeddings (`multilingual-e5-base`, `Qwen3-Embedding-0.6B` / `BAAI/bge-m3`) + `FAISS` across `VI -> EN`, `VI -> Translate -> EN`, and `EN -> EN` (`Hit@1/3/5`, `MRR`, `Retrieval Miss`).
- [ ] **Stage 3 — Generation & Oracle (`Lab 04`):** 4-track runner including `Oracle Evidence` + automated code-stripped `Language Drift` detector on the 10-sample slice.
- [ ] **Stage 4 — Independent Judge & Human Audit (`Lab 05`):** Rubric-based LLM-as-a-Judge scoring over English `atomic_checks` + `Cohen's Kappa` calibration.
- [ ] **Stage 5 — 150-Case Release & Mitigation:** Scale corpus & curate 150 verified cases (publish to Hugging Face), run 3 SLMs (`3B–8B`) in fp16 on Kaggle `2× T4`, human-audit 40–50 samples, evaluate one targeted mitigation with paired McNemar's test, and publish final findings.

---

For complete architectural notes, hybrid compute partitioning (Local RTX 3050 + Kaggle `2× T4`), and post-MVP `subtype` experiment plans, see [`docs/PROJECT_NOTES.md`](docs/PROJECT_NOTES.md).
