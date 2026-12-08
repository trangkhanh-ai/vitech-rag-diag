"""Structure-aware chunker & per-category trap miner for PyTorch (.rst) and FastAPI (.md) docs.

Designed for ViTech-RAG-Diag (Stage 1 vertical slice and scalable to 150+ cases).
Key design choices:
1. Preserves Markdown headings (`#`..`####`) and RST title underlines (`=`, `-`, `^`, `~`).
2. Enforces a token-aware soft cap (`max_tokens=450`) so chunks fit inside 512-token
   multilingual embedding models without silent truncation.
3. Computes per-category trap match counts and densities (matches per 100 tokens)
   rather than relying on arbitrary cross-category weights or match caps.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

TRAP_PATTERNS: dict[str, re.Pattern[str]] = {
    "negation": re.compile(
        r"\b(not allowed|not supported|not possible|cannot|can't|do not|don't|"
        r"does not|doesn't|will not|won't|never|shouldn't|should not|no longer|"
        r"is not a mechanism)\b",
        re.IGNORECASE,
    ),
    "exception": re.compile(
        r"\b(unless|except|exception|only if|otherwise|instead of|in contrast|"
        r"with the exception of|excluding|caveat|however)\b",
        re.IGNORECASE,
    ),
    "constraint": re.compile(
        r"\b(must be|must\s+\w+|requires|required|only works|only be used|"
        r"defaults? to|contiguous|threadpool|deprecated|prior to|after exiting|"
        r"raises?\s+(?:an?\s+)?(?:runtime\s+)?error|runtime error|fails?\b|"
        r"ignored|no effect|drawback|limitation)\b",
        re.IGNORECASE,
    ),
    "admonition": re.compile(
        r"(\.\.\s*(?:warning|note|important)::|///\s*(?:warning|note|tip|info))",
        re.IGNORECASE,
    ),
}

RST_UNDERLINE_CHARS = set("=-~^\"'`#*+:")


@dataclass
class DocChunk:
    chunk_id: str
    doc_id: str
    library: str
    version: str
    source_path: str
    section_path: str
    text: str
    char_len: int
    approx_tokens: int
    trap_signals: dict[str, list[str]]
    trap_counts: dict[str, int]
    trap_density: dict[str, float]


def approx_token_count(text: str) -> int:
    """Fast heuristic (~4 chars/token for ASCII English, ~2 chars/token for non-ASCII)."""
    count = 0
    for piece in re.findall(r"[0-9A-Za-zÀ-ỹ]+|[^\s]", text):
        step = 2 if any(ord(ch) > 127 for ch in piece) else 4
        count += max(1, (len(piece) + step - 1) // step)
    return count


def detect_trap_metrics(
    text: str, token_count: int
) -> tuple[dict[str, list[str]], dict[str, int], dict[str, float]]:
    """Extract matched trap phrases, unique counts, and density (matches / 100 tokens) per category."""
    signals: dict[str, list[str]] = {}
    counts: dict[str, int] = {}
    density: dict[str, float] = {}
    denom = max(token_count, 1)

    for category, pattern in TRAP_PATTERNS.items():
        matches = sorted({m.group(0).strip().lower() for m in pattern.finditer(text)})
        if matches:
            signals[category] = matches
        counts[category] = len(matches)
        density[category] = round((len(matches) / denom) * 100.0, 2)

    return signals, counts, density


def naive_fixed_chunk(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """Baseline broken chunker: slices blindly by character count, ignoring structure."""
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + chunk_size)
        chunks.append(text[start:end])
        if end == n:
            break
        start = max(0, end - overlap)
    return chunks


def _split_oversized_paragraph(paragraph: str, max_tokens: int) -> list[str]:
    """Fallback splitter on line boundaries when a single paragraph/list exceeds max_tokens."""
    lines = paragraph.splitlines()
    parts: list[str] = []
    current: list[str] = []
    current_tok = 0

    for line in lines:
        line_tok = approx_token_count(line)
        if current and current_tok + line_tok > max_tokens:
            parts.append("\n".join(current))
            current = [line]
            current_tok = line_tok
        else:
            current.append(line)
            current_tok += line_tok

    if current:
        parts.append("\n".join(current))
    return parts


def _split_long_section(section_text: str, max_tokens: int = 450) -> list[str]:
    """Split a section cleanly on blank-line paragraph boundaries (falling back to lines if needed)."""
    section_text = section_text.strip("\n")
    if not section_text.strip():
        return []
    if approx_token_count(section_text) <= max_tokens:
        return [section_text]

    raw_paragraphs = [p for p in re.split(r"\n[ \t]*\n", section_text) if p.strip()]
    units: list[str] = []
    for para in raw_paragraphs:
        if approx_token_count(para) > max_tokens:
            units.extend(_split_oversized_paragraph(para, max_tokens))
        else:
            units.append(para)

    parts: list[str] = []
    current: list[str] = []
    current_tok = 0

    for unit in units:
        unit_tok = approx_token_count(unit)
        if current and current_tok + unit_tok > max_tokens:
            parts.append("\n\n".join(current))
            current = [unit]
            current_tok = unit_tok
        else:
            current.append(unit)
            current_tok += unit_tok

    if current:
        parts.append("\n\n".join(current))
    return parts


def _is_rst_metadata_stub(text: str) -> bool:
    """Skip RST preamble blocks that only contain directives like .. meta:: or .. _label:."""
    non_empty = [line for line in text.splitlines() if line.strip()]
    return bool(non_empty) and all(
        line.lstrip().startswith((".. ", ":")) for line in non_empty
    )


def parse_markdown_sections(text: str) -> list[tuple[str, str]]:
    """Parse Markdown into (section_breadcrumb, section_text) preserving code fences."""
    lines = text.splitlines()
    sections: list[tuple[str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    in_code_fence = False

    def flush() -> None:
        body = "\n".join(buffer).strip("\n")
        if body.strip():
            breadcrumb = " > ".join(h for _, h in heading_stack) or "Root"
            sections.append((breadcrumb, body))

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            buffer.append(line)
            continue

        if not in_code_fence:
            match = re.match(r"^(#{1,4})\s+(.+?)\s*$", line)
            if match:
                flush()
                buffer = []
                level = len(match.group(1))
                title = match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                buffer.append(line)
                continue

        buffer.append(line)

    flush()
    return sections


def _is_rst_underline(line: str, prev_line: str) -> bool:
    s = line.strip()
    p = prev_line.strip()
    if not p or len(s) < 3 or len(set(s)) != 1:
        return False
    if s[0] not in RST_UNDERLINE_CHARS:
        return False
    if prev_line.startswith((" ", "\t", ".. ")):
        return False
    return len(s) >= len(p) - 2


def parse_rst_sections(text: str) -> list[tuple[str, str]]:
    """Parse reStructuredText into (section_breadcrumb, section_text)."""
    lines = text.splitlines()
    sections: list[tuple[str, str]] = []
    level_order: list[str] = []
    heading_stack: list[tuple[int, str]] = []
    buffer: list[str] = []

    def flush() -> None:
        body = "\n".join(buffer).strip("\n")
        if body.strip():
            breadcrumb = " > ".join(h for _, h in heading_stack) or "Root"
            sections.append((breadcrumb, body))

    i = 0
    while i < len(lines):
        if i + 1 < len(lines) and _is_rst_underline(lines[i + 1], lines[i]):
            flush()
            buffer = []
            title = lines[i].strip()
            underline_char = lines[i + 1].strip()[0]
            if underline_char not in level_order:
                level_order.append(underline_char)
            level = level_order.index(underline_char) + 1
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            buffer.append(lines[i])
            buffer.append(lines[i + 1])
            i += 2
            continue

        buffer.append(lines[i])
        i += 1

    flush()
    return sections


def chunk_document(doc_meta: dict, raw_text: str, max_tokens: int = 450) -> list[DocChunk]:
    """Chunk one pinned document using structure-aware parsing for .md or .rst."""
    suffix = Path(doc_meta["local_relpath"]).suffix.lower()
    if suffix == ".md":
        raw_sections = parse_markdown_sections(raw_text)
    elif suffix == ".rst":
        raw_sections = parse_rst_sections(raw_text)
    else:
        raw_sections = [("Root", raw_text)]

    chunks: list[DocChunk] = []
    idx = 0
    for breadcrumb, sec_text in raw_sections:
        if len(sec_text.strip()) < 40 or (suffix == ".rst" and _is_rst_metadata_stub(sec_text)):
            continue
        header_prefix = f"[{doc_meta['library']} {doc_meta['version']} | {breadcrumb}]\n\n"
        body_budget = max(120, max_tokens - approx_token_count(header_prefix))
        for sub_text in _split_long_section(sec_text, max_tokens=body_budget):
            contextualized = f"{header_prefix}{sub_text}"
            tok_count = approx_token_count(contextualized)
            signals, counts, density = detect_trap_metrics(sub_text, tok_count)
            idx += 1
            chunks.append(
                DocChunk(
                    chunk_id=f"{doc_meta['doc_id']}_c{idx:03d}",
                    doc_id=doc_meta["doc_id"],
                    library=doc_meta["library"],
                    version=doc_meta["version"],
                    source_path=doc_meta["source_path"],
                    section_path=breadcrumb,
                    text=contextualized,
                    char_len=len(contextualized),
                    approx_tokens=tok_count,
                    trap_signals=signals,
                    trap_counts=counts,
                    trap_density=density,
                )
            )
    return chunks


def rank_candidates_by_category(
    chunks: list[DocChunk],
    category: str,
    min_tokens: int = 60,
    top_k: int = 10,
) -> list[DocChunk]:
    """Rank candidate chunks for a single trap category by density (per 100 tokens), then raw count."""
    eligible = [
        c
        for c in chunks
        if c.approx_tokens >= min_tokens and c.trap_counts.get(category, 0) > 0
    ]
    return sorted(
        eligible,
        key=lambda c: (c.trap_density.get(category, 0.0), c.trap_counts.get(category, 0)),
        reverse=True,
    )[:top_k]


def keyword_hit_frequencies(chunks: list[DocChunk]) -> dict[str, list[tuple[str, int]]]:
    """Count how many chunks each matched trap phrase appears in, grouped by category."""
    counters: dict[str, Counter[str]] = {cat: Counter() for cat in TRAP_PATTERNS}
    for ch in chunks:
        for cat, phrases in ch.trap_signals.items():
            for phrase in phrases:
                counters[cat][phrase] += 1
    return {cat: cnt.most_common() for cat, cnt in counters.items()}


def build_stage1_chunks(
    manifest_path: Path, output_jsonl: Path, max_tokens: int = 450
) -> list[DocChunk]:
    """Load manifest.json, chunk all documents, and write JSONL output."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_dir = manifest_path.parent
    all_chunks: list[DocChunk] = []

    for doc_meta in manifest["documents"]:
        raw_path = raw_dir / doc_meta["local_relpath"]
        raw_text = raw_path.read_text(encoding="utf-8")
        all_chunks.extend(chunk_document(doc_meta, raw_text, max_tokens=max_tokens))

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for ch in all_chunks:
            f.write(json.dumps(asdict(ch), ensure_ascii=False) + "\n")
    return all_chunks


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    chunks = build_stage1_chunks(
        manifest_path=root / "data" / "raw_docs" / "manifest.json",
        output_jsonl=root / "data" / "chunks_stage1.jsonl",
        max_tokens=450,
    )
    max_tok = max(c.approx_tokens for c in chunks)
    over_512 = sum(1 for c in chunks if c.approx_tokens > 512)
    print(
        f"Built {len(chunks)} chunks -> data/chunks_stage1.jsonl "
        f"(max_tokens={max_tok}, over_512={over_512})"
    )
    for cat in ("negation", "exception", "constraint"):
        print(f"\nTop 5 candidates for [{cat}] (ranked by density / 100 tokens):")
        for c in rank_candidates_by_category(chunks, cat, top_k=5):
            print(
                f"  {c.chunk_id:30s} | dens={c.trap_density[cat]:4.2f} "
                f"| cnt={c.trap_counts[cat]} | tok={c.approx_tokens:3d} "
                f"| {c.section_path[:46]}"
            )
