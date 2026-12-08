"""Fetch a small, version-pinned corpus of real PyTorch and FastAPI docs.

This script downloads raw `.rst` and `.md` files directly from official GitHub
release tags (no giant repo clone required) and writes a `manifest.json` with
source URLs, pinned tags, and SHA-256 hashes for full reproducibility.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DOCS_DIR = ROOT_DIR / "data" / "raw_docs"

PINNED_SOURCES = [
    # PyTorch v2.5.1 (.rst)
    {
        "doc_id": "pytorch_tensor_view",
        "library": "pytorch",
        "version": "v2.5.1",
        "repo": "pytorch/pytorch",
        "source_path": "docs/source/tensor_view.rst",
        "local_relpath": "pytorch/tensor_view.rst",
    },
    {
        "doc_id": "pytorch_cuda_notes",
        "library": "pytorch",
        "version": "v2.5.1",
        "repo": "pytorch/pytorch",
        "source_path": "docs/source/notes/cuda.rst",
        "local_relpath": "pytorch/cuda.rst",
    },
    {
        "doc_id": "pytorch_autograd_notes",
        "library": "pytorch",
        "version": "v2.5.1",
        "repo": "pytorch/pytorch",
        "source_path": "docs/source/notes/autograd.rst",
        "local_relpath": "pytorch/autograd.rst",
    },
    # FastAPI 0.115.6 (.md)
    {
        "doc_id": "fastapi_async",
        "library": "fastapi",
        "version": "0.115.6",
        "repo": "fastapi/fastapi",
        "source_path": "docs/en/docs/async.md",
        "local_relpath": "fastapi/async.md",
    },
    {
        "doc_id": "fastapi_deps_yield",
        "library": "fastapi",
        "version": "0.115.6",
        "repo": "fastapi/fastapi",
        "source_path": "docs/en/docs/tutorial/dependencies/dependencies-with-yield.md",
        "local_relpath": "fastapi/dependencies-with-yield.md",
    },
    {
        "doc_id": "fastapi_cors",
        "library": "fastapi",
        "version": "0.115.6",
        "repo": "fastapi/fastapi",
        "source_path": "docs/en/docs/tutorial/cors.md",
        "local_relpath": "fastapi/cors.md",
    },
    {
        "doc_id": "fastapi_background_tasks",
        "library": "fastapi",
        "version": "0.115.6",
        "repo": "fastapi/fastapi",
        "source_path": "docs/en/docs/tutorial/background-tasks.md",
        "local_relpath": "fastapi/background-tasks.md",
    },
]


def download_text(url: str) -> bytes:
    req = Request(url, headers={"User-Agent": "ViTech-RAG-Diag/0.1"})
    with urlopen(req, timeout=30) as resp:
        return resp.read()


def main() -> None:
    RAW_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_entries = []

    for item in PINNED_SOURCES:
        raw_url = (
            f"https://raw.githubusercontent.com/"
            f"{item['repo']}/{item['version']}/{item['source_path']}"
        )
        target_path = RAW_DOCS_DIR / item["local_relpath"]
        target_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            payload = download_text(raw_url)
        except (HTTPError, URLError) as exc:
            raise RuntimeError(f"Failed to download {raw_url}: {exc}") from exc

        target_path.write_bytes(payload)
        sha256 = hashlib.sha256(payload).hexdigest()
        line_count = payload.decode("utf-8", errors="replace").count("\n") + 1

        manifest_entries.append(
            {
                **item,
                "raw_url": raw_url,
                "bytes": len(payload),
                "lines": line_count,
                "sha256": sha256,
            }
        )
        print(
            f"[OK] {item['doc_id']:26s} | {item['library']}@{item['version']} "
            f"| {line_count:4d} lines | {len(payload):6d} bytes"
        )

    manifest = {
        "project": "ViTech-RAG-Diag",
        "stage": "stage1_vertical_slice",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_docs": len(manifest_entries),
        "documents": manifest_entries,
    }
    manifest_path = RAW_DOCS_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
