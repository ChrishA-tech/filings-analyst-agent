"""Corpus build + factory for (index, llm, app) on any backend."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from . import config as C
from . import finance as F
from .agents import build
from .llm import APIEmbeddings, FakeChat, HashEmbeddings, OpenAICompat
from .retrieval import HybridIndex, load_rows, to_documents
from .text import documents


def finance_tool(sec_dir: Path | None = None):
    """Deterministic finance tool from the XBRL facts on disk, or None if no filings have been downloaded.

    Company names come from meta.json (what was actually fetched); falls back to config.COMPANIES."""
    sec_dir = sec_dir or C.DATA / "sec"
    meta_path = sec_dir / "meta.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text())
    facts_by, names = {}, {}
    for t, m in meta.items():
        f = F.load_facts(t, sec_dir)
        if f:
            facts_by[t] = f
            names[t] = m.get("name") or (C.COMPANIES.get(t, (t,))[0])
    return F.make_tool(facts_by, names) if facts_by else None


def build_corpus(sec_dir: Path | None = None, out: Path | None = None) -> Path:
    sec_dir, out = sec_dir or C.DATA / "sec", out or C.DATA / "chunks.jsonl"
    meta = json.loads((sec_dir / "meta.json").read_text())
    problems = []
    with out.open("w") as f:
        for t, m in meta.items():
            filings = m.get("filings") or [{"report_date": m["report_date"]}]  # back-compat: single latest filing
            for fil in filings:
                fy = fil["report_date"][:4]
                path = sec_dir / f"{t}_{fy}_10k.html"
                if not path.exists():
                    path = sec_dir / f"{t}_10k.html"  # legacy single-year layout
                docs = documents(t, m["name"], fy, path.read_text(errors="ignore"))
                items = sorted({d["meta"]["item"] for d in docs})
                size = {
                    i: sum(len(d["text"]) for d in docs if d["meta"]["item"] == i) // 1000
                    for i in ("1", "1A", "7", "8")
                }
                print(f"{t} FY{fy}: {len(docs)} chunks, items {items}, thousand chars in Items 1/1A/7/8: {size}")
                problems += [f"{t} FY{fy} missing Item {i}" for i in ("1", "1A", "7", "8") if i not in items]
                for d in docs:
                    f.write(json.dumps(d) + "\n")
    if problems:  # section split failed: evals by Item would be meaningless
        print("WARNING: " + "; ".join(problems))
    return out


def make(
    backend: str = "ollama",
    verify: bool = True,
    chunks: Path | None = None,
    persist: bool = True,
    chat_model: str | None = None,
    rules: bool = True,
):
    chunks = chunks or C.DATA / "chunks.jsonl"
    rows = load_rows(chunks)
    if backend == "fake":
        llm: Any = FakeChat()
        emb: Any = HashEmbeddings()
        pdir = None
    else:
        llm = OpenAICompat(backend, chat_model=chat_model)
        emb = APIEmbeddings(llm)
        digest = hashlib.md5(chunks.read_bytes(), usedforsecurity=False).hexdigest()[:10]  # new corpus -> new index
        tag = f"{backend}-{llm.embed_model.replace(':', '_').replace('/', '_')}-{digest}"
        pdir = (C.INDEX_DIR / tag) if persist else None
    index = HybridIndex(to_documents(rows), emb, persist_dir=pdir)
    return index, llm, build(index, llm, verify=verify, finance_tool=finance_tool(), rules=rules)
