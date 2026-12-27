"""Hybrid retrieval: BM25 (exact terms, numbers, tickers) + dense vectors in Chroma, fused with reciprocal rank fusion."""

from __future__ import annotations

import json
import re
from pathlib import Path

from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from . import config as C

_STOP = set(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "s",
        "the",
        "to",
        "was",
        "were",
        "what",
        "which",
        "with",
    ]
)


def bm25_tokens(text: str) -> list[str]:
    """Lowercase word tokens without stop words. The default BM25 preprocessing only splits on spaces, so
    'Income' and 'income.' never matched (5/15 numeric questions retrieved the figure, 14/15 with this)."""
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]


def to_documents(rows: list[dict]) -> list[Document]:
    return [Document(page_content=r["text"], metadata={**r["meta"], "chunk_id": r["id"]}, id=r["id"]) for r in rows]


class HybridIndex:
    def __init__(
        self,
        docs: list[Document],
        embeddings: Embeddings,
        persist_dir: Path | None = None,
        k: int = C.TOP_K,
        collection: str = "filings",
    ):
        import chromadb

        settings = chromadb.config.Settings(anonymized_telemetry=False)
        self.k, self.docs = k, docs
        self.vs = Chroma(
            collection_name=collection,
            embedding_function=embeddings,
            client_settings=settings,
            persist_directory=str(persist_dir) if persist_dir else None,
        )
        if not self.vs.get(limit=1)["ids"]:
            for i in range(0, len(docs), 256):
                batch = docs[i : i + 256]
                self.vs.add_documents(batch, ids=[d.id for d in batch])
        self.bm25 = BM25Retriever.from_documents(docs, k=k * 2, preprocess_func=bm25_tokens)

    def search(
        self, query: str, ticker: str | None = None, k: int | None = None, mode: str = "hybrid"
    ) -> list[Document]:
        k = k or self.k
        dense = self.vs.as_retriever(search_kwargs={"k": k * 2, **({"filter": {"ticker": ticker}} if ticker else {})})
        if mode == "dense":
            hits = dense.invoke(query)
        else:
            bm = self.bm25
            if ticker:  # BM25 has no metadata filter: over-fetch, then filter
                bm = BM25Retriever.from_documents(
                    [d for d in self.docs if d.metadata["ticker"] == ticker], k=k * 2, preprocess_func=bm25_tokens
                )
            if mode == "bm25":
                hits = bm.invoke(query)
            else:
                hits = EnsembleRetriever(
                    retrievers=[bm, dense], weights=[0.5, 0.5], c=C.RRF_K, id_key="chunk_id"
                ).invoke(query)
        return hits[:k]


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
