from __future__ import annotations
import os
import re
from typing import List, Tuple, Dict, Any
from ..config import settings


def _naive_docs(folder: str = "./backend/data/docs") -> List[Tuple[str, str]]:
    docs: List[Tuple[str, str]] = []
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith((".md", ".txt")):
                path = os.path.join(root, f)
                try:
                    with open(path, "r", encoding="utf-8") as fh:
                        docs.append((path, fh.read()))
                except Exception:
                    pass
    return docs


def _naive_query(q: str, k: int = 4) -> List[str]:
    # Simple lexical scoring: sum of term occurrences (case-insensitive)
    terms = [t for t in re.split(r"\W+", q.lower()) if t]
    if not terms:
        return []
    scored: List[Tuple[float, str]] = []
    for _, text in _naive_docs():
        low = text.lower()
        score = sum(low.count(t) for t in terms)
        if score > 0:
            scored.append((float(score), text))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [t for _, t in scored[:k]]


def retrieve(q: str, k: int | None = None) -> List[Dict[str, Any]]:
    """Vector retrieve top-k chunks with metadata. Falls back to lexical search."""
    k = k or settings.rag_top_k
    if not settings.openai_api_key:
        # lexical fallback returns only texts
        return [{"text": t, "source": "naive", "score": None} for t in _naive_query(q, k)]
    from .index import get_client, get_collection  # lazy import to avoid heavy deps when unused
    client = get_client()
    col = get_collection(client)
    res = col.query(query_texts=[q], n_results=k, include=["documents", "distances", "metadatas"])
    docs = (res.get("documents") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    out: List[Dict[str, Any]] = []
    for i, t in enumerate(docs):
        meta = metas[i] if i < len(metas) else {}
        dist = dists[i] if i < len(dists) else None
        out.append({"text": t, "source": meta.get("source"), "score": dist, "metadata": meta})
    return out


def query(q: str, k: int = 4) -> List[str]:
    """Back-compat helper: returns only the retrieved texts."""
    items = retrieve(q, k)
    return [it.get("text", "") for it in items]
