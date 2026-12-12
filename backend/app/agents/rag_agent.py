from __future__ import annotations
from typing import Dict, Any, List
from openai import AsyncOpenAI
from ..config import settings
from ..rag.query import retrieve

client = AsyncOpenAI(api_key=settings.openai_api_key or None)

SYSTEM = (
    "You are a domain-specific assistant. Answer using ONLY the provided context. "
    "If the answer is not in the context, say you don't know. "
    "Cite sources at the end as [source] using filenames when possible. Keep it concise."
)


def _format_sources(items: List[Dict[str, Any]]) -> str:
    # Prefer basename of file paths if available
    names: List[str] = []
    for it in items:
        src = it.get("source") or ""
        if src:
            names.append(src.split("/")[-1])
    # Deduplicate preserving order
    seen = set()
    ordered = []
    for n in names:
        if n not in seen:
            seen.add(n)
            ordered.append(n)
    return ", ".join(ordered)


def _build_context(items: List[Dict[str, Any]], max_chars: int = 6000) -> str:
    buf: List[str] = []
    size = 0
    for i, it in enumerate(items, start=1):
        text = it.get("text", "").strip()
        src = it.get("source") or f"chunk-{i}"
        chunk = f"[Source: {src}]\n{text}\n"
        if size + len(chunk) > max_chars:
            break
        buf.append(chunk)
        size += len(chunk)
    return "\n\n".join(buf)


async def run(question: str, top_k: int | None = None) -> Dict[str, Any]:
    """Retrieve top-k chunks and generate an answer grounded in them."""
    k = top_k or settings.rag_top_k
    items = retrieve(question, k=k)
    context = _build_context(items)
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Question: {question}\n\nContext:\n{context}"},
    ]
    resp = await client.chat.completions.create(
        model=settings.llm_model,
        messages=msgs,
        temperature=0.1,
    )
    answer = resp.choices[0].message.content.strip()
    sources = _format_sources(items)
    if sources:
        answer = f"{answer}\n\nSources: [{sources}]"
    return {"answer": answer, "sources": items}
