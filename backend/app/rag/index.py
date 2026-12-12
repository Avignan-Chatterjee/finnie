from __future__ import annotations
import os
import uuid
from typing import Iterable, List, Tuple, Dict, Any
import io
import chromadb
from chromadb.utils import embedding_functions
from ..config import settings


def get_client(persist_dir: str | None = None):
    persist_dir = persist_dir or settings.rag_persist_dir
    os.makedirs(persist_dir, exist_ok=True)
    return chromadb.PersistentClient(path=persist_dir)


def _embedding_function():
    if settings.openai_api_key:
        return embedding_functions.OpenAIEmbeddingFunction(
            api_key=settings.openai_api_key,
            model_name=settings.embeddings_model,
        )
    # Fallback: SentenceTransformers (small, local). Requires sentence-transformers to be installed.
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )


def get_collection(client):
    ef = _embedding_function()
    name = settings.rag_collection
    try:
        return client.get_collection(name, embedding_function=ef)
    except Exception:
        return client.create_collection(name, embedding_function=ef)


def _split_by_paragraphs(text: str) -> List[str]:
    parts = [p.strip() for p in text.split("\n\n")]
    return [p for p in parts if p]


def chunk_text(text: str, chunk_size: int | None = None, overlap: int | None = None) -> List[str]:
    """Simple recursive paragraph chunker with character-window overlap.
    Keeps paragraphs intact when possible and slides a window for long content.
    """
    chunk_size = chunk_size or settings.rag_chunk_size
    overlap = overlap or settings.rag_chunk_overlap
    paras = _split_by_paragraphs(text)
    chunks: List[str] = []
    buf: List[str] = []
    cur_len = 0
    for p in paras:
        p_len = len(p)
        if p_len >= chunk_size:
            # Hard wrap a very long paragraph
            start = 0
            while start < p_len:
                end = min(start + chunk_size, p_len)
                chunks.append(p[start:end])
                start = max(end - overlap, start + 1)
            continue
        if cur_len + p_len + 2 <= chunk_size:
            buf.append(p)
            cur_len += p_len + 2
        else:
            if buf:
                chunks.append("\n\n".join(buf))
            # Start a new buffer; seed with overlap from end of previous buffer
            if overlap and chunks:
                tail = chunks[-1]
                buf = [tail[-overlap:]] if len(tail) > overlap else [tail]
                cur_len = sum(len(x) for x in buf) + 2 * (len(buf) - 1)
            else:
                buf = []
                cur_len = 0
            buf.append(p)
            cur_len += p_len + 2
    if buf:
        chunks.append("\n\n".join(buf))
    return chunks


def ingest(documents: Iterable[tuple[str, str]]):
    """Ingest documents as (doc_id, full_text) with chunking and metadata."""
    docs = list(documents or [])
    if not docs:
        return {"chunks": 0, "docs": 0}
    client = get_client()
    col = get_collection(client)
    ids: List[str] = []
    texts: List[str] = []
    metas: List[Dict[str, Any]] = []
    for doc_id, text in docs:
        chunks = chunk_text(text)
        for i, ch in enumerate(chunks):
            cid = f"{doc_id}#chunk-{i}"
            ids.append(cid)
            texts.append(ch)
            metas.append({"source": doc_id, "chunk_index": i})
    # Batch upserts to respect provider limits (e.g., OpenAI 2048 inputs max)
    total = len(ids)
    bs = max(1, int(settings.rag_batch_size))
    if total:
        for start in range(0, total, bs):
            end = min(start + bs, total)
            col.upsert(ids=ids[start:end], documents=texts[start:end], metadatas=metas[start:end])
    return {"chunks": total, "docs": len(docs), "batch_size": bs}


def ingest_folder(folder: str = "./backend/data/docs"):
    docs: List[Tuple[str, str]] = []
    for root, _, files in os.walk(folder):
        for f in files:
            path = os.path.join(root, f)
            fl = f.lower()
            if fl.endswith((".md", ".txt")):
                with open(path, "r", encoding="utf-8") as fh:
                    docs.append((path, fh.read()))
            elif fl.endswith(".pdf"):
                text = pdf_to_text(path)
                if text.strip():
                    docs.append((path, text))
    return ingest(docs)


def clear_collection():
    client = get_client()
    name = settings.rag_collection
    try:
        client.delete_collection(name)
    except Exception:
        pass
    # Recreate for a fresh start
    return get_collection(client)


def pdf_to_text(path: str) -> str:
    """Extract text from a PDF file using pypdf.
    Note: This won't OCR scanned images; for OCR we can add optional Tesseract.
    """
    try:
        from pypdf import PdfReader
    except Exception:
        return ""
    try:
        with open(path, "rb") as fh:
            reader = PdfReader(fh)
            parts: List[str] = []
            for page in reader.pages:
                txt = page.extract_text() or ""
                if txt:
                    parts.append(txt)
            return "\n\n".join(parts)
    except Exception:
        return ""
