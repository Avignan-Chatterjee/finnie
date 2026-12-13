from __future__ import annotations
import asyncio
import json
import uuid
import os
import io
from typing import Any, Dict, List
from fastapi import FastAPI, HTTPException, UploadFile, File, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from .config import settings
from .agents.graph import app_graph, State
from .agents import data_agent, trends_agent, portfolio_agent, chat_agent
from .rag.query import query as rag_query
from .rag.index import ingest_folder, ingest as rag_ingest_docs
from .agents import rag_agent
from .agents import trend_chat as trend_chat_agent
from .agents import portfolio_chat as portfolio_chat_agent
from .data.market import get_histories
from .db import init_db, upsert_positions, list_positions, delete_position, create_user, get_user_by_email
from .auth import hash_password, verify_password, create_access_token, get_current_user

app = FastAPI(title="Personal Finance Assistant API", version="0.1.0")

# Allow multiple comma-separated origins from settings; default to * in dev if empty
origins = [o.strip() for o in (settings.cors_origin or "").split(",") if o.strip()]
if not origins:
    origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
async def health():
    return {"status": "ok"}


@app.on_event("startup")
async def _on_startup():
    # Initialize database tables
    try:
        await init_db()
    except Exception as e:
        # Log or ignore; app still serves non-DB routes
        pass


# -------- Auth --------
@app.post("/api/auth/register")
async def auth_register(payload: Dict[str, Any]):
    email = (payload.get("email") or "").strip().lower()
    password = payload.get("password") or ""
    if not email or not password:
        raise HTTPException(400, "email and password required")
    try:
        user = await create_user(email, hash_password(password))
    except ValueError as ve:
        raise HTTPException(400, str(ve))
    token = create_access_token(str(user["id"]))
    return {"access_token": token, "token_type": "bearer", "user": {"id": user["id"], "email": user["email"]}}


@app.post("/api/auth/login")
async def auth_login(payload: Dict[str, Any]):
    email = (payload.get("email") or "").strip().lower()
    password = payload.get("password") or ""
    if not email or not password:
        raise HTTPException(400, "email and password required")
    user = await get_user_by_email(email)
    if not user or not verify_password(password, user.get("password_hash", "")):
        raise HTTPException(401, "invalid credentials")
    token = create_access_token(str(user["id"]))
    return {"access_token": token, "token_type": "bearer", "user": {"id": user["id"], "email": user["email"]}}

@app.post("/api/rag/ingest")
async def rag_ingest():
    res = ingest_folder()
    return {"ingested_docs": res.get("docs", 0), "ingested_chunks": res.get("chunks", 0)}

@app.post("/api/rag/ask")
async def rag_ask(payload: Dict[str, Any]):
    question = payload.get("question", "")
    if not question:
        raise HTTPException(400, "question is required")
    out = await rag_agent.run(question, top_k=payload.get("top_k"))
    return out


@app.post("/api/trends/chat")
async def trends_chat(payload: Dict[str, Any]):
    question = payload.get("question", "")
    tickers: List[str] = [t.strip().upper() for t in (payload.get("tickers") or []) if t]
    period: str = payload.get("period", "1mo")
    interval: str = payload.get("interval", "1d")
    analysis: str | None = payload.get("analysis")
    if not question:
        raise HTTPException(400, "question is required")
    if not tickers:
        raise HTTPException(400, "tickers is required (non-empty list)")
    series = await get_histories(tickers, period=period, interval=interval)
    try:
        answer = await trend_chat_agent.run(question, series, period, interval, analysis)
    except Exception as e:
        raise HTTPException(500, f"trend chat failed: {e}")
    return {"answer": answer}


@app.post("/api/rag/upload")
async def rag_upload(files: List[UploadFile] = File(...), persist: bool = False):
    # Accept text/markdown uploads, chunk and ingest directly
    docs: List[tuple[str, str]] = []
    saved: List[str] = []
    for uf in files:
        try:
            raw = await uf.read()
            content_type = (uf.content_type or "").lower()
            name = uf.filename or uuid.uuid4().hex
            if content_type == "application/pdf" or (name.lower().endswith(".pdf")):
                # Extract text from PDF bytes via pypdf
                try:
                    from pypdf import PdfReader
                    reader = PdfReader(io.BytesIO(raw))
                    parts = []
                    for page in reader.pages:
                        txt = page.extract_text() or ""
                        if txt:
                            parts.append(txt)
                    text = "\n\n".join(parts)
                except Exception:
                    text = ""
            else:
                text = raw.decode("utf-8", errors="ignore")
        finally:
            await uf.close()
        name = uf.filename or name
        if persist:
            base = os.path.basename(name)
            target_dir = os.path.join("./backend/data/docs", "uploads")
            os.makedirs(target_dir, exist_ok=True)
            target = os.path.join(target_dir, base)
            with open(target, "w", encoding="utf-8") as fh:
                fh.write(text)
            saved.append(target)
            docs.append((target, text))
        else:
            docs.append((name, text))
    res = rag_ingest_docs(docs)
    return {"ingested_docs": res.get("docs", 0), "ingested_chunks": res.get("chunks", 0), "saved": saved}


# Portfolio DB endpoints
@app.get("/api/portfolio")
async def portfolio_list(user=Depends(get_current_user)):
    return {"positions": await list_positions(user["id"])}


@app.post("/api/portfolio/upsert")
async def portfolio_upsert(payload: Dict[str, Any], user=Depends(get_current_user)):
    positions = payload.get("positions", [])
    if not isinstance(positions, list):
        raise HTTPException(400, "positions must be a list")
    n = await upsert_positions(user["id"], positions)
    return {"updated": n}


@app.delete("/api/portfolio/{symbol}")
async def portfolio_delete(symbol: str, user=Depends(get_current_user)):
    ok = await delete_position(user["id"], symbol)
    if not ok:
        raise HTTPException(404, f"{symbol} not found")
    return {"deleted": symbol.upper()}

@app.post("/api/chat/stream")
async def chat_stream(payload: Dict[str, Any], user=Depends(get_current_user)):
    user_input: str = payload.get("message", "")
    tickers: List[str] = payload.get("tickers") or settings.allowed_tickers.split(",")
    use_rag: bool = bool(payload.get("use_rag", False))
    # Optional history for context-aware chat (list of {role, content})
    history = payload.get("history") or []
    history_lines = []
    for m in history[-8:]:  # last 8 messages
        role = m.get("role", "user")
        content = m.get("content", "")
        history_lines.append(f"{role}: {content}")
    history_str = "\n".join(history_lines)
    # Fetch RAG context
    rdocs = rag_query(user_input, k=3)

    initial_state: State = {
        "user_input": user_input,
        "tickers": [t.strip().upper() for t in tickers if t],
        "rag_context": "\n\n".join(rdocs),
        "history_str": history_str,
        "use_rag": use_rag,
    }
    # Optional portfolio provided by client
    positions = payload.get("portfolio")
    if isinstance(positions, list) and positions:
        initial_state["portfolio"] = positions
        # If client didn't specify tickers explicitly, derive from portfolio
        if not payload.get("tickers"):
            syms = [p.get("symbol", "").upper() for p in positions if p.get("symbol")]
            initial_state["tickers"] = [s for s in syms if s]

    # Resolve thread once, outside generator
    req_thread = payload.get("thread_id")
    isolated_thread = f"user-{user['id']}:{req_thread or uuid.uuid4().hex}"
    cfg = {"configurable": {"thread_id": isolated_thread}}

    async def gen():
        yield "data: {\"stage\":\"start\"}\n\n"
        # Use async streaming for LangGraph v1 with a per-request thread_id
        async for event in app_graph.astream(initial_state, config=cfg, stream_mode="values"):
            try:
                payload_str = json.dumps(event, default=str)
            except Exception:
                payload_str = json.dumps({"event": str(event)})
            yield f"data: {payload_str}\n\n"
        # Final state for convenience
        final_state = None
        try:
            snap = await app_graph.aget_state(cfg)
            if snap is not None:
                # LangGraph StateSnapshot has .values
                final_state = getattr(snap, "values", None) or getattr(snap, "state", None)
        except Exception:
            pass
        if final_state is None:
            # Fallback to sequential agent calls
            final_state = {**initial_state}
            try:
                latest = await data_agent.run(initial_state.get("tickers", []))
                final_state["latest_quotes"] = latest
            except Exception as e:
                final_state["latest_quotes_error"] = str(e)
            try:
                t_text = await trends_agent.run(initial_state.get("tickers", []), final_state.get("latest_quotes"))
                final_state["trends"] = t_text
            except Exception as e:
                final_state["trends_error"] = str(e)
            try:
                reply = await chat_agent.run(initial_state.get("user_input", ""), {"hints": initial_state.get("rag_context")})
                final_state["chat_reply"] = reply
            except Exception as e:
                final_state["chat_error"] = str(e)
        try:
            final_payload_str = json.dumps({"stage": "final", "state": final_state}, default=str)
        except Exception:
            final_payload_str = json.dumps({"stage": "final", "state": str(final_state)})
        yield f"data: {final_payload_str}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")

@app.post("/api/portfolio/analyze")
async def portfolio_analyze(payload: Dict[str, Any]):
    # If positions not provided, use DB portfolio
    positions = payload.get("positions")
    state: State = {"user_input": payload.get("notes", "")}
    if isinstance(positions, list) and positions:
        state["portfolio"] = positions
        state["tickers"] = [p.get("symbol", "").upper() for p in positions if p.get("symbol")]
    cfg = {"configurable": {"thread_id": uuid.uuid4().hex}}
    result = await app_graph.ainvoke(state, config=cfg)
    if not isinstance(result, dict) or not result.get("portfolio_insights"):
        # Fallback
        latest = {}
        try:
            latest = await data_agent.run([p.get("symbol", "") for p in positions if p.get("symbol")])
        except Exception as e:
            pass
        insights = ""
        try:
            # Fill price if missing (0 means auto)
            enriched = []
            for p in positions:
                price = p.get("price") or 0.0
                sym = p.get("symbol")
                if (not price) and latest.get(sym):
                    price = latest[sym].get("price", 0.0)
                enriched.append({**p, "price": price})
            insights = await portfolio_agent.run(enriched, notes=state.get("user_input", ""))
        except Exception as e:
            insights = f"Portfolio analysis unavailable: {e}"
        return {"insights": insights, "latest": latest}
    return {"insights": result.get("portfolio_insights", ""), "latest": result.get("latest_quotes", {})}

@app.get("/api/market/trends")
async def market_trends(tickers: str | None = None):
    tickers = tickers or settings.allowed_tickers
    state: State = {"tickers": [t.strip().upper() for t in tickers.split(",") if t]}
    cfg = {"configurable": {"thread_id": uuid.uuid4().hex}}
    result = await app_graph.ainvoke(state, config=cfg)
    if not isinstance(result, dict) or not result.get("trends"):
        # Fallback
        latest = {}
        try:
            latest = await data_agent.run(state.get("tickers", []))
        except Exception as e:
            pass
        t_text = ""
        try:
            t_text = await trends_agent.run(state.get("tickers", []), latest)
        except Exception as e:
            t_text = f"Trends unavailable: {e}"
        return {"trends": t_text, "latest": latest}
    return {"trends": result.get("trends", ""), "latest": result.get("latest_quotes", {})}


@app.get("/api/market/quotes")
async def market_quotes(tickers: str):
    symbols = [t.strip().upper() for t in (tickers or "").split(",") if t.strip()]
    if not symbols:
        raise HTTPException(400, "tickers query param required")
    latest = await data_agent.run(symbols)
    return {"latest": latest}


@app.post("/api/portfolio/chat")
async def portfolio_chat(payload: Dict[str, Any]):
    question = payload.get("question", "")
    positions = payload.get("positions") or []
    if not question:
        raise HTTPException(400, "question is required")
    if not isinstance(positions, list) or not positions:
        raise HTTPException(400, "positions must be a non-empty list")
    # Fetch live prices for all symbols and enrich positions
    syms = [p.get("symbol", "").upper() for p in positions if p.get("symbol")]
    latest = {}
    if syms:
        try:
            latest = await data_agent.run(syms)
        except Exception:
            latest = {}
    enriched = []
    for p in positions:
        sym = p.get("symbol", "").upper()
        price = p.get("price") or 0.0
        if sym in latest and latest[sym].get("price"):
            price = latest[sym]["price"]
        enriched.append({**p, "price": price})
    try:
        answer = await portfolio_chat_agent.run(question, enriched)
    except Exception as e:
        raise HTTPException(500, f"portfolio chat failed: {e}")
    return {"answer": answer, "latest": latest}


@app.get("/api/market/history")
async def market_history(
    tickers: str,
    period: str = "1mo",
    interval: str = "1d",
):
    symbols = [t.strip().upper() for t in (tickers or "").split(",") if t.strip()]
    if not symbols:
        raise HTTPException(400, "tickers query param required")
    data = await get_histories(symbols, period=period, interval=interval)
    return {"series": data, "period": period, "interval": interval}
