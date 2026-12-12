from __future__ import annotations
from typing import Any, Dict, List
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from . import chat_agent, portfolio_agent, trends_agent, data_agent, rag_agent
from typing import List

# Simple shared state structure for the graph
class State(dict):
    pass

# Define nodes
async def node_chat(state: State) -> State:
    user_input: str = state.get("user_input", "")
    # Pass-through for precomputed answers
    if state.get("final_answer"):
        state["chat_reply"] = state.get("final_answer")
        return state
    if state.get("rag_direct_answer"):
        state["chat_reply"] = state.get("rag_direct_answer")
        return state
    hints_parts = []
    if state.get("rag_context"):
        hints_parts.append(str(state.get("rag_context")))
    if state.get("history_str"):
        hints_parts.append("History:\n" + str(state.get("history_str")))
    context = {"hints": "\n\n".join(hints_parts) if hints_parts else None}
    reply = await chat_agent.run(user_input, context)
    state["chat_reply"] = reply
    return state

async def node_rag(state: State) -> State:
    # Run only when explicitly requested via `use_rag`
    if not state.get("use_rag"):
        return state
    question = state.get("user_input", "")
    try:
        out = await rag_agent.run(question)
        state["rag_direct_answer"] = out.get("answer", "")
        state["rag_sources"] = out.get("sources", [])
    except Exception as e:
        state["rag_error"] = str(e)
    return state

async def node_portfolio(state: State) -> State:
    portfolio = state.get("portfolio", [])
    if not portfolio:
        return state
    # Enrich price from latest_quotes if missing
    latest = state.get("latest_quotes", {})
    enriched: List[dict] = []
    for p in portfolio:
        sym = p.get("symbol")
        price = p.get("price") or 0.0
        if (not price) and latest.get(sym):
            price = latest[sym].get("price", 0.0)
        enriched.append({**p, "price": price})
    text = await portfolio_agent.run(enriched, notes=state.get("user_input"))
    state["portfolio_insights"] = text
    return state

async def node_trends(state: State) -> State:
    tickers: List[str] = state.get("tickers", [])
    if not tickers:
        return state
    latest = state.get("latest_quotes")
    text = await trends_agent.run(tickers, latest)
    state["trends"] = text
    return state

async def node_data(state: State) -> State:
    tickers: List[str] = state.get("tickers", [])
    if not tickers:
        return state
    latest = await data_agent.run(tickers)
    state["latest_quotes"] = latest
    return state

async def node_load_portfolio(state: State) -> State:
    # Load portfolio from DB via agent's tool
    try:
        positions = await portfolio_agent.get_portfolio()
    except Exception as e:
        state["portfolio_error"] = str(e)
        return state
    state["portfolio"] = positions
    # Seed tickers for market data fetch
    state["tickers"] = [p.get("symbol", "").upper() for p in positions if p.get("symbol")]
    return state

# Build a simple linear pipeline with branching
mem = MemorySaver()
workflow = StateGraph(State)
workflow.add_node("data", node_data)
workflow.add_node("portfolio", node_portfolio)
workflow.add_node("trends", node_trends)
workflow.add_node("rag", node_rag)
workflow.add_node("load_portfolio", node_load_portfolio)
workflow.add_node("chat", node_chat)

# Edges: start -> data -> (portfolio, trends) -> chat -> end
def route_entry(state: State) -> str:
    txt = (state.get("user_input") or "").lower()
    tax_kw = ["tax", "capital gain", "deduction", "irs", "filing", "1099", "w-2", "w2", "k-1", "k1", "harvest"]
    port_kw = ["portfolio", "position", "holdings", "allocation", "rebalance", "p&l", "unrealized", "realized", "exposure"]
    # If portfolio data is present, prefer portfolio path
    if state.get("portfolio"):
        return "portfolio_path"
    if any(k in txt for k in tax_kw):
        return "rag"
    if any(k in txt for k in port_kw):
        return "portfolio_path"
    return "general"

workflow.add_conditional_edges(
    START,
    route_entry,
    {
        "rag": "rag",
        "portfolio_path": "load_portfolio",
        "general": "data",
    },
)

# Portfolio path: load -> data -> portfolio -> chat
workflow.add_edge("load_portfolio", "data")
workflow.add_edge("data", "portfolio")
workflow.add_edge("portfolio", "chat")

# Tax path: rag -> chat
workflow.add_edge("rag", "chat")

# General path: data -> trends -> chat
workflow.add_edge("data", "trends")
workflow.add_edge("trends", "chat")
workflow.add_edge("chat", END)

app_graph = workflow.compile(checkpointer=mem)
