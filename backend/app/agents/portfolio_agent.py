from __future__ import annotations
from typing import Dict, Any, List
from openai import AsyncOpenAI
from ..config import settings
from ..db import list_positions

client = AsyncOpenAI(api_key=settings.openai_api_key or None)

SYSTEM = (
    "You are a portfolio analyst. Given positions with symbol, qty, cost_basis, and current price,"
    " compute P&L, allocation, and simple risk notes. Be cautious and add a disclaimer."
)

async def get_portfolio(user_id: int | None = None) -> List[Dict[str, Any]]:
    """Tool: Retrieve portfolio positions from the DB."""
    if user_id is None:
        return []
    return await list_positions(user_id)


async def run(portfolio: List[Dict[str, Any]] | None, notes: str | None = None) -> str:
    # If not provided explicitly, rely on DB only when a user_id is wired in higher layers.
    msgs = [{"role": "system", "content": SYSTEM}]
    content = "Portfolio Positions:\n" + "\n".join(
        f"- {p['symbol']}: qty={p['qty']}, cost={p['cost_basis']}, price={p.get('price', 0)}" for p in portfolio
    )
    if notes:
        content += f"\nNotes: {notes}"
    msgs.append({"role": "user", "content": content})
    resp = await client.chat.completions.create(
        model=settings.llm_model,
        messages=msgs,
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()
