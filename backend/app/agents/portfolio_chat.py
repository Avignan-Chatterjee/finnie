from __future__ import annotations
from typing import Dict, Any, List
from openai import AsyncOpenAI
from ..config import settings

client = AsyncOpenAI(api_key=settings.openai_api_key or None)

SYSTEM = (
    "You are a portfolio chat assistant. Answer using ONLY the provided positions and live prices. "
    "Explain allocation, risk, P&L, and simple rebalancing ideas. Be concise and cautious."
)


def _summarize_positions(positions: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    total_value = 0.0
    values: List[float] = []
    for p in positions:
        sym = (p.get("symbol") or "").upper()
        qty = float(p.get("qty", 0) or 0)
        cost = float(p.get("cost_basis", 0) or 0)
        price = float(p.get("price", 0) or 0)
        value = qty * price
        pnl = (price - cost) * qty
        pnl_pct = ((price - cost) / cost * 100.0) if cost else 0.0
        total_value += value
        values.append(value)
        lines.append(f"- {sym}: qty={qty}, cost={cost:.2f}, price={price:.2f}, value={value:.2f}, P&L={pnl:+.2f} ({pnl_pct:+.2f}%)")
    # Allocation summary
    if total_value > 0 and values:
        alloc_lines: List[str] = []
        for p, line in zip(positions, lines):
            sym = (p.get("symbol") or "").upper()
            price = float(p.get("price", 0) or 0)
            qty = float(p.get("qty", 0) or 0)
            value = qty * price
            alloc = value / total_value * 100.0 if total_value else 0.0
            alloc_lines.append(f"  * {sym}: {alloc:.1f}%")
        lines.append("Allocation:\n" + "\n".join(alloc_lines))
    return "\n".join(lines)


async def run(question: str, positions: List[Dict[str, Any]]) -> str:
    context = _summarize_positions(positions)
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Question: {question}\n\nPositions with live prices:\n{context}"},
    ]
    resp = await client.chat.completions.create(
        model=settings.llm_model,
        messages=msgs,
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()
