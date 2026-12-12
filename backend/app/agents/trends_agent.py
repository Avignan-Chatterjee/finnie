from __future__ import annotations
from typing import Dict, Any, List
from openai import AsyncOpenAI
from ..config import settings

client = AsyncOpenAI(api_key=settings.openai_api_key or None)

SYSTEM = (
    "You analyze market trends. Summarize momentum, volatility, and notable news/themes"
    " for a list of tickers. Keep it brief and actionable."
)

async def run(tickers: List[str], latest: Dict[str, Any] | None = None) -> str:
    msgs = [{"role": "system", "content": SYSTEM}]
    content = f"Tickers: {', '.join(tickers)}\n"
    if latest:
        content += f"Latest data: {latest}"
    msgs.append({"role": "user", "content": content})
    resp = await client.chat.completions.create(
        model=settings.llm_model,
        messages=msgs,
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()
