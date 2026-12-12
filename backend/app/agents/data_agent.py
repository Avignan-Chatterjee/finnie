from __future__ import annotations
from typing import List, Dict, Any
from ..data.market import get_quotes

async def run(symbols: List[str]) -> Dict[str, Any]:
    quotes = await get_quotes(symbols)
    return {s: q.__dict__ for s, q in quotes.items()}
