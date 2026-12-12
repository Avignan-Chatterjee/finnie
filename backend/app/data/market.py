from __future__ import annotations
import asyncio
from dataclasses import dataclass
from typing import Dict, List, Optional, Any
from datetime import datetime
import yfinance as yf

@dataclass
class Quote:
    symbol: str
    price: float
    change: float
    change_percent: float

async def get_quote(symbol: str) -> Optional[Quote]:
    try:
        t = yf.Ticker(symbol)
        info = t.fast_info
        # Try multiple fields, then fall back to recent history close
        price_val = info.get("last_price") or info.get("last_close") or info.get("regular_market_price")
        price: float
        if price_val is None:
            # Fallback: last available close from short history
            hist = t.history(period="5d", interval="1d", auto_adjust=False)
            if hist is not None and not hist.empty:
                price = float(hist["Close"].dropna().iloc[-1])
            else:
                return None
        else:
            price = float(price_val)
        prev = float(info.get("previous_close") or 0) or price
        change = price - prev
        change_pct = (change / prev * 100.0) if prev else 0.0
        return Quote(symbol=symbol, price=price, change=change, change_percent=change_pct)
    except Exception:
        return None

async def get_quotes(symbols: List[str]) -> Dict[str, Quote]:
    results: Dict[str, Quote] = {}
    coros = [get_quote(s) for s in symbols]
    for sym, q in zip(symbols, await asyncio.gather(*coros)):
        if q:
            results[sym] = q
    return results


def _history_sync(symbol: str, period: str = "1mo", interval: str = "1d") -> List[Dict[str, Any]]:
    """Sync helper to fetch historical OHLCV and return a compact list of {date, close}."""
    try:
        t = yf.Ticker(symbol)
        df = t.history(period=period, interval=interval, auto_adjust=False)
        if df is None or df.empty:
            return []
        rows: List[Dict[str, Any]] = []
        for ts, row in df.iterrows():
            # ts can be pandas Timestamp
            dt = ts.to_pydatetime() if hasattr(ts, 'to_pydatetime') else ts
            rows.append({
                "date": dt.isoformat(),
                "close": float(row.get("Close", 0.0) or 0.0),
            })
        return rows
    except Exception:
        return []


async def get_histories(symbols: List[str], period: str = "1mo", interval: str = "1d") -> Dict[str, List[Dict[str, Any]]]:
    """Fetch historical close series for multiple symbols asynchronously using thread pool."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    tasks = [asyncio.to_thread(_history_sync, s, period, interval) for s in symbols]
    for sym, series in zip(symbols, await asyncio.gather(*tasks)):
        if series:
            out[sym] = series
    return out
