from __future__ import annotations
from typing import Dict, Any, List
from datetime import datetime
from openai import AsyncOpenAI
from ..config import settings

client = AsyncOpenAI(api_key=settings.openai_api_key or None)

SYSTEM = (
    "You are a helpful market trends analyst. Answer using ONLY the provided price history and optional analysis. "
    "If the answer is not supported by the data, say you don't know. Be concise and focus on actionable insights."
)


def _summarize_series(series: Dict[str, List[Dict[str, Any]]], max_points: int = 12) -> str:
    """Create a compact summary per ticker with start/end and sampled points."""
    lines: List[str] = []
    for sym, pts in series.items():
        if not pts:
            lines.append(f"{sym}: (no data)")
            continue
        # ensure sorted by date
        srt = sorted(pts, key=lambda p: p.get("date"))
        start = float(srt[0].get("close", 0.0))
        end = float(srt[-1].get("close", 0.0))
        chg = ((end - start) / start * 100.0) if start else 0.0
        lines.append(f"{sym}: {start:.2f} -> {end:.2f} ({chg:+.2f}%)")
        # sample evenly up to max_points
        n = len(srt)
        if n > 1 and max_points > 0:
            step = max(1, n // max_points)
            sample = srt[::step]
            pts_lines = []
            for p in sample[:max_points]:
                d = p.get("date")
                try:
                    # date may already be ISO string
                    d_str = d if isinstance(d, str) else str(d)
                except Exception:
                    d_str = str(d)
                pts_lines.append(f"({d_str}, {float(p.get('close', 0.0)):.2f})")
            if pts_lines:
                lines.append(f"  sample: {'; '.join(pts_lines)}")
    return "\n".join(lines)


async def run(question: str, series: Dict[str, List[Dict[str, Any]]], period: str, interval: str, analysis: str | None = None) -> str:
    summary = _summarize_series(series)
    context_parts = [
        f"Period: {period}, Interval: {interval}",
        "Price summary:",
        summary,
    ]
    if analysis:
        context_parts.append("\nInitial analysis:\n" + analysis)
    ctx = "\n".join(context_parts)
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Question: {question}\n\nContext:\n{ctx}"},
    ]
    resp = await client.chat.completions.create(
        model=settings.llm_model,
        messages=msgs,
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()
