from __future__ import annotations
from typing import Dict, Any
from openai import AsyncOpenAI
from ..config import settings

client = AsyncOpenAI(api_key=settings.openai_api_key or None)

SYSTEM = (
    "You are Finnie, a helpful financial assistant."
    " Keep answers concise and include clear next steps."
)

async def run(user_input: str, context: Dict[str, Any]) -> str:
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_input},
    ]
    if context.get("hints"):
        msgs.append({"role": "system", "content": f"Context: {context['hints']}"})
    resp = await client.chat.completions.create(
        model=settings.llm_model,
        messages=msgs,
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()
