"""HTTP API around the agent. POST /ask {"question": "..."} -> structured answer JSON."""

from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

from evidence.agent import policy_check

app = FastAPI(title="GLP-1 evidence agent", version="0.1.0")


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


@lru_cache(maxsize=1)
def agent():
    from evidence.agent import load_default

    return load_default()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask")
def ask(body: Ask) -> dict:
    res = agent().ask(body.question)
    return {k: res[k] for k in ("answer", "citations", "refused", "refusal_reason", "tool_calls", "seconds")}


@app.post("/policy")
def policy(body: Ask) -> dict:
    """Guard only, no model call: tells a caller whether a question would be refused."""
    return {"refusal_reason": policy_check(body.question)}
