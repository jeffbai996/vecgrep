"""`vecgrep rerank-serve`: the cross-encoder as a small HTTP service.

Runs on a machine with a spare GPU so a vecgrep server elsewhere can rerank
without holding the model in its own memory (VECGREP_RERANK_URL there). One
model per process, loaded before the port opens, so a client never waits on a
cold load. Scores are raw logits in request order; the client maps them and
keeps its own score cache.
"""
from __future__ import annotations

import hmac
import math
import os
import threading
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, StringConstraints

from . import rerank

# A request is one search's candidate pool; the client caps it at
# VECGREP_RERANK_POOL_MAX (50 by default).
MAX_TEXTS = 256
MAX_QUERY_CHARS = 4096
MAX_TEXT_CHARS = 65536


class RerankRequest(BaseModel):
    model: str = Field(max_length=256)
    query: str = Field(max_length=MAX_QUERY_CHARS)
    texts: list[Annotated[str, StringConstraints(max_length=MAX_TEXT_CHARS)]] = Field(max_length=MAX_TEXTS)


def create_app(model_name: str) -> FastAPI:
    token = os.environ.get("VECGREP_RERANK_TOKEN", "").strip()
    queue_timeout = float(os.environ.get("VECGREP_RERANK_QUEUE_WAIT_S", str(rerank.RERANK_QUEUE_WAIT_S)))
    # One forward pass at a time: concurrent predict() calls on one model
    # contend for the same GPU memory and gain nothing.
    gpu = threading.Lock()
    state: dict[str, object] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["model"] = rerank._load(model_name)
        yield

    app = FastAPI(title="vecgrep reranker", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict:
        return {"model": model_name, "ready": "model" in state}

    @app.post("/rerank")
    def score(req: RerankRequest, authorization: str | None = Header(default=None)) -> dict:
        if token:
            if not authorization or not authorization.startswith("Bearer "):
                raise HTTPException(status_code=401, detail="bearer token required")
            provided = authorization[len("Bearer ") :].strip()
            if not hmac.compare_digest(provided, token):
                raise HTTPException(status_code=401, detail="bearer token required")
        if req.model != model_name:
            raise HTTPException(status_code=409, detail=f"this server reranks with {model_name}")
        model = state.get("model")
        if model is None:
            raise HTTPException(status_code=503, detail="reranker model not loaded")
        if not gpu.acquire(timeout=queue_timeout):
            raise HTTPException(status_code=503, detail="reranker busy; retry")
        try:
            try:
                scores = rerank._predict_length_grouped(
                    model, req.query, req.texts, batch_size=rerank.RERANK_BATCH)
            finally:
                rerank._release_cuda_cache()
        finally:
            gpu.release()
        parsed = [float(s) for s in scores]
        if len(parsed) != len(req.texts) or not all(math.isfinite(s) for s in parsed):
            raise HTTPException(status_code=502, detail="reranker returned non-finite or invalid scores")
        return {"scores": parsed}

    return app
