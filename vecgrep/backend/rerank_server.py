"""`vecgrep rerank-serve`: the cross-encoder as a small HTTP service.

Runs on a machine with a spare GPU so a vecgrep server elsewhere can rerank
without holding the model in its own memory (VECGREP_RERANK_URL there). One
model per process, loaded before the port opens, so a client never waits on a
cold load. Scores are raw logits in request order; the client maps them and
keeps its own score cache.
"""
from __future__ import annotations

import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from . import rerank

# A request is one search's candidate pool; the client caps it at
# VECGREP_RERANK_POOL_MAX (50 by default).
MAX_TEXTS = 256


class RerankRequest(BaseModel):
    model: str
    query: str
    texts: list[str] = Field(max_length=MAX_TEXTS)


def create_app(model_name: str) -> FastAPI:
    token = os.environ.get("VECGREP_RERANK_TOKEN", "")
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
    def health() -> dict:
        return {"model": model_name, "ready": "model" in state}

    @app.post("/rerank")
    def score(req: RerankRequest, authorization: str | None = Header(default=None)) -> dict:
        if token and authorization != f"Bearer {token}":
            raise HTTPException(status_code=401, detail="bearer token required")
        if req.model != model_name:
            raise HTTPException(status_code=409, detail=f"this server reranks with {model_name}")
        with gpu:
            try:
                scores = rerank._predict_length_grouped(
                    state["model"], req.query, req.texts, batch_size=rerank.RERANK_BATCH)
            finally:
                rerank._release_cuda_cache()
        return {"scores": scores}

    return app
