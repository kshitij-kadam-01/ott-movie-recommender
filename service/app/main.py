"""FastAPI service. Run:  uvicorn app.main:app --host 0.0.0.0 --port 8000   (docs at /docs)"""
import os, time
from collections import OrderedDict
from typing import List, Literal
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from .recommender import Recommender, FESTIVALS

ART = os.environ.get("ARTIFACTS", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts"))
rec = Recommender(ART)
app = FastAPI(title="OTT Movie Recommender API", version="1.0",
              description="Two-stage recommendations: FAISS retrieval → exact EASE re-scoring → time/festival context → love-score badge.")

CACHE, CACHE_MAX, STATS = OrderedDict(), 5000, {"requests": 0, "cache_hits": 0}


class RecRequest(BaseModel):
    movie_ids: List[int] = Field(..., min_length=1, max_length=50, examples=[[356, 318, 296, 593, 2571]])
    hour: int = Field(21, ge=0, le=23)
    festival: str = Field("None", examples=list(FESTIVALS))
    k: int = Field(12, ge=1, le=50)
    mode: Literal["faiss", "exact"] = "faiss"


@app.get("/health")
def health():
    return {"status": "ok", "movies": rec.N, "index": type(rec.index).__name__, **STATS}


@app.get("/movies/search")
def search(q: str = Query(..., min_length=2), limit: int = Query(10, ge=1, le=50)):
    return rec.search(q, limit)


@app.get("/movies/{movie_id}/similar")
def similar(movie_id: int, k: int = Query(10, ge=1, le=50)):
    if movie_id not in rec.id2idx: raise HTTPException(404, "unknown movie_id")
    return rec.similar(movie_id, k)


@app.post("/recommend")
def recommend(req: RecRequest):
    if req.festival not in FESTIVALS: raise HTTPException(422, f"festival must be one of {list(FESTIVALS)}")
    STATS["requests"] += 1
    key = (tuple(sorted(req.movie_ids)), req.hour, req.festival, req.k, req.mode)
    if key in CACHE:
        STATS["cache_hits"] += 1; CACHE.move_to_end(key)
        return {**CACHE[key], "cached": True}
    try:
        out = rec.recommend(req.movie_ids, req.hour, req.festival, req.k, mode=req.mode)
    except ValueError as e:
        raise HTTPException(422, str(e))
    CACHE[key] = out
    if len(CACHE) > CACHE_MAX: CACHE.popitem(last=False)
    return {**out, "cached": False}
