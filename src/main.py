from fastapi import FastAPI
from pydantic import BaseModel
from contextlib import asynccontextmanager
from sentence_transformers import SentenceTransformer
import joblib
import os
import time
from .cache import ClusterSemanticCache

class AppState:
    cache: ClusterSemanticCache = None

state = AppState()

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading models into memory...")
    encoder = SentenceTransformer('all-MiniLM-L6-v2')
    gmm_model = joblib.load("./models/gmm_model.pkl")
    state.cache = ClusterSemanticCache(encoder=encoder, gmm_model=gmm_model, threshold=0.91)
    print("API is Online and Ready to receive queries.")
    yield

app = FastAPI(title="QuerySense_ai API", lifespan=lifespan)

class QueryRequest(BaseModel):
    query: str

@app.post("/query")
async def process_query(req: QueryRequest):
    start_time = time.time()
    result = state.cache.search_and_cache(req.query)
    end_time = time.time()
    result["processing_time_seconds"] = round(end_time - start_time, 4)
    return result

@app.get("/cache/stats")
async def get_stats():
    hit_rate = 0
    if state.cache.stats["queries_processed"] > 0:
        hit_rate = (state.cache.stats["cache_hits"] / state.cache.stats["queries_processed"]) * 100
    return {
        "queries_processed": state.cache.stats["queries_processed"],
        "cache_hits": state.cache.stats["cache_hits"],
        "hit_rate_percentage": round(hit_rate, 2)
    }

@app.delete("/cache")
async def clear_cache():
    state.cache.clear()
    return {"message": "Cache successfully cleared."}

@app.get("/cache/data")
async def get_cache_data():
    try:
        # 1. Fetch the raw data from ChromaDB
        raw_data = state.cache.cache_db.get(include=["embeddings", "metadatas"])
        
        # 2. Extract arrays explicitly
        embeddings = raw_data.get("embeddings")
        metadatas = raw_data.get("metadatas")
        
        clean_embeddings = []
        
        # 3. Use 'is not None' so NumPy doesn't trigger the truth value crash!
        if embeddings is not None:
            for vector in embeddings:
                clean_embeddings.append([float(num) for num in vector])
                
        # 4. Package it safely
        clean_data = {
            "embeddings": clean_embeddings,
            "metadatas": metadatas if metadatas is not None else []
        }
        
        return {"status": "success", "data": clean_data}
        
    except Exception as e:
        return {"status": "error", "message": str(e)}