"""
Legal Retrieval API - FastAPI Backend
- Load JSON -> NLP preprocess -> Build BM25 index at startup
- POST /search endpoint for querying
"""

import json
import os
from typing import List, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from nlp_processor import VietnameseNLPProcessor
from bm25_engine import WeightedBM25

# ============ Configuration ============
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "legal_decrees.json")
VNCORENLP_PATH = os.environ.get(
    "VNCORENLP_PATH", None
)  # Optional: path to VnCoreNLP.jar

# Scoring weights (title matches are prioritized)
TEXT_WEIGHT = 1.0
TITLE_WEIGHT = 2.0

# ============ Global instances ============
nlp_processor: Optional[VietnameseNLPProcessor] = None
bm25_engine: Optional[WeightedBM25] = None


# ============ Request/Response Models ============
class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


class SearchResult(BaseModel):
    rank: int
    final_score: float
    text_score: float
    title_score: float
    doc_name: str
    short_name: str
    chapter: str
    article_id: str
    article_title: str
    page_content: str
    effective_date: str
    status: str


class SearchResponse(BaseModel):
    query: str
    tokenized_query: List[str]
    total_results: int
    results: List[SearchResult]


# ============ Startup Logic ============
def load_and_index_data():
    """Load legal documents and build BM25 index."""
    global nlp_processor, bm25_engine

    print("=" * 50)
    print("Starting Legal Retrieval System...")
    print("=" * 50)

    # 1. Initialize NLP processor
    print("\n[1/4] Initializing NLP processor...")
    nlp_processor = VietnameseNLPProcessor(vncorenlp_path=VNCORENLP_PATH)

    # 2. Load JSON data
    print(f"\n[2/4] Loading data from {DATA_PATH}...")
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Data file not found: {DATA_PATH}")

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        documents = json.load(f)

    print(f"  Loaded {len(documents)} documents (articles)")

    # 3. Tokenize all documents
    print("\n[3/4] Tokenizing documents...")
    text_tokens_all = []
    title_tokens_all = []

    for i, doc in enumerate(documents):
        if i > 0 and i % 100 == 0:
            print(f"  Processed {i}/{len(documents)} documents...")

        # Tokenize page_content (do NOT remove stopwords yet)
        text_tokens = nlp_processor.tokenize(doc.get("page_content", ""))
        text_tokens_all.append(text_tokens)

        # Tokenize article_title
        metadata = doc.get("metadata", {})
        title = metadata.get("article_title", "")
        title_tokens = nlp_processor.tokenize(title)
        title_tokens_all.append(title_tokens)

    print(f"  Tokenization complete!")

    # 4. Build BM25 index (NO stopword filtering - let BM25 IDF handle it)
    print("\n[4/4] Building BM25 index (no stopword filtering)...")

    # Build BM25 index with raw tokens
    bm25_engine = WeightedBM25(k1=1.5, b=0.75)
    bm25_engine.fit(documents, text_tokens_all, title_tokens_all)

    print("\n" + "=" * 50)
    print("Legal Retrieval System ready!")
    print("=" * 50)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: load data on startup"""
    load_and_index_data()
    yield
    # Cleanup on shutdown
    if nlp_processor:
        nlp_processor.close()


# ============ FastAPI Application ============
app = FastAPI(
    title="Legal Retrieval API",
    description="Vietnamese Legal Text Retrieval using BM25",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware for Streamlit frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============ Endpoints ============
@app.get("/")
async def root():
    return {"message": "Legal Retrieval API", "status": "ready"}


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "nlp_ready": nlp_processor is not None,
        "bm25_ready": bm25_engine is not None,
        "total_documents": bm25_engine.n_docs if bm25_engine else 0,
    }


@app.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """
    Search for relevant legal articles.

    Args:
        query: Search query in Vietnamese
        top_k: Number of results to return (default: 5)

    Returns:
        Top matching legal articles with BM25 scores
    """
    if not bm25_engine or not nlp_processor:
        raise HTTPException(status_code=503, detail="System not initialized")

    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    # Tokenize query (NO stopword removal - consistent with indexing)
    query_tokens = nlp_processor.tokenize(request.query)

    if not query_tokens:
        return SearchResponse(
            query=request.query, tokenized_query=[], total_results=0, results=[]
        )

    # Search
    raw_results = bm25_engine.search(
        query_tokens,
        top_k=request.top_k,
        text_weight=TEXT_WEIGHT,
        title_weight=TITLE_WEIGHT,
    )

    # Format results
    results = []
    for rank, (idx, final_score, text_score, title_score, doc) in enumerate(
        raw_results, 1
    ):
        metadata = doc.get("metadata", {})
        results.append(
            SearchResult(
                rank=rank,
                final_score=round(final_score, 4),
                text_score=round(text_score, 4),
                title_score=round(title_score, 4),
                doc_name=metadata.get("doc_name", ""),
                short_name=metadata.get("short_name", ""),
                chapter=metadata.get("chapter", ""),
                article_id=metadata.get("article_id", ""),
                article_title=metadata.get("article_title", ""),
                page_content=doc.get("page_content", ""),
                effective_date=metadata.get("effective_date", ""),
                status=metadata.get("status", ""),
            )
        )

    return SearchResponse(
        query=request.query,
        tokenized_query=query_tokens,
        total_results=len(results),
        results=results,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
