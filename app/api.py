"""
FastAPI Backend Server for Mini Vector Database and RAG Layer.
Exposes REST endpoints for indexing, chunking, hybrid search, reranking, RAG, quantization, and benchmarks.
"""

import os
import time
import hashlib
import logging
import tempfile
from threading import RLock
from typing import List, Dict, Any, Optional, Literal
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator
import numpy as np

from vectordb.core.collection import Collection, InvalidMetadataFilter, compile_metadata_filter
from vectordb.core.ivf_index import IVFIndex
from vectordb.core.storage import StorageEngine
from vectordb.embeddings.embedder import Embedder
from vectordb.ingestion.loader import DocumentLoader, Document
from vectordb.ingestion.chunker import (
    FixedSizeChunker,
    SentenceBoundaryChunker,
    SemanticChunker,
    compare_chunking_strategies,
)
from vectordb.retrieval.bm25 import BM25Index
from vectordb.retrieval.hybrid import HybridRetriever
from vectordb.retrieval.reranker import CrossEncoderReranker
from vectordb.rag.cache import LRUQueryCache
from vectordb.rag.generator import RAGGenerator
from vectordb.evaluation.metrics import evaluate_retrieval_system
from vectordb.evaluation.dataset import PAPERS_CORPUS, EVALUATION_QA_PAIRS
from vectordb.evaluation.benchmark import VectorIndexBenchmark
from vectordb.visualization.projector import EmbeddingProjector
from app.workspace import WorkspaceError
from app.workspace_api import get_workspace, router as workspace_router, workspace_error
from app.workspace_directory import get_workspace_directory, workspaces_only


app = FastAPI(
    title="Mini Vector Database & RAG Core API",
    description="Educational vector search and RAG prototype with custom HNSW, IVF, BM25, RRF, and reranking components.",
    version="1.0.0",
)
app.include_router(workspace_router)
app.add_exception_handler(WorkspaceError, workspace_error)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.environ.get(
            "CORS_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000"
        ).split(",")
        if origin.strip()
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.exception_handler(InvalidMetadataFilter)
async def invalid_filter_response(request, exc):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.middleware("http")
async def rag_error_response(request: Request, call_next):
    if request.url.path.startswith("/api/workspace/"):
        try:
            response = await call_next(request)
        except Exception:
            logging.getLogger(__name__).exception("Workspace request failed")
            response = JSONResponse(status_code=500, content={"detail": "The workspace request failed."})
        response.headers["Cache-Control"] = "no-store"
        return response
    if workspaces_only() and (
        request.url.path.startswith(("/api/", "/research/")) or request.url.path == "/research"
    ):
        return JSONResponse(status_code=404, content={"detail": "Route unavailable."})
    if request.url.path != "/api/rag/ask":
        return await call_next(request)
    try:
        return await call_next(request)
    except Exception:
        logging.getLogger(__name__).exception("RAG request failed")
        return JSONResponse(status_code=500, content={"detail": "Could not generate an answer."})


# Global State Container
class SystemState:
    def __init__(self):
        self.writer_lock = RLock()
        self.storage = StorageEngine(base_dir="./data/collections")
        self.embedder = Embedder()
        self.collection = Collection(
            name="ai_research_kb",
            dim=self.embedder.dim,
            index_type="hnsw",
            metric="cosine",
            storage_engine=self.storage,
            hnsw_m=16,
            hnsw_ef_construction=64,
            hnsw_ef_search=32,
        )
        self.bm25 = BM25Index()
        self.hybrid_retriever = HybridRetriever(self.collection, self.bm25, self.embedder)
        self.reranker = CrossEncoderReranker()
        self.cache = LRUQueryCache(capacity=500)
        self.rag_generator = RAGGenerator()
        self.projector = EmbeddingProjector()

state = SystemState()


def rebuild_bm25_index() -> None:
    """Rebuild the sparse index from the active collection snapshot."""
    state.bm25 = BM25Index()
    active = [
        (doc_id, metadata)
        for doc_id, metadata, deleted in zip(
            state.collection.index.ids,
            state.collection.index.metadata,
            state.collection.index.is_deleted,
        )
        if not deleted
    ]
    state.bm25.add_documents(
        [doc_id for doc_id, _ in active],
        [metadata.get("text", "") for _, metadata in active],
        [metadata for _, metadata in active],
    )
    state.hybrid_retriever.bm25 = state.bm25


# Request / Response Schemas
class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    k: int = Field(default=5, ge=1, le=100)
    index_type: Optional[Literal["flat", "ivf", "hnsw"]] = None
    filter: Optional[Dict[str, Any]] = None
    ef_search: Optional[int] = Field(default=32, ge=1, le=1000)
    nprobe: Optional[int] = Field(default=4, ge=1, le=1000)


class HybridSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    k: int = Field(default=5, ge=1, le=100)
    fusion_method: Literal["rrf", "convex"] = "rrf"
    alpha: float = Field(default=0.65, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    filter: Optional[Dict[str, Any]] = None
    trace: bool = False


class RerankRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    k: int = Field(default=5, ge=1, le=100)
    initial_k: int = Field(default=15, ge=1, le=200)
    fusion_method: Literal["rrf", "convex"] = "rrf"
    alpha: float = Field(default=0.65, ge=0.0, le=1.0)
    filter: Optional[Dict[str, Any]] = None
    rrf_k: Optional[int] = Field(default=None, ge=1, le=1000)
    trace: bool = False


class RAGRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=50)
    use_reranker: bool = True
    use_hybrid: bool = True
    provider: Optional[Literal["auto", "gemini", "openai", "ollama", "smart_extractive"]] = "auto"
    filter: Optional[Dict[str, Any]] = None
    min_score: float = Field(default=0.05, ge=0.0, le=1.0)


class TextIngestRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2_000_000)
    source_name: str = "custom_document"
    chunking_strategy: Literal["fixed", "sentence", "semantic"] = "semantic"
    chunk_size: int = Field(default=500, ge=50, le=10_000)
    chunk_overlap: int = Field(default=80, ge=0, le=9_999)
    metadata: Optional[Dict[str, Any]] = None

    @model_validator(mode="after")
    def validate_chunk_overlap(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class ChunkCompareRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500_000)


class QuantizationRequest(BaseModel):
    type: Literal["int8_scalar", "product_quantization"] = "int8_scalar"
    num_subvectors: int = Field(default=8, ge=1, le=384)
    include_preview: bool = False


class SwitchIndexRequest(BaseModel):
    index_type: Literal["flat", "ivf", "hnsw"]


class ProjectQueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    k: int = Field(default=5, ge=1, le=100)


class HNSWTraceRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    k: int = Field(default=5, ge=1, le=100)
    ef_search: Optional[int] = Field(default=32, ge=1, le=1000)


def seed_knowledge_base(force: bool = False):
    if len(state.collection) > 0 and not force:
        return {"status": "already_seeded", "count": len(state.collection)}

    collection = state.collection
    if force:
        collection = Collection(
            name="ai_research_kb",
            dim=state.embedder.dim,
            index_type="hnsw",
            metric="cosine",
            storage_engine=state.storage,
        )

    chunker = SentenceBoundaryChunker(max_chunk_size=300, sentence_overlap=1)

    all_chunks = []
    for paper in PAPERS_CORPUS:
        doc = Document(content=paper["content"], metadata=paper)
        chunks = chunker.split_document(doc)
        all_chunks.extend(chunks)

    chunk_texts = [c.text for c in all_chunks]
    chunk_ids = [c.chunk_id for c in all_chunks]
    chunk_metas = [c.to_dict() for c in all_chunks]

    embeddings = state.embedder.embed_texts(chunk_texts)
    with state.writer_lock:
        collection.index.add_batch(chunk_ids, embeddings, chunk_metas)
        collection.save()
        state.collection = collection
        state.hybrid_retriever.collection = collection
        rebuild_bm25_index()
        state.cache.clear()

    return {"status": "seeded", "chunks_indexed": len(all_chunks), "documents": len(PAPERS_CORPUS)}


@app.on_event("startup")
def startup_event():
    try:
        get_workspace().resume()
        get_workspace_directory().resume()
        if workspaces_only():
            return
        restored = Collection.load("ai_research_kb", storage_engine=state.storage)
        if restored is not None:
            state.collection = restored
            state.hybrid_retriever.collection = restored
            rebuild_bm25_index()
        else:
            seed_knowledge_base(force=False)
        print(f"[VectorDB] Startup complete. Indexed {len(state.collection)} chunks.")
    except Exception as e:
        print(f"[VectorDB] Startup failed: {e}")
        raise


@app.get("/api/status")
def get_system_status():
    """Return runtime system status, index statistics, and cache metrics."""
    return {
        "status": "online",
        "collection": state.collection.get_stats(),
        "cache": state.cache.get_stats(),
        "embedder_dim": state.embedder.dim,
        "active_index": state.collection.index_type,
    }


@app.post("/api/collection/seed")
def seed_corpus_endpoint():
    """Seed or re-seed the built-in AI research knowledge base with a fresh graph."""
    return seed_knowledge_base(force=True)


@app.post("/api/collection/switch-index")
def switch_index(req: SwitchIndexRequest):
    """Dynamically switch index between Flat, IVF, and HNSW."""
    # Rebuild new index with current vectors
    with state.writer_lock:
        old = state.collection
        ids, vectors, metadata = old.active_rows()
        new_coll = Collection(
            name=old.name,
            dim=old.dim,
            index_type=req.index_type,
            metric=old.metric,
            storage_engine=state.storage,
        )
        if ids:
            new_coll.index.add_batch(ids, vectors, metadata)
        new_coll.save()
        state.collection = new_coll
        state.hybrid_retriever.collection = new_coll
        state.cache.clear()

    return {
        "status": "success",
        "switched_to": req.index_type,
        "count": len(state.collection),
    }


@app.post("/api/chunking/compare")
def compare_chunking(req: ChunkCompareRequest):
    """Compare Fixed, Sentence, and Semantic chunking on user text."""
    return compare_chunking_strategies(req.text, embed_fn=state.embedder.embed_texts)


@app.post("/api/documents/ingest")
def ingest_text(req: TextIngestRequest):
    """Ingest, chunk, and index arbitrary raw text."""
    t0 = time.perf_counter()
    doc = Document(content=req.text, metadata=req.metadata or {"source": req.source_name})

    if req.chunking_strategy == "fixed":
        chunker = FixedSizeChunker(chunk_size=req.chunk_size, chunk_overlap=req.chunk_overlap)
    elif req.chunking_strategy == "sentence":
        chunker = SentenceBoundaryChunker(max_chunk_size=req.chunk_size)
    else:
        chunker = SemanticChunker(embed_fn=state.embedder.embed_texts, max_chunk_size=req.chunk_size)

    chunks = chunker.split_document(doc)
    if not chunks:
        raise HTTPException(status_code=400, detail="Document produced 0 chunks.")

    chunk_texts = [c.text for c in chunks]
    id_material = f"{req.source_name}:{req.chunking_strategy}:{req.chunk_size}:{req.chunk_overlap}:".encode("utf-8") + req.text.encode("utf-8")
    content_hash = hashlib.sha256(id_material).hexdigest()[:16]
    chunk_ids = [f"text_{content_hash}_{i}" for i in range(len(chunks))]
    chunk_metas = [
        {**chunk.to_dict(), "chunk_id": chunk_id}
        for chunk, chunk_id in zip(chunks, chunk_ids)
    ]

    embeddings = state.embedder.embed_texts(chunk_texts)
    with state.writer_lock:
        state.collection.insert_batch(chunk_ids, embeddings, chunk_metas)
        rebuild_bm25_index()
        state.collection.save()
        state.cache.clear()

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "status": "success",
        "chunks_indexed": len(chunks),
        "strategy": req.chunking_strategy,
        "latency_ms": elapsed_ms,
        "chunks": [c.to_dict() for c in chunks],
    }


@app.post("/api/documents/upload")
async def upload_file(
    file: UploadFile = File(...),
    chunking_strategy: Literal["fixed", "sentence", "semantic"] = Form("semantic"),
    chunk_size: int = Form(500, ge=50, le=10_000),
):
    """Upload and index PDF, Markdown, or Text files."""
    filename = os.path.basename(file.filename or "upload.txt")
    suffix = os.path.splitext(filename)[1].lower()
    if suffix not in {".pdf", ".md", ".markdown", ".txt", ".py", ".html", ".htm"}:
        raise HTTPException(status_code=415, detail="Unsupported file type.")
    max_upload_bytes = 10 * 1024 * 1024
    contents = await file.read(max_upload_bytes + 1)
    if len(contents) > max_upload_bytes:
        raise HTTPException(status_code=413, detail="Upload exceeds the 10 MB limit.")
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(contents)
        tmp_path = tmp.name

    try:
        docs = DocumentLoader.load_file(tmp_path)
        if not docs:
            raise HTTPException(status_code=400, detail="Could not extract text from file.")

        # Update source metadata
        for d in docs:
            d.metadata["source"] = filename

        if chunking_strategy == "fixed":
            chunker = FixedSizeChunker(chunk_size=chunk_size)
        elif chunking_strategy == "sentence":
            chunker = SentenceBoundaryChunker(max_chunk_size=chunk_size)
        else:
            chunker = SemanticChunker(embed_fn=state.embedder.embed_texts, max_chunk_size=chunk_size)

        all_chunks = []
        for d in docs:
            all_chunks.extend(chunker.split_document(d))

        chunk_texts = [c.text for c in all_chunks]
        id_material = f"{filename}:{chunking_strategy}:{chunk_size}:".encode("utf-8") + contents
        content_hash = hashlib.sha256(id_material).hexdigest()[:16]
        chunk_ids = [f"upload_{content_hash}_{i}" for i in range(len(all_chunks))]
        chunk_metas = [
            {**chunk.to_dict(), "chunk_id": chunk_id}
            for chunk, chunk_id in zip(all_chunks, chunk_ids)
        ]

        embeddings = state.embedder.embed_texts(chunk_texts)
        with state.writer_lock:
            state.collection.insert_batch(chunk_ids, embeddings, chunk_metas)
            rebuild_bm25_index()
            state.collection.save()
            state.cache.clear()

        return {
            "status": "success",
            "filename": filename,
            "pages_or_sections": len(docs),
            "chunks_created": len(all_chunks),
            "strategy": chunking_strategy,
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/api/search/dense")
def search_dense(req: QueryRequest):
    """Dense vector search using currently active index (Flat / IVF / HNSW)."""
    t0 = time.perf_counter()
    embed_start = time.perf_counter()
    q_vec = state.embedder.embed_query(req.query)
    embed_latency = (time.perf_counter() - embed_start) * 1000

    search_start = time.perf_counter()
    results = state.collection.query(
        q_vec,
        k=req.k,
        filter=req.filter,
        ef_search=req.ef_search,
        nprobe=req.nprobe,
    )
    search_latency = (time.perf_counter() - search_start) * 1000
    total_latency = (time.perf_counter() - t0) * 1000

    return {
        "query": req.query,
        "results": results,
        "index_type": state.collection.index_type,
        "timing": {
            "embedding_ms": round(embed_latency, 2),
            "search_ms": round(search_latency, 2),
            "total_ms": round(total_latency, 2),
        },
    }


@app.post("/api/search/bm25")
def search_bm25(req: QueryRequest):
    """Pure BM25 keyword search."""
    t0 = time.perf_counter()
    results = state.bm25.search(req.query, k=req.k, filter_fn=compile_metadata_filter(req.filter))
    search_latency = (time.perf_counter() - t0) * 1000

    return {
        "query": req.query,
        "results": results,
        "timing": {"search_ms": round(search_latency, 2)},
    }


@app.post("/api/search/hybrid")
def search_hybrid(req: HybridSearchRequest):
    """Hybrid search combining Dense (HNSW/IVF) and Sparse (BM25) with RRF / Convex fusion."""
    t0 = time.perf_counter()
    pipeline = {} if req.trace else None
    results = state.hybrid_retriever.search(
        query=req.query,
        k=req.k,
        fusion_method=req.fusion_method,
        alpha=req.alpha,
        rrf_k=req.rrf_k,
        filter=req.filter,
        **({"pipeline": pipeline} if req.trace else {}),
    )
    total_latency = (time.perf_counter() - t0) * 1000

    return {
        "query": req.query,
        "results": results,
        "fusion_method": req.fusion_method,
        "timing": {"total_ms": round(total_latency, 2)},
        **({"pipeline": pipeline} if req.trace else {}),
    }


@app.post("/api/search/rerank")
def search_rerank(req: RerankRequest):
    """Hybrid search followed by Cross-Encoder neural reranking."""
    t0 = time.perf_counter()
    pipeline = {} if req.trace else None
    # 1. First stage: hybrid search
    t_hybrid_0 = time.perf_counter()
    candidates = state.hybrid_retriever.search(
        query=req.query,
        k=req.initial_k,
        fusion_method=req.fusion_method,
        alpha=req.alpha,
        filter=req.filter,
        **({"rrf_k": req.rrf_k} if req.rrf_k is not None else {}),
        **({"pipeline": pipeline} if req.trace else {}),
    )
    hybrid_time = (time.perf_counter() - t_hybrid_0) * 1000

    # 2. Second stage: cross-encoder rerank
    t_rerank_0 = time.perf_counter()
    rerank_stage = {} if req.trace else None
    reranked = state.reranker.rerank(
        req.query, candidates, top_k=req.k,
        **({"trace": rerank_stage} if req.trace else {}),
    )
    rerank_time = (time.perf_counter() - t_rerank_0) * 1000
    total_latency = (time.perf_counter() - t0) * 1000

    if pipeline is not None:
        pipeline["rerank"] = {
            **rerank_stage,
            "ms": round(rerank_time, 3),
            "inputs": len(candidates),
            "count": len(reranked),
        }
    return {
        "query": req.query,
        "results": reranked,
        "timing": {
            "hybrid_retrieval_ms": round(hybrid_time, 2),
            "cross_encoder_ms": round(rerank_time, 2),
            "total_ms": round(total_latency, 2),
        },
        **({"pipeline": pipeline} if req.trace else {}),
    }


@app.post("/api/rag/ask")
def rag_ask(req: RAGRequest):
    """
    End-to-End RAG query with retrieval, optional reranking, generation, and chunk citations.
    """
    t_start = time.perf_counter()
    cache_key = {
        "query": req.query.strip().casefold(),
        "top_k": req.top_k,
        "use_reranker": req.use_reranker,
        "use_hybrid": req.use_hybrid,
        "provider": req.provider,
        "filter": req.filter,
        "min_score": req.min_score,
    }
    cached = state.cache.get(cache_key)

    if cached:
        cached_resp = dict(cached)
        cached_resp["cache_hit"] = True
        cached_resp["total_latency_ms"] = round((time.perf_counter() - t_start) * 1000, 2)
        state.cache.record_hit_savings(cached.get("total_latency_ms", 50.0))
        return cached_resp

    # 1. Retrieval
    t_ret_0 = time.perf_counter()
    if req.use_hybrid:
        candidates = state.hybrid_retriever.search(
            query=req.query,
            k=max(req.top_k * 2, 10),
            filter=req.filter,
        )
    else:
        q_vec = state.embedder.embed_query(req.query)
        candidates = state.collection.query(q_vec, k=req.top_k, filter=req.filter)
    retrieval_ms = (time.perf_counter() - t_ret_0) * 1000

    # 2. Rerank
    t_rerank_0 = time.perf_counter()
    if req.use_reranker and candidates:
        final_context = state.reranker.rerank(
            req.query, candidates, top_k=req.top_k, min_score=req.min_score
        )
    else:
        if req.use_hybrid:
            final_context = candidates[:req.top_k]
        else:
            final_context = [
                c for c in candidates[:req.top_k]
                if c.get("score", 1.0) >= req.min_score
            ]
    rerank_ms = (time.perf_counter() - t_rerank_0) * 1000

    # 3. Generation & Grounding
    t_gen_0 = time.perf_counter()
    gen_result = state.rag_generator.generate_answer(
        query=req.query, context_chunks=final_context, provider=req.provider
    )
    gen_ms = (time.perf_counter() - t_gen_0) * 1000
    total_ms = (time.perf_counter() - t_start) * 1000

    response_payload = {
        "query": req.query,
        "answer": gen_result["answer"],
        "citations": gen_result["citations"],
        "engine": gen_result["engine"],
        "quality_metrics": gen_result["metrics"],
        "context_chunks": final_context,
        "cache_hit": False,
        "latency_breakdown": {
            "retrieval_ms": round(retrieval_ms, 2),
            "rerank_ms": round(rerank_ms, 2),
            "generation_ms": round(gen_ms, 2),
            "total_ms": round(total_ms, 2),
        },
        "total_latency_ms": round(total_ms, 2),
    }

    state.cache.put(cache_key, response_payload, estimated_computation_ms=total_ms)
    return response_payload


@app.post("/api/quantization/run")
def run_quantization(req: QuantizationRequest):
    """Run live Scalar or Product Quantization and return compression & reconstruction stats."""
    if req.type == "int8_scalar":
        return state.collection.quantize_scalar()
    if state.embedder.dim % req.num_subvectors != 0:
        raise HTTPException(
            status_code=422,
            detail="num_subvectors must divide the embedding dimension evenly.",
        )
    return state.collection.quantize_product(
        num_subvectors=req.num_subvectors, include_preview=req.include_preview
    )


@app.post("/api/benchmark/run")
def run_benchmarks():
    """Run full Speed vs. Recall benchmark comparing Flat, IVF, HNSW, and FAISS."""
    benchmark = VectorIndexBenchmark(dim=state.embedder.dim, num_vectors=1000, num_queries=50)
    return benchmark.run_benchmark(k=10)


@app.post("/api/evaluate/run")
def run_evaluation():
    """Evaluate Retrieval System (Recall@K, MRR, NDCG) on benchmark dataset."""
    query_eval_results = []

    for item in EVALUATION_QA_PAIRS:
        question = item["question"]
        gt_ids = set(item["ground_truth_doc_ids"])

        # Hybrid search
        results = state.hybrid_retriever.search(question, k=10)
        retrieved_source_ids = [
            r["metadata"].get("metadata", {}).get("id")
            or r["metadata"].get("id")
            or r["id"]
            for r in results
        ]

        query_eval_results.append({
            "retrieved_ids": retrieved_source_ids,
            "ground_truth_ids": list(gt_ids),
        })

    summary = evaluate_retrieval_system(query_eval_results, k_values=[1, 3, 5, 10])
    return {
        "summary_metrics": summary,
        "num_test_queries": len(EVALUATION_QA_PAIRS),
        "corpus_tested": "AI & Vector Search Seminal Papers",
    }


@app.get("/api/hnsw/graph")
def get_hnsw_topology():
    """Return HNSW graph topology for 2D/3D visualization."""
    if isinstance(state.collection.index, Collection) or hasattr(state.collection.index, "get_graph_topology"):
        return state.collection.index.get_graph_topology(max_nodes=40)
    return {"status": "not_hnsw", "active_index": state.collection.index_type}


@app.get("/api/ivf/clusters")
def get_ivf_clusters():
    """Project live IVF clusters and centroids together using two-dimensional PCA."""
    with state.writer_lock:
        index = state.collection.index
        if not isinstance(index, IVFIndex):
            return {"status": "not_ivf", "active_index": state.collection.index_type}
        if not index.is_trained or index.centroids is None:
            return {"status": "untrained"}

        active = np.flatnonzero(~np.asarray(index.is_deleted, dtype=bool))
        if not len(active):
            return {"status": "untrained"}
        assignments = np.asarray(index.cluster_assignments)[active]
        sizes = np.bincount(assignments, minlength=index.nlist)
        offsets = np.linspace(0, len(active) - 1, min(600, len(active)), dtype=int)
        vectors = index.vectors[active[offsets]].copy()
        centroids = index.centroids.copy()
        probes = index.nprobe

    center = vectors.mean(axis=0)
    _, _, components = np.linalg.svd(vectors - center, full_matrices=False)

    def project(points):
        coords = (points - center) @ components[:2].T
        return np.pad(coords, ((0, 0), (0, 2 - coords.shape[1]))).tolist()

    return {
        "status": "ready",
        "vector_count": len(active),
        "nprobe": probes,
        "points": [
            {"x": x, "y": y, "cluster": int(cluster)}
            for (x, y), cluster in zip(project(vectors), assignments[offsets])
        ],
        "clusters": [
            {"id": i, "x": x, "y": y, "size": int(sizes[i])}
            for i, (x, y) in enumerate(project(centroids))
        ],
    }


@app.get("/api/cache/stats")
def get_cache_stats():
    """Return LRU cache analytics."""
    return state.cache.get_stats()


@app.post("/api/cache/clear")
def clear_cache():
    """Clear query cache."""
    state.cache.clear()
    return {"status": "cleared"}


@app.get("/api/visualization/embedding-space")
def get_embedding_space():
    """Compute and return 2D PCA projection of all indexed vector embeddings."""
    idx = state.collection.index
    vecs = idx.vectors
    ids = idx.ids
    metas = idx.metadata
    is_del = idx.is_deleted

    # Filter out soft-deleted items
    active_mask = [not d for d in is_del] if len(is_del) == len(ids) else [True] * len(ids)
    active_vecs = vecs[active_mask] if len(vecs) > 0 and len(active_mask) == len(vecs) else vecs
    active_ids = [i for i, m in zip(ids, active_mask) if m]
    active_metas = [meta for meta, m in zip(metas, active_mask) if m]

    projection = state.projector.fit_transform(active_vecs, active_ids, active_metas)
    return projection


@app.post("/api/visualization/project-query")
def project_query_endpoint(req: ProjectQueryRequest):
    """Project a search query vector onto the established 2D embedding space."""
    q_vec = state.embedder.embed_query(req.query)
    qx, qy = state.projector.project_query(q_vec)
    # Also find top-k nearest neighbors
    results = state.collection.query(q_vec, k=req.k)
    return {
        "query": req.query,
        "query_2d": {"x": qx, "y": qy},
        "top_k": results,
    }


@app.post("/api/hnsw/trace")
def trace_hnsw_search(req: HNSWTraceRequest):
    """Execute search while capturing step-by-step hierarchical traversal path."""
    q_vec = state.embedder.embed_query(req.query)
    trace_data = state.collection.query_with_trace(q_vec, k=req.k, ef_search=req.ef_search)
    return {
        "query": req.query,
        "steps": trace_data.get("steps", []),
        "results": trace_data.get("results", []),
        "total_hops": trace_data.get("total_hops", 0),
        "enter_node": trace_data.get("enter_node"),
    }


# Mount static frontend
frontend_dir = os.path.join(os.path.dirname(__file__), "frontend")
if os.path.exists(frontend_dir):
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
