"""
Unit tests for 2D Embedding Space Projection and HNSW Query Traversal Tracing.
"""

import numpy as np
from app.api import get_ivf_clusters, state
from vectordb.visualization.projector import EmbeddingProjector
from vectordb.core.hnsw_index import HNSWIndex
from vectordb.core.collection import Collection
from vectordb.core.storage import StorageEngine
from vectordb.evaluation.benchmark import VectorIndexBenchmark


def test_embedding_projector_pca():
    projector = EmbeddingProjector()
    dim = 64
    rng = np.random.default_rng(42)

    # Create 3 distinct synthetic clusters
    cluster1 = rng.normal(loc=2.0, scale=0.3, size=(10, dim)).astype(np.float32)
    cluster2 = rng.normal(loc=-2.0, scale=0.3, size=(10, dim)).astype(np.float32)
    cluster3 = rng.normal(loc=0.0, scale=0.3, size=(10, dim)).astype(np.float32)
    vectors = np.vstack([cluster1, cluster2, cluster3])

    ids = [f"doc_{i}" for i in range(30)]
    metadata = [
        {"source": "Paper A" if i < 10 else ("Paper B" if i < 20 else "Paper C"), "title": f"Doc {i}"}
        for i in range(30)
    ]

    res = projector.fit_transform(vectors, ids, metadata)

    assert "points" in res
    assert len(res["points"]) == 30
    assert "clusters" in res
    assert len(res["clusters"]) == 3
    assert "explained_variance" in res
    assert len(res["explained_variance"]) == 2
    assert res["total_points"] == 30
    assert res["projection"] == "pca"

    # Test query projection
    query_vec = rng.normal(loc=2.0, scale=0.3, size=(dim,)).astype(np.float32)
    qx, qy = projector.project_query(query_vec)
    assert isinstance(qx, float)
    assert isinstance(qy, float)


def test_projection_labels_svd_fallback(monkeypatch):
    def no_convergence(*args, **kwargs):
        raise np.linalg.LinAlgError("did not converge")

    monkeypatch.setattr(np.linalg, "svd", no_convergence)
    projector = EmbeddingProjector()
    result = projector.fit_transform(np.identity(4), list("abcd"), [{} for _ in range(4)])
    assert result["projection"] == "random_orthogonal"
    assert result["explained_variance"] == [0.0, 0.0]


def test_ivf_projection_counts_only_active_vectors(tmp_path, monkeypatch):
    collection = Collection("projection", dim=4, index_type="ivf", ivf_nlist=2,
                            storage_engine=StorageEngine(tmp_path))
    collection.insert_batch(list("abcd"), np.identity(4, dtype=np.float32))
    collection.delete("b")
    monkeypatch.setattr(state, "collection", collection)
    result = get_ivf_clusters()

    assert result["status"] == "ready"
    assert result["vector_count"] == len(result["points"]) == 3
    assert sum(cluster["size"] for cluster in result["clusters"]) == 3
    assert {point["cluster"] for point in result["points"]} <= {cluster["id"] for cluster in result["clusters"]}


def test_benchmark_reports_measured_search_and_build_times():
    results = VectorIndexBenchmark(dim=12, num_vectors=32, num_queries=5).run_benchmark(k=3)["results"]
    for key, row in results.items():
        if key.startswith("custom_"):
            assert 0 <= row["p50_ms"] <= row["p95_ms"] <= row["p99_ms"]
            assert row["build_ms"] >= 0
    assert results["custom_ivf_nprobe_1"]["build_ms"] == results["custom_ivf_nprobe_8"]["build_ms"]
    assert results["custom_hnsw_ef_16"]["build_ms"] == results["custom_hnsw_ef_64"]["build_ms"]
    assert results["custom_flat"]["recall@3"] == 1.0


def test_hnsw_search_with_trace():
    dim = 32
    hnsw = HNSWIndex(dim=dim, M=8, ef_construction=32, ef_search=16, metric="cosine", seed=42)
    rng = np.random.default_rng(42)

    # Insert 25 vectors
    for i in range(25):
        vec = rng.standard_normal(dim).astype(np.float32)
        hnsw.add(f"chunk_{i}", vec, {"title": f"Paper {i}", "source": f"paper_{i % 3}.pdf"})

    q = rng.standard_normal(dim).astype(np.float32)
    trace = hnsw.search_with_trace(q, k=3)

    assert "steps" in trace
    assert len(trace["steps"]) > 0
    assert "results" in trace
    assert len(trace["results"]) <= 3
    assert trace["total_hops"] == len(trace["steps"])
    assert trace["enter_node"] is not None

    # First step must be entry point
    assert trace["steps"][0]["type"] == "entry"
    assert trace["steps"][0]["layer"] == hnsw.max_level


def test_collection_query_with_trace():
    dim = 32
    coll = Collection(name="trace_test", dim=dim, index_type="hnsw")
    rng = np.random.default_rng(123)

    ids = [f"item_{i}" for i in range(15)]
    vecs = rng.standard_normal((15, dim)).astype(np.float32)
    metas = [{"source": "Test", "title": f"Doc {i}"} for i in range(15)]

    coll.insert_batch(ids, vecs, metas)
    q = rng.standard_normal(dim).astype(np.float32)

    res = coll.query_with_trace(q, k=4)
    assert "steps" in res
    assert len(res["steps"]) > 0
    assert len(res["results"]) == 4
