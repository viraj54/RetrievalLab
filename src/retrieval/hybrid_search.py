
from src.retrieval.search_index import search_documents
from src.retrieval.bm25_search import search_bm25


def reciprocal_rank_fusion(
    dense_results,
    bm25_results,
    top_k=5,
    rrf_k=60
):
    """
    Combine dense and BM25 rankings using
    Reciprocal Rank Fusion (RRF).
    """

    if top_k <= 0:
        raise ValueError("top_k must be greater than 0.")

    if rrf_k <= 0:
        raise ValueError("rrf_k must be greater than 0.")

    fused_results = {}

    # Process dense retrieval results.
    for rank, result in enumerate(dense_results, start=1):
        chunk_id = result["chunk_id"]

        if chunk_id not in fused_results:
            fused_results[chunk_id] = result.copy()
            fused_results[chunk_id]["rrf_score"] = 0.0
            fused_results[chunk_id]["dense_rank"] = None
            fused_results[chunk_id]["bm25_rank"] = None
            fused_results[chunk_id]["dense_score"] = None
            fused_results[chunk_id]["bm25_score"] = None

        fused_results[chunk_id]["rrf_score"] += (
            1 / (rrf_k + rank)
        )

        fused_results[chunk_id]["dense_rank"] = rank
        fused_results[chunk_id]["dense_score"] = result["score"]

    # Process BM25 retrieval results.
    for rank, result in enumerate(bm25_results, start=1):
        chunk_id = result["chunk_id"]

        if chunk_id not in fused_results:
            fused_results[chunk_id] = result.copy()
            fused_results[chunk_id]["rrf_score"] = 0.0
            fused_results[chunk_id]["dense_rank"] = None
            fused_results[chunk_id]["bm25_rank"] = None
            fused_results[chunk_id]["dense_score"] = None
            fused_results[chunk_id]["bm25_score"] = None

        fused_results[chunk_id]["rrf_score"] += (
            1 / (rrf_k + rank)
        )

        fused_results[chunk_id]["bm25_rank"] = rank
        fused_results[chunk_id]["bm25_score"] = result["score"]

    # Sort by combined RRF score.
    ranked_results = sorted(
        fused_results.values(),
        key=lambda result: result["rrf_score"],
        reverse=True
    )

    for result in ranked_results:
        result["score"] = result["rrf_score"]
        
    return ranked_results[:top_k]


def search_hybrid(
    query,
    top_k=5,
    dense_k=10,
    bm25_k=10,
    rrf_k=60
):
    """
    Retrieve candidates using dense and BM25 search,
    then combine their rankings using RRF.
    """

    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k <= 0 or dense_k <= 0 or bm25_k <= 0:
        raise ValueError("top_k, dense_k and bm25_k must be greater than 0.")

    if rrf_k <= 0:
        raise ValueError("rrf_k must be greater than 0.")

    # Retrieve candidates from both systems.
    dense_results = search_documents(
        query,
        top_k=dense_k
    )

    bm25_results = search_bm25(
        query,
        top_k=bm25_k
    )

    # Combine both rankings.
    return reciprocal_rank_fusion(
        dense_results=dense_results,
        bm25_results=bm25_results,
        top_k=top_k,
        rrf_k=rrf_k
    )
