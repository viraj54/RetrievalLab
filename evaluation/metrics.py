
def precision_at_k(retrieved_ids, relevant_ids, k):
    """
    Fraction of the top-k retrieved chunks that are relevant.
    """
    if k <= 0:
        raise ValueError("k must be greater than 0")

    retrieved = retrieved_ids[:k]
    relevant = set(relevant_ids)

    return sum(1 for chunk_id in retrieved if chunk_id in relevant) / k


def recall_at_k(retrieved_ids, relevant_ids, k):
    """
    Fraction of all relevant chunks found in the top-k results.
    """
    if k <= 0:
        raise ValueError("k must be greater than 0")

    relevant = set(relevant_ids)

    if not relevant:
        return 0.0

    retrieved = set(retrieved_ids[:k])

    return len(retrieved.intersection(relevant)) / len(relevant)


def hit_rate_at_k(retrieved_ids, relevant_ids, k):
    """
    Returns 1 if at least one relevant chunk appears in top-k.
    Otherwise returns 0.
    """
    if k <= 0:
        raise ValueError("k must be greater than 0")

    relevant = set(relevant_ids)

    return int(any(
        chunk_id in relevant
        for chunk_id in retrieved_ids[:k]
    ))


def reciprocal_rank(retrieved_ids, relevant_ids):
    """
    Reciprocal rank of the first relevant retrieved chunk.
    """
    relevant = set(relevant_ids)

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(retrieved_ids, relevant_ids, k):
    """
    Normalized Discounted Cumulative Gain with binary relevance.
    Relevant chunks receive gain 1; irrelevant chunks receive 0.
    """
    if k <= 0:
        raise ValueError("k must be greater than 0")

    relevant = set(relevant_ids)

    dcg = 0.0

    for rank, chunk_id in enumerate(retrieved_ids[:k], start=1):
        if chunk_id in relevant:
            dcg += 1.0 / __import__("math").log2(rank + 1)

    ideal_relevant_count = min(len(relevant), k)

    if ideal_relevant_count == 0:
        return 0.0

    ideal_dcg = sum(
        1.0 / __import__("math").log2(rank + 1)
        for rank in range(1, ideal_relevant_count + 1)
    )

    return dcg / ideal_dcg


def evaluate_retrieval(retrieved_ids, relevant_ids, k_values=(1, 3, 5)):
    """
    Calculate all retrieval metrics for one question.
    """
    results = {
        "MRR": reciprocal_rank(retrieved_ids, relevant_ids)
    }

    for k in k_values:
        results[f"Precision@{k}"] = precision_at_k(
            retrieved_ids, relevant_ids, k
        )

        results[f"Recall@{k}"] = recall_at_k(
            retrieved_ids, relevant_ids, k
        )

        results[f"HitRate@{k}"] = hit_rate_at_k(
            retrieved_ids, relevant_ids, k
        )

        results[f"nDCG@{k}"] = ndcg_at_k(
            retrieved_ids, relevant_ids, k
        )

    return results
