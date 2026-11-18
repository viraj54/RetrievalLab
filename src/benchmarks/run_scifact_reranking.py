"""
RetrievalLab SciFact retrieval + reranking experiment.

This script ONLY loads existing artifacts. It does NOT:
- download SciFact data,
- process PDFs or create passages,
- generate document embeddings,
- build/rebuild FAISS,
- build/rebuild BM25.

Expected project layout:
    RetrievalLab/
      data/
        benchmarks/scifact/raw/
          queries.jsonl
          qrels_train.jsonl
          qrels_test.jsonl
        benchmarks/scifact/processed/
          documents.jsonl
          passages.jsonl
        indexes/scifact/
          faiss.index
          bm25.pkl
      src/benchmarks/
        run_scifact_reranking.py

Run from the RetrievalLab project root:
    python src/benchmarks/run_scifact_reranking.py

Optional:
    python src/benchmarks/run_scifact_reranking.py --device cpu
    python src/benchmarks/run_scifact_reranking.py --device cuda

Experiment protocol:
1. Each query gets top 100 unique parent documents from Dense and BM25.
2. Build weighted RRF Hybrid rankings at 0.7/0.3, 0.8/0.2, and 0.9/0.1.
3. Rerank Dense, BM25, and each Hybrid list independently in ranking terms.
   To avoid duplicate inference, score the union of candidate document IDs once
   per query using the complete SciFact title + abstract, then reuse each
   document's cross-encoder score in every list containing that document.
4. Train: evaluate all methods and select the best reranked Hybrid weight
   using training MRR, with nDCG@10 and MAP@100 as tie-breakers.
5. Test: evaluate Dense, BM25, and only the training-selected Hybrid weight.
6. Save rankings, per-query metrics, summaries, and selected configuration.

The reranker scores full parent documents (title + abstract), not individual
passages, because SciFact qrels judge parent document IDs. CrossEncoder input
is limited to 512 tokens; longer documents are truncated by the model tokenizer.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT / "data" / "benchmarks" / "scifact" / "raw"
PROCESSED_DIR = ROOT / "data" / "benchmarks" / "scifact" / "processed"
INDEX_DIR = ROOT / "data" / "indexes" / "scifact"
RESULTS_DIR = ROOT / "evaluation" / "scifact" / "reranking_results"

EMBEDDING_MODEL_NAME = "BAAI/bge-base-en-v1.5"
RERANKER_MODEL_NAME = "BAAI/bge-reranker-base"

QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant passages: "
)

# Final experiment settings
TOP_N = 100
RRF_K = 60
DENSE_WEIGHTS = (0.7, 0.8, 0.9)
BM25_WEIGHTS = tuple(round(1.0 - w, 2) for w in DENSE_WEIGHTS)

EVALUATION_KS = (1, 3, 5, 10, 50, 100)
RERANK_BATCH_SIZE = 16
RERANK_MAX_LENGTH = 512

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_/][a-z0-9]+)*")


# ---------------------------------------------------------------------------
# General file helpers
# ---------------------------------------------------------------------------

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def load_qrels(path: Path) -> dict[str, set[str]]:
    rows = read_jsonl(path)
    mapping: dict[str, set[str]] = defaultdict(set)

    for row in rows:
        if int(row["score"]) > 0:
            mapping[str(row["query-id"])].add(str(row["corpus-id"]))

    return dict(mapping)


# ---------------------------------------------------------------------------
# Load already-created artifacts
# ---------------------------------------------------------------------------

def load_artifacts():
    print("Loading existing SciFact files and indexes...", flush=True)

    queries = read_jsonl(RAW_DIR / "queries.jsonl")
    documents = read_jsonl(PROCESSED_DIR / "documents.jsonl")
    passages = read_jsonl(PROCESSED_DIR / "passages.jsonl")

    faiss_path = INDEX_DIR / "faiss.index"
    bm25_path = INDEX_DIR / "bm25.pkl"

    if not faiss_path.exists():
        raise FileNotFoundError(f"FAISS index not found: {faiss_path}")
    if not bm25_path.exists():
        raise FileNotFoundError(f"BM25 index not found: {bm25_path}")

    faiss_index = faiss.read_index(str(faiss_path))

    # Only load a pickle file produced by your own trusted RetrievalLab pipeline.
    with bm25_path.open("rb") as file:
        bm25 = pickle.load(file)

    if faiss_index.ntotal != len(passages):
        raise ValueError(
            f"FAISS has {faiss_index.ntotal} vectors but passages.jsonl "
            f"has {len(passages)} rows. Their ordering/count must match."
        )

    if len(bm25.doc_freqs) != len(passages):
        raise ValueError(
            f"BM25 has {len(bm25.doc_freqs)} indexed passages but "
            f"passages.jsonl has {len(passages)} rows."
        )

    query_texts = {
        str(row["_id"]): (row.get("text") or "").strip()
        for row in queries
    }

    # SciFact relevance labels are at parent-document level. Rerank the
    # complete title + abstract for each parent document, not a chunk.
    documents_by_id = {
        str(row["document_id"]): {
            "document_id": str(row["document_id"]),
            "title": (row.get("title") or "").strip(),
            "text": (row.get("text") or "").strip(),
        }
        for row in documents
    }

    # Retrieval maps each FAISS/BM25 passage index back to its parent document.
    if len(passages) == 0:
        raise ValueError("passages.jsonl is empty.")

    for row in passages:
        did = str(row["document_id"])
        if did not in documents_by_id:
            raise ValueError(
                f"Passage {row.get('passage_id')} refers to missing "
                f"parent document {did} in documents.jsonl."
            )

    print(f"Queries: {len(queries):,}", flush=True)
    print(f"Parent documents: {len(documents):,}", flush=True)
    print(f"Passages: {len(passages):,}", flush=True)
    print(f"FAISS vectors: {faiss_index.ntotal:,}", flush=True)
    print(f"BM25 passages: {len(bm25.doc_freqs):,}", flush=True)

    return query_texts, documents_by_id, passages, faiss_index, bm25


# ---------------------------------------------------------------------------
# Passage-level hits -> unique parent-document rankings
# ---------------------------------------------------------------------------

def collapse_passage_hits(
    hits,
    passages: list[dict[str, Any]],
    top_n: int,
) -> list[dict[str, Any]]:
    """
    Convert passage hits to unique parent-document hits.

    For each parent document, retain the passage with its highest retrieval
    score. The final evaluation unit remains the SciFact parent document ID.
    """
    best_by_document: dict[str, dict[str, Any]] = {}

    for passage_index, score in hits:
        if int(passage_index) < 0:
            continue

        passage = passages[int(passage_index)]
        document_id = str(passage["document_id"])

        candidate = {
            "document_id": document_id,
            "retrieval_score": float(score),
            "passage_id": str(passage.get("passage_id", "")),
        }

        previous = best_by_document.get(document_id)
        if (
            previous is None
            or candidate["retrieval_score"] > previous["retrieval_score"]
        ):
            best_by_document[document_id] = candidate

    ranked = sorted(
        best_by_document.values(),
        key=lambda item: item["retrieval_score"],
        reverse=True,
    )
    return ranked[:top_n]


# ---------------------------------------------------------------------------
# Dense and BM25 retrieval
# ---------------------------------------------------------------------------

def dense_retrieve(
    query: str,
    embedding_model: SentenceTransformer,
    faiss_index,
    passages: list[dict[str, Any]],
    top_n: int = TOP_N,
) -> list[dict[str, Any]]:
    query_vector = embedding_model.encode(
        [QUERY_INSTRUCTION + query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    query_vector = np.asarray(query_vector, dtype=np.float32)

    # Passage index contains multiple chunks for some parent documents.
    # Increase search depth until we have top_n unique parent documents.
    total_vectors = int(faiss_index.ntotal)
    search_k = min(total_vectors, max(top_n * 5, top_n))

    while True:
        scores, indices = faiss_index.search(query_vector, search_k)
        candidates = collapse_passage_hits(
            zip(indices[0], scores[0]),
            passages,
            top_n,
        )

        if len(candidates) >= top_n or search_k >= total_vectors:
            return candidates

        search_k = min(total_vectors, search_k * 2)


def bm25_retrieve(
    query: str,
    bm25,
    passages: list[dict[str, Any]],
    top_n: int = TOP_N,
) -> list[dict[str, Any]]:
    passage_scores = bm25.get_scores(tokenize(query))
    passage_order = np.argsort(passage_scores)[::-1]

    # Scan the complete BM25 passage ranking so duplicate chunks from one
    # parent document do not prevent us from collecting 100 unique documents.
    return collapse_passage_hits(
        (
            (int(index), float(passage_scores[index]))
            for index in passage_order
        ),
        passages,
        top_n,
    )


# ---------------------------------------------------------------------------
# Weighted Reciprocal Rank Fusion
# ---------------------------------------------------------------------------

def weighted_rrf(
    dense_results: list[dict[str, Any]],
    bm25_results: list[dict[str, Any]],
    dense_weight: float,
    bm25_weight: float,
    top_n: int = TOP_N,
) -> list[dict[str, Any]]:
    """
    Weighted RRF:
        dense_weight / (RRF_K + dense_rank)
      + bm25_weight  / (RRF_K + bm25_rank)

    The weights apply to ranks, not raw similarity/BM25 scores.
    """
    fused: dict[str, dict[str, Any]] = {}

    for source, ranking, weight in (
        ("dense", dense_results, dense_weight),
        ("bm25", bm25_results, bm25_weight),
    ):
        for rank, item in enumerate(ranking, start=1):
            document_id = str(item["document_id"])

            if document_id not in fused:
                fused[document_id] = {
                    "document_id": document_id,
                    "rrf_score": 0.0,
                    "dense_rank": None,
                    "bm25_rank": None,
                }

            fused[document_id]["rrf_score"] += weight / (RRF_K + rank)
            fused[document_id][f"{source}_rank"] = rank

    return sorted(
        fused.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )[:top_n]


# ---------------------------------------------------------------------------
# Cross-encoder scoring
# ---------------------------------------------------------------------------

def score_unique_documents(
    query: str,
    candidate_sets: dict[str, list[dict[str, Any]]],
    documents_by_id: dict[str, dict[str, Any]],
    reranker: CrossEncoder,
) -> dict[str, float]:
    """
    Score each unique parent document once for this query.

    Dense, BM25, and Hybrid lists overlap. Since SciFact qrels evaluate
    parent documents, the cross-encoder receives the same full title +
    abstract representation for a given document regardless of which
    retrieval method returned it. Scores can therefore be safely reused
    across all rankings containing that document.
    """
    unique_document_ids: list[str] = []
    seen: set[str] = set()

    for ranking in candidate_sets.values():
        for item in ranking:
            document_id = str(item["document_id"])
            if document_id not in seen:
                seen.add(document_id)
                unique_document_ids.append(document_id)

    if not unique_document_ids:
        return {}

    pairs = []
    for document_id in unique_document_ids:
        document = documents_by_id[document_id]
        title = document["title"]
        abstract = document["text"]
        document_text = f"{title}. {abstract}" if title else abstract
        pairs.append((query, document_text))

    scores = reranker.predict(
        pairs,
        batch_size=RERANK_BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
    )

    return {
        document_id: float(score)
        for document_id, score in zip(unique_document_ids, scores)
    }


def apply_reranker_scores(
    candidates: list[dict[str, Any]],
    score_by_document: dict[str, float],
) -> list[dict[str, Any]]:
    """Reorder one retrieval ranking using previously computed scores."""
    reranked = []

    for item in candidates:
        document_id = str(item["document_id"])
        row = dict(item)
        row["reranker_score"] = score_by_document[document_id]
        reranked.append(row)

    reranked.sort(
        key=lambda item: item["reranker_score"],
        reverse=True,
    )

    for rank, item in enumerate(reranked, start=1):
        item["rerank_position"] = rank

    return reranked


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------

def calculate_metrics(
    ranked_document_ids: list[str],
    relevant_document_ids: set[str],
) -> dict[str, float]:
    """
    Binary relevance metrics.

    MAP@100 divides the sum of precision-at-relevant-ranks by the total
    number of known relevant documents for that query. SciFact qrels are
    positive-only; unlisted documents are not proven scientifically
    irrelevant, but benchmark evaluation treats unjudged items as non-hits.
    """
    metrics: dict[str, float] = {}

    # Mean reciprocal rank for one query (averaged over queries later).
    reciprocal_rank = 0.0
    for rank, document_id in enumerate(ranked_document_ids, start=1):
        if document_id in relevant_document_ids:
            reciprocal_rank = 1.0 / rank
            break
    metrics["MRR"] = reciprocal_rank

    # Average precision truncated at the candidate/ranking depth of 100.
    hits = 0
    precision_sum = 0.0
    for rank, document_id in enumerate(ranked_document_ids[:TOP_N], start=1):
        if document_id in relevant_document_ids:
            hits += 1
            precision_sum += hits / rank

    metrics["MAP@100"] = (
        precision_sum / len(relevant_document_ids)
        if relevant_document_ids else 0.0
    )

    for k in EVALUATION_KS:
        top_k = ranked_document_ids[:k]
        hit_count = sum(
            document_id in relevant_document_ids
            for document_id in top_k
        )

        metrics[f"Precision@{k}"] = hit_count / k
        metrics[f"Recall@{k}"] = (
            hit_count / len(relevant_document_ids)
            if relevant_document_ids else 0.0
        )
        metrics[f"HitRate@{k}"] = float(hit_count > 0)

        dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank, document_id in enumerate(top_k, start=1)
            if document_id in relevant_document_ids
        )
        ideal_relevant = min(len(relevant_document_ids), k)
        idcg = sum(
            1.0 / math.log2(rank + 1)
            for rank in range(1, ideal_relevant + 1)
        )
        metrics[f"nDCG@{k}"] = dcg / idcg if idcg else 0.0

    return metrics


# ---------------------------------------------------------------------------
# Per-query experiment evaluation and output
# ---------------------------------------------------------------------------

def metric_row(
    split: str,
    query_id: str,
    method: str,
    stage: str,
    ranked: list[dict[str, Any]],
    relevant: set[str],
) -> dict[str, Any]:
    ids = [str(item["document_id"]) for item in ranked]
    return {
        "split": split,
        "query_id": query_id,
        "method": method,
        "stage": stage,
        "candidate_count": len(ranked),
        **calculate_metrics(ids, relevant),
    }


def ranking_output_rows(
    split: str,
    query_id: str,
    method: str,
    stage: str,
    ranking: list[dict[str, Any]],
    documents_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []

    for rank, item in enumerate(ranking, start=1):
        document_id = str(item["document_id"])
        document = documents_by_id[document_id]

        rows.append({
            "split": split,
            "query_id": query_id,
            "method": method,
            "stage": stage,
            "rank": rank,
            "document_id": document_id,
            "title": document["title"],
            "retrieval_score": item.get("retrieval_score"),
            "rrf_score": item.get("rrf_score"),
            "dense_rank": item.get("dense_rank"),
            "bm25_rank": item.get("bm25_rank"),
            "reranker_score": item.get("reranker_score"),
        })

    return rows


def aggregate_summary(
    split: str,
    metric_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in metric_rows:
        grouped[f"{row['method']}|{row['stage']}"].append(row)

    metric_names = [
        "MRR",
        "MAP@100",
        "Precision@1", "Recall@1", "HitRate@1", "nDCG@1",
        "Precision@3", "Recall@3", "HitRate@3", "nDCG@3",
        "Precision@5", "Recall@5", "HitRate@5", "nDCG@5",
        "Precision@10", "Recall@10", "HitRate@10", "nDCG@10",
        "Precision@50", "Recall@50", "HitRate@50", "nDCG@50",
        "Precision@100", "Recall@100", "HitRate@100", "nDCG@100",
    ]

    summaries = []
    for key, rows in grouped.items():
        method, stage = key.split("|", 1)
        summaries.append({
            "split": split,
            "method": method,
            "stage": stage,
            "evaluated_queries": len(rows),
            "metrics": {
                metric: round(
                    statistics.mean(row[metric] for row in rows), 6
                )
                for metric in metric_names
            },
        })

    return summaries


def select_best_hybrid(
    train_summary: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Select using training data only:
      1. highest reranked MRR,
      2. highest reranked nDCG@10,
      3. highest reranked MAP@100.
    """
    hybrid_rows = [
        row for row in train_summary
        if row["method"].startswith("hybrid_")
        and row["stage"] == "reranked"
    ]

    if not hybrid_rows:
        raise RuntimeError("No reranked Hybrid training results were produced.")

    selected = max(
        hybrid_rows,
        key=lambda row: (
            row["metrics"]["MRR"],
            row["metrics"]["nDCG@10"],
            row["metrics"]["MAP@100"],
        ),
    )

    return {
        "selected_method": selected["method"],
        "selection_split": "train",
        "selection_stage": "reranked",
        "selection_priority": [
            "MRR",
            "nDCG@10",
            "MAP@100",
        ],
        "selected_metrics": selected["metrics"],
    }


# ---------------------------------------------------------------------------
# Run one split
# ---------------------------------------------------------------------------

def run_split(
    split: str,
    qrels: dict[str, set[str]],
    methods_to_run: list[str],
    query_texts: dict[str, str],
    documents_by_id: dict[str, dict[str, Any]],
    passages: list[dict[str, Any]],
    faiss_index,
    bm25,
    embedding_model: SentenceTransformer,
    reranker: CrossEncoder,
) -> list[dict[str, Any]]:
    print(f"\n========== {split.upper()} SPLIT ==========", flush=True)
    print(f"Judged queries: {len(qrels)}", flush=True)
    print(f"Methods: {', '.join(methods_to_run)}", flush=True)

    split_start = time.time()
    all_metric_rows: list[dict[str, Any]] = []
    ranking_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # Per-split checkpoints allow safe resumption after a Kaggle interruption.
    checkpoint_dir = RESULTS_DIR / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{split}_checkpoint.pkl"
    expected_checkpoint_meta = {
        "split": split,
        "top_n": TOP_N,
        "methods": list(methods_to_run),
        "query_ids": list(qrels.keys()),
        "reranker": RERANKER_MODEL_NAME,
        "reranker_max_length": RERANK_MAX_LENGTH,
    }
    completed_query_ids: set[str] = set()

    if checkpoint_path.exists():
        with checkpoint_path.open("rb") as checkpoint_file:
            checkpoint = pickle.load(checkpoint_file)
        if checkpoint.get("metadata") != expected_checkpoint_meta:
            raise RuntimeError(
                f"Existing {split} checkpoint does not match this experiment "
                f"configuration: {checkpoint_path}. Move/delete the checkpoint "
                "and corresponding partial results before starting a new run."
            )
        all_metric_rows = checkpoint["metric_rows"]
        ranking_rows = defaultdict(list, checkpoint["ranking_rows"])
        completed_query_ids = set(checkpoint["completed_query_ids"])
        print(
            f"Resuming {split}: {len(completed_query_ids)} queries already completed.",
            flush=True,
        )

    def save_checkpoint():
        temporary_path = checkpoint_path.with_suffix(".tmp")
        with temporary_path.open("wb") as checkpoint_file:
            pickle.dump(
                {
                    "metadata": expected_checkpoint_meta,
                    "completed_query_ids": sorted(completed_query_ids),
                    "metric_rows": all_metric_rows,
                    "ranking_rows": dict(ranking_rows),
                },
                checkpoint_file,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        temporary_path.replace(checkpoint_path)

    for query_number, (query_id, relevant_ids) in enumerate(
        qrels.items(), start=1
    ):
        if query_id in completed_query_ids:
            continue
        if query_id not in query_texts:
            raise KeyError(f"Query ID {query_id} missing from queries.jsonl.")

        query = query_texts[query_id]

        # Retrieval candidates are computed once per query.
        dense_candidates = dense_retrieve(
            query, embedding_model, faiss_index, passages, TOP_N
        )
        bm25_candidates = bm25_retrieve(
            query, bm25, passages, TOP_N
        )

        all_candidate_sets: dict[str, list[dict[str, Any]]] = {
            "dense": dense_candidates,
            "bm25": bm25_candidates,
        }

        # Weighted hybrids are created from the same Dense/BM25 lists.
        for dense_weight, bm25_weight in zip(
            DENSE_WEIGHTS, BM25_WEIGHTS
        ):
            method = f"hybrid_{dense_weight:.1f}_{bm25_weight:.1f}"
            all_candidate_sets[method] = weighted_rrf(
                dense_candidates,
                bm25_candidates,
                dense_weight,
                bm25_weight,
                TOP_N,
            )

        # Restrict the methods used in this split. On test, only the
        # training-selected Hybrid weight is included.
        candidate_sets = {
            method: all_candidate_sets[method]
            for method in methods_to_run
        }

        # Score each unique parent document in the union once. The same
        # full-document representation is used for a given document across
        # Dense, BM25 and Hybrid, so cached scores are method-independent.
        reranker_scores = score_unique_documents(
            query,
            candidate_sets,
            documents_by_id,
            reranker,
        )

        for method, candidates in candidate_sets.items():
            # Original retrieval ranking.
            all_metric_rows.append(
                metric_row(
                    split, query_id, method, "retrieval",
                    candidates, relevant_ids,
                )
            )
            ranking_rows[f"{method}_retrieval"].extend(
                ranking_output_rows(
                    split, query_id, method, "retrieval",
                    candidates, documents_by_id,
                )
            )

            # Same candidate set, reordered by cross-encoder scores.
            reranked = apply_reranker_scores(
                candidates, reranker_scores
            )

            reranked_method = f"{method}_reranked"
            all_metric_rows.append(
                metric_row(
                    split, query_id, method, "reranked",
                    reranked, relevant_ids,
                )
            )
            ranking_rows[reranked_method].extend(
                ranking_output_rows(
                    split, query_id, method, "reranked",
                    reranked, documents_by_id,
                )
            )

        if (
            query_number == 1
            or query_number % 10 == 0
            or query_number == len(qrels)
        ):
            elapsed = time.time() - split_start
            average_per_query = elapsed / query_number
            remaining = average_per_query * (len(qrels) - query_number)

            print(
                f"Processed {query_number}/{len(qrels)} queries | "
                f"elapsed {elapsed / 60:.1f} min | "
                f"estimated remaining {remaining / 60:.1f} min",
                flush=True,
            )

        completed_query_ids.add(query_id)
        # Checkpoint every 5 queries to balance recovery granularity and I/O.
        if query_number % 5 == 0 or query_number == len(qrels):
            save_checkpoint()

    # Write rankings and metrics after the split is complete.
    split_dir = RESULTS_DIR / split
    for filename, rows in ranking_rows.items():
        write_csv(split_dir / f"{filename}.csv", rows)

    write_csv(split_dir / "per_query_metrics.csv", all_metric_rows)

    summary = aggregate_summary(split, all_metric_rows)
    write_json(split_dir / "summary.json", summary)

    print(
        f"{split.capitalize()} split complete in "
        f"{(time.time() - split_start) / 60:.1f} minutes.",
        flush=True,
    )

    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Run the final SciFact retrieval + reranking experiment."
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Model device: cpu, cuda, or cuda:0. Default: automatic.",
    )
    args = parser.parse_args()

    if args.device is None:
        try:
            import torch
            args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:
            args.device = "cpu"

    print(f"Selected model device: {args.device}", flush=True)
    overall_start = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    (
        query_texts,
        documents_by_id,
        passages,
        faiss_index,
        bm25,
    ) = load_artifacts()

    print(
        f"\nLoading embedding model: {EMBEDDING_MODEL_NAME}",
        flush=True,
    )
    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL_NAME,
        device=args.device,
    )

    print(
        f"Loading cross-encoder: {RERANKER_MODEL_NAME}",
        flush=True,
    )
    reranker = CrossEncoder(
        RERANKER_MODEL_NAME,
        max_length=RERANK_MAX_LENGTH,
        device=args.device,
    )

    train_qrels = load_qrels(RAW_DIR / "qrels_train.jsonl")
    test_qrels = load_qrels(RAW_DIR / "qrels_test.jsonl")

    train_ids = set(train_qrels)
    test_ids = set(test_qrels)
    overlap = train_ids & test_ids
    if overlap:
        raise ValueError(
            f"Train/test qrels overlap on {len(overlap)} query IDs."
        )

    # ------------------------ TRAIN ------------------------
    train_methods = [
        "dense",
        "bm25",
        "hybrid_0.7_0.3",
        "hybrid_0.8_0.2",
        "hybrid_0.9_0.1",
    ]

    train_summary = run_split(
        split="train",
        qrels=train_qrels,
        methods_to_run=train_methods,
        query_texts=query_texts,
        documents_by_id=documents_by_id,
        passages=passages,
        faiss_index=faiss_index,
        bm25=bm25,
        embedding_model=embedding_model,
        reranker=reranker,
    )

    selected = select_best_hybrid(train_summary)
    selected_method = selected["selected_method"]

    write_json(RESULTS_DIR / "selected_hybrid_config.json", selected)

    print(
        "\nSelected Hybrid configuration using TRAIN metrics only:",
        flush=True,
    )
    print(
        f"  {selected_method} | "
        f"MRR={selected['selected_metrics']['MRR']:.4f} | "
        f"nDCG@10={selected['selected_metrics']['nDCG@10']:.4f} | "
        f"MAP@100={selected['selected_metrics']['MAP@100']:.4f}",
        flush=True,
    )

    # ------------------------- TEST -------------------------
    # Do not tune weights on test. Evaluate only the Hybrid weight selected
    # using training metrics, alongside Dense and BM25 reference baselines.
    test_methods = [
        "dense",
        "bm25",
        selected_method,
    ]

    test_summary = run_split(
        split="test",
        qrels=test_qrels,
        methods_to_run=test_methods,
        query_texts=query_texts,
        documents_by_id=documents_by_id,
        passages=passages,
        faiss_index=faiss_index,
        bm25=bm25,
        embedding_model=embedding_model,
        reranker=reranker,
    )

    write_json(
        RESULTS_DIR / "combined_summary.json",
        train_summary + test_summary,
    )

    experiment_config = {
        "embedding_model": EMBEDDING_MODEL_NAME,
        "reranker_model": RERANKER_MODEL_NAME,
        "top_unique_parent_documents_per_retriever": TOP_N,
        "checkpointing": "after every completed query; resumable per split",
        "rrf_constant": RRF_K,
        "dense_weights_tested_on_train": list(DENSE_WEIGHTS),
        "bm25_weights_tested_on_train": list(BM25_WEIGHTS),
        "selected_hybrid": selected_method,
        "selection_split": "train",
        "selection_metric_priority": [
            "MRR",
            "nDCG@10",
            "MAP@100",
        ],
        "reranker_max_length": RERANK_MAX_LENGTH,
        "reranker_batch_size": RERANK_BATCH_SIZE,
        "evaluation_cutoffs": list(EVALUATION_KS),
        "evaluation_unit": "SciFact parent document ID",
        "reranker_input": "complete parent-document title + abstract",
        "retrieval_aggregation": "maximum passage retrieval score per parent document",
        "hybrid_fusion": "weighted reciprocal rank fusion",
        "indexing_or_document_processing_performed": False,
        "test_weight_selection_performed": False,
    }
    write_json(RESULTS_DIR / "experiment_config.json", experiment_config)

    print("\n========== EXPERIMENT COMPLETE ==========", flush=True)
    print(
        f"Total elapsed time: {(time.time() - overall_start) / 60:.1f} minutes",
        flush=True,
    )
    print(f"Results directory: {RESULTS_DIR}", flush=True)
    print(
        "Review train/summary.json, test/summary.json, "
        "selected_hybrid_config.json, and test/per_query_metrics.csv.",
        flush=True,
    )


if __name__ == "__main__":
    main()
