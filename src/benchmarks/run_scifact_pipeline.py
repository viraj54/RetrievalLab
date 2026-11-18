"""Isolated SciFact retrieval benchmark: BGE + FAISS, BM25, RRF and evaluation."""
from __future__ import annotations
import csv, json, math, pickle, re, statistics, time
from collections import defaultdict
from pathlib import Path
from typing import Any
import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/benchmarks/scifact/raw"
PROCESSED = ROOT / "data/benchmarks/scifact/processed"
INDEX_DIR = ROOT / "data/indexes/scifact"
RESULTS = ROOT / "evaluation/scifact/results"
MODEL_NAME = "BAAI/bge-base-en-v1.5"
MAX_PASSAGE_TOKENS = 448  # conservative; model supports 512 incl. special tokens
OVERLAP_TOKENS = 64
BATCH_SIZE = 32
TOP_N = 100
RRF_K = 60
KS = (1, 3, 5, 10)
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_/][a-z0-9]+)*")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Expected the four downloaded SciFact JSONL files in {RAW}.")
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def qrels_map(rows: list[dict[str, Any]]) -> dict[str, set[str]]:
    result: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if int(row["score"]) > 0:
            result[str(row["query-id"])].add(str(row["corpus-id"]))
    return dict(result)


def validate(corpus, queries, train, test):
    doc_ids = [str(x["_id"]) for x in corpus]
    query_ids = [str(x["_id"]) for x in queries]
    if len(doc_ids) != len(set(doc_ids)):
        raise ValueError("Duplicate corpus document IDs found.")
    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Duplicate query IDs found.")
    doc_set, query_set = set(doc_ids), set(query_ids)
    train_map, test_map = qrels_map(train), qrels_map(test)
    for name, rows in (("train", train), ("test", test)):
        missing_q = {str(x["query-id"]) for x in rows} - query_set
        missing_d = {str(x["corpus-id"]) for x in rows} - doc_set
        if missing_q or missing_d:
            raise ValueError(f"{name} qrels have {len(missing_q)} missing query IDs and {len(missing_d)} missing document IDs.")
    overlap = set(train_map) & set(test_map)
    if overlap:
        raise ValueError(f"Train/test qrels overlap: {len(overlap)} query IDs.")
    def info(rows, mapping):
        scores = sorted({int(x["score"]) for x in rows})
        return {
            "qrels_rows": len(rows), "judged_queries": len(mapping),
            "queries_without_qrels": len(query_set - set(mapping)),
            "score_distribution": {str(s): sum(int(x["score"]) == s for x in rows) for s in scores},
            "relevant_docs_per_query": {
                "min": min(map(len, mapping.values())),
                "max": max(map(len, mapping.values())),
                "mean": round(statistics.mean(map(len, mapping.values())), 3),
            },
        }
    report = {"corpus_documents": len(corpus), "queries": len(queries),
              "train": info(train, train_map), "test": info(test, test_map),
              "train_test_query_overlap": len(overlap)}
    return train_map, test_map, report


def make_passages(corpus, tokenizer):
    special = tokenizer.num_special_tokens_to_add(pair=False)
    content_limit = MAX_PASSAGE_TOKENS - special
    step = content_limit - OVERLAP_TOKENS
    passages, docs, original_lengths = [], [], []
    split_docs = 0
    for row in corpus:
        did = str(row["_id"])
        title = (row.get("title") or "").strip()
        abstract = (row.get("text") or "").strip()
        full_text = f"{title}. {abstract}" if title else abstract
        ids = tokenizer(full_text, add_special_tokens=False, truncation=False)["input_ids"]
        original_lengths.append(len(ids) + special)
        docs.append({"document_id": did, "title": title, "text": abstract,
                     "token_count": len(ids) + special})
        if len(ids) + special <= MAX_PASSAGE_TOKENS:
            windows = [ids]
        else:
            split_docs += 1
            windows = []
            start = 0
            while start < len(ids):
                window = ids[start:start + content_limit]
                if window:
                    windows.append(window)
                if start + content_limit >= len(ids):
                    break
                start += step
        for part, window in enumerate(windows):
            if not window:
                continue
            text = tokenizer.decode(window, skip_special_tokens=True,
                                     clean_up_tokenization_spaces=True).strip()
            passages.append({"passage_id": f"{did}::{part}", "document_id": did,
                             "title": title, "text": text, "passage_number": part,
                             "token_count": len(window) + special})
    report = {
        "documents": len(corpus), "passages": len(passages),
        "documents_split": split_docs, "documents_kept_as_single_passage": len(corpus)-split_docs,
        "max_passage_tokens_including_special_tokens": MAX_PASSAGE_TOKENS,
        "overlap_tokens": OVERLAP_TOKENS,
        "original_document_tokens": {"min": min(original_lengths), "max": max(original_lengths),
            "mean": round(statistics.mean(original_lengths), 2),
            "median": statistics.median(original_lengths),
            "over_limit": sum(x > MAX_PASSAGE_TOKENS for x in original_lengths)},
    }
    return docs, passages, report


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def build_dense(passages, model):
    texts = [p["text"] for p in passages]
    vectors = model.encode(texts, batch_size=BATCH_SIZE, show_progress_bar=True,
                           convert_to_numpy=True, normalize_embeddings=True)
    vectors = np.asarray(vectors, dtype=np.float32)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(INDEX_DIR / "faiss.index"))
    return index, vectors.shape[1]


def build_bm25(passages):
    tokens = [tokenize(p["text"]) for p in passages]
    bm25 = BM25Okapi(tokens)
    with (INDEX_DIR / "bm25.pkl").open("wb") as f:
        pickle.dump(bm25, f)
    return bm25


def collapse_passages(indices_and_scores, passages, top_n):
    best = {}
    for idx, score in indices_and_scores:
        if idx < 0:
            continue
        p = passages[int(idx)]
        did = p["document_id"]
        candidate = {"document_id": did, "score": float(score), "passage_id": p["passage_id"]}
        if did not in best or candidate["score"] > best[did]["score"]:
            best[did] = candidate
    return sorted(best.values(), key=lambda x: x["score"], reverse=True)[:top_n]


def dense_search(query, model, index, passages):
    qvec = model.encode([QUERY_INSTRUCTION + query], convert_to_numpy=True,
                        normalize_embeddings=True)
    qvec = np.asarray(qvec, dtype=np.float32)
    scores, ids = index.search(qvec, min(index.ntotal, TOP_N * 20))
    return collapse_passages(zip(ids[0], scores[0]), passages, TOP_N)


def bm25_search(query, bm25, passages):
    scores = bm25.get_scores(tokenize(query))
    order = np.argsort(scores)[::-1]
    # Scan all passage hits so repeated passages from one document do not
    # prevent us from collecting TOP_N unique parent documents.
    return collapse_passages(((int(i), scores[i]) for i in order), passages, TOP_N)


def rrf(dense, lexical):
    fused = {}
    for name, ranking in (("dense", dense), ("bm25", lexical)):
        for rank, row in enumerate(ranking, 1):
            did = row["document_id"]
            fused.setdefault(did, {"document_id": did, "rrf_score": 0.0,
                                    "dense_rank": None, "bm25_rank": None})
            fused[did]["rrf_score"] += 1.0 / (RRF_K + rank)
            fused[did][f"{name}_rank"] = rank
    return sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)[:TOP_N]


def metric_values(ranked_ids, relevant):
    out = {"MRR": 0.0, "MAP@100": 0.0}
    for rank, did in enumerate(ranked_ids, 1):
        if did in relevant:
            out["MRR"] = 1.0 / rank
            break
    hits, ap_sum = 0, 0.0
    for rank, did in enumerate(ranked_ids[:TOP_N], 1):
        if did in relevant:
            hits += 1
            ap_sum += hits / rank
    out["MAP@100"] = ap_sum / len(relevant) if relevant else 0.0
    for k in KS:
        top = ranked_ids[:k]
        hit_count = sum(d in relevant for d in top)
        out[f"Precision@{k}"] = hit_count / k
        out[f"Recall@{k}"] = hit_count / len(relevant) if relevant else 0.0
        out[f"HitRate@{k}"] = float(hit_count > 0)
        dcg = sum(1 / math.log2(r + 1) for r, d in enumerate(top, 1) if d in relevant)
        ideal_n = min(len(relevant), k)
        idcg = sum(1 / math.log2(r + 1) for r in range(1, ideal_n + 1))
        out[f"nDCG@{k}"] = dcg / idcg if idcg else 0.0
    return out


def main():
    started = time.time()
    for folder in (PROCESSED, INDEX_DIR, RESULTS):
        folder.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading SciFact files")
    corpus = read_jsonl(RAW / "corpus.jsonl")
    queries = read_jsonl(RAW / "queries.jsonl")
    train_rows = read_jsonl(RAW / "qrels_train.jsonl")
    test_rows = read_jsonl(RAW / "qrels_test.jsonl")
    print(f"Corpus={len(corpus):,}; queries={len(queries):,}; train qrels={len(train_rows):,}; test qrels={len(test_rows):,}")

    print("[2/6] Validating IDs and qrels")
    train_qrels, test_qrels, validation = validate(corpus, queries, train_rows, test_rows)
    write_json(PROCESSED / "validation_report.json", validation)

    print(f"[3/6] Loading {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)
    print(f"Model max sequence length={model.max_seq_length}; dimensions={model.get_sentence_embedding_dimension()}")
    if model.max_seq_length < MAX_PASSAGE_TOKENS:
        raise RuntimeError(f"Model max sequence length {model.max_seq_length} is below configured passage limit {MAX_PASSAGE_TOKENS}.")

    print("[4/6] Preparing complete documents and selectively splitting long documents")
    documents, passages, processing = make_passages(corpus, model.tokenizer)
    write_jsonl(PROCESSED / "documents.jsonl", documents)
    write_jsonl(PROCESSED / "passages.jsonl", passages)
    write_json(PROCESSED / "processing_report.json", processing)
    print(json.dumps(processing, indent=2))

    print("[5/6] Building separate SciFact FAISS and BM25 indexes")
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss_index, dimensions = build_dense(passages, model)
    bm25 = build_bm25(passages)
    write_json(INDEX_DIR / "index_metadata.json", {
        "model": MODEL_NAME, "dimensions": dimensions, "vectors": int(faiss_index.ntotal),
        "faiss_index": "IndexFlatIP", "normalized_embeddings": True,
        "passage_limit": MAX_PASSAGE_TOKENS, "overlap": OVERLAP_TOKENS,
        "rrf_k": RRF_K, "top_n": TOP_N,
    })

    print("[6/6] Evaluating Dense, BM25 and Hybrid on judged train/test queries")
    query_text = {str(q["_id"]): (q.get("text") or "").strip() for q in queries}
    summaries, all_metrics = [], []
    for split, judged in (("train", train_qrels), ("test", test_qrels)):
        rankings = {"dense": {}, "bm25": {}, "hybrid": {}}
        details = {"dense": [], "bm25": [], "hybrid": []}
        print(f"  {split}: {len(judged)} judged queries")
        for n, (qid, relevant) in enumerate(judged.items(), 1):
            query = query_text[qid]
            d = dense_search(query, model, faiss_index, passages)
            b = bm25_search(query, bm25, passages)
            h = rrf(d, b)
            for method, result in (("dense", d), ("bm25", b), ("hybrid", h)):
                rankings[method][qid] = result
                ids = [x["document_id"] for x in result]
                values = metric_values(ids, relevant)
                details[method].append({"split": split, "method": method, "query_id": qid,
                                        "relevant_documents": len(relevant), **values})
            if n % 100 == 0 or n == len(judged):
                print(f"    processed {n}/{len(judged)}")

        for method in ("dense", "bm25", "hybrid"):
            rows = details[method]
            metric_names = list(rows[0].keys())[4:]
            summary = {"split": split, "method": method, "evaluated_queries": len(rows),
                       "metrics": {m: round(statistics.mean(r[m] for r in rows), 6) for m in metric_names}}
            summaries.append(summary)
            all_metrics.extend(rows)
            rank_rows = []
            for qid, result in rankings[method].items():
                for rank, item in enumerate(result, 1):
                    rank_rows.append({"split": split, "method": method, "query_id": qid,
                                      "rank": rank, **item})
            write_csv(RESULTS / f"{split}_{method}_rankings.csv", rank_rows)

    write_csv(RESULTS / "per_query_metrics.csv", all_metrics)
    write_json(RESULTS / "summary.json", summaries)
    write_json(RESULTS / "experiment_config.json", {
        "model": MODEL_NAME, "query_instruction": QUERY_INSTRUCTION,
        "max_passage_tokens": MAX_PASSAGE_TOKENS, "overlap_tokens": OVERLAP_TOKENS,
        "batch_size": BATCH_SIZE, "top_n": TOP_N, "rrf_k": RRF_K,
        "evaluation_k": list(KS), "aggregation": "maximum passage score per parent document",
        "evaluation_unit": "SciFact parent document ID",
    })

    print("\nPIPELINE COMPLETE")
    print(f"Elapsed: {(time.time()-started)/60:.2f} minutes")
    for s in summaries:
        m = s["metrics"]
        print(f"{s['split']:5} | {s['method']:6} | MRR={m['MRR']:.4f} | Recall@5={m['Recall@5']:.4f} | nDCG@10={m['nDCG@10']:.4f}")
    print(f"\nIndexes: {INDEX_DIR}\nResults: {RESULTS}")


if __name__ == "__main__":
    main()
