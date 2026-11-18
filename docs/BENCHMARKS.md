# SciFact retrieval benchmark

The tables below are archived experiment outputs supplied with this repository. Summary values were checked against all retained per-query metric rows during repository preparation. Embedding, cross-encoder inference and live Gemini generation were not rerun during that check.

- Corpus source: [BEIR SciFact](https://huggingface.co/datasets/BeIR/scifact).
- Retrieval embedding: `BAAI/bge-base-en-v1.5`.
- Reranker: `BAAI/bge-reranker-base`.
- Final candidate depth: 100 unique parent documents per retriever.
- Selection split: 809 training queries; reported test split: 300 queries.
- Selected hybrid: weighted RRF, 0.7 dense / 0.3 BM25.
- Evaluation unit: parent document ID, not passage ID.

## Final test results

| Method | Stage | MRR | nDCG@10 | Recall@10 |
|---|---|---:|---:|---:|
| dense | retrieval | 0.7129 | 0.7423 | 0.8669 |
| dense | reranked | 0.6835 | 0.7123 | 0.8394 |
| bm25 | retrieval | 0.5901 | 0.6189 | 0.7432 |
| bm25 | reranked | 0.6619 | 0.6845 | 0.7863 |
| hybrid_0.7_0.3 | retrieval | 0.6742 | 0.7063 | 0.8428 |
| hybrid_0.7_0.3 | reranked | 0.6900 | 0.7185 | 0.8444 |

Dense retrieval has the strongest MRR in these supplied test results. Reranking improves BM25 and the selected hybrid on MRR, but reduces dense MRR. This is a measured comparison, not a claim that adding a reranker always improves retrieval.

MRR is the mean reciprocal rank of the first relevant result. nDCG@10 assesses ordering near the top of the list. Recall@10 measures how many judged relevant documents occur in the top ten. These are retrieval metrics, not generated-answer accuracy percentages. Unjudged SciFact documents count as non-hits under the benchmark implementation.

## Reproduce the experiment

Run from the repository root after installing `requirements-benchmark.txt`:

```sh
python -m src.benchmarks.download_scifact
python -m src.benchmarks.run_scifact_pipeline
python -m src.benchmarks.run_scifact_reranking --device cpu
```

The first stage downloads data. The second creates passages/indexes and baseline results. The third loads those artifacts, scores candidates and writes resumable reranking output. For a supported CUDA installation, replace `cpu` with `cuda`. These runs download pretrained models and can take substantial compute. Dataset/model caches and generated indexes are kept local and excluded from version control.

Source JSON summaries, per-query numeric metrics and experiment configuration are retained under `evaluation/scifact/`. Corpus text, ranking CSVs containing passages, FAISS files and pickle checkpoints are not distributed in this package.

## Evaluate your PDFs

After ingestion, run `python -m evaluation.export_chunks` to inspect positional chunk IDs. Copy `evaluation/ground_truth.example.json` to `evaluation/ground_truth.json`, replace its sample question and label relevant IDs for the current PDF index. Then run:

```sh
python -m evaluation.run_evaluation
```

The example labels are a schema illustration, not validated relevance judgments. Rebuild labels after changing PDFs or chunking. Custom PDF results are separate from SciFact benchmark scores.
