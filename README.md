<div align="center">

# RetrievalLab

**PDF question answering · Dense search · BM25 · Hybrid retrieval · Reranking**

A Python retrieval-augmented generation project with source-aware PDF processing and reproducible retrieval evaluation.

Maintained by [viraj54](https://github.com/viraj54)

[Architecture](docs/ARCHITECTURE.md) · [Benchmark results](docs/BENCHMARKS.md) · [Verification](docs/VERIFICATION.md)

</div>

## Overview

RetrievalLab turns text-based PDFs into searchable chunks, retrieves passages relevant to a question and uses a locally configured Gemini API to generate an answer with source references. A separate SciFact benchmark compares dense retrieval, BM25, weighted hybrid retrieval and cross-encoder reranking.

## Features

- PDF text/layout extraction with filenames, page numbers and section metadata.
- Structure-aware chunking that retains headings and front matter.
- Sentence Transformer embeddings and a FAISS dense index.
- BM25 keyword search and reciprocal-rank-fusion hybrid search APIs.
- Interactive terminal question answering using dense retrieval by default.
- Context-based Gemini generation with source-reference prompting.
- Retrieval evaluation: Precision, Recall, Hit Rate, MRR, nDCG and benchmark MAP.
- SciFact result tables, per-query metrics and 50/100-candidate experiment variants.

## How it works

```mermaid
flowchart TD
    P["PDF files"] --> C["Layout extraction and section chunks"]
    C --> D["Dense index"]
    C --> B["BM25 index"]
    Q["Question"] --> R["Retrieve or fuse rankings"]
    D --> R
    B --> R
    R --> G["Gemini answer and source references"]
    R --> E["Retrieval evaluation"]
```

The diagram shows the available retrieval modules. The terminal QA entry point uses dense search; hybrid retrieval is exposed through its Python API. [Implementation details](docs/ARCHITECTURE.md).

## SciFact results

![SciFact test MRR comparison](assets/scifact-results.png)

| Method | Before reranking: MRR | After reranking: MRR |
|---|---:|---:|
| Dense | 0.7129 | 0.6835 |
| BM25 | 0.5901 | 0.6619 |
| Hybrid: 0.7 dense / 0.3 BM25 | 0.6742 | 0.6900 |

These supplied results cover 300 test queries. Hybrid weights were selected using 809 training queries. Dense retrieval leads on test MRR; reranking helps BM25 and the selected hybrid, but does not improve dense MRR. Retrieval scores do not measure generated-answer correctness. [Complete metrics and experiment settings](docs/BENCHMARKS.md).

## Run locally

Use Python 3.12. Run all commands from the repository root.

```sh
git clone https://github.com/viraj54/RetrievalLab.git
cd RetrievalLab
python -m venv .venv
```

Activate the environment:

- Windows Command Prompt: `.venv\Scripts\activate`
- macOS/Linux: `source .venv/bin/activate`

```sh
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env`. Set `GEMINI_API_KEY` to your private API key and `GEMINI_MODEL` to a model ID available to your account. The repository contains no API credentials.

Place text-based PDF documents in `data/documents/`, then build the index:

```sh
python -m src.ingestion.ingest
```

Ask questions in the terminal:

```sh
python -m src.rag_pipeline
```

Type `exit` to stop. Model downloads require internet on first use. Gemini answer generation requires API access; local retrieval does not use the Gemini API. Private PDF contents remain local during indexing, but the question and selected passages are sent to Google when generating an answer.

### Hybrid retrieval API

```python
from src.retrieval.hybrid_search import search_hybrid

results = search_hybrid(
    "What method does the document propose?",
    top_k=5,
    dense_k=10,
    bm25_k=10,
)
for result in results:
    print(result["source"], result["page"], result["rrf_score"])
```

### Optional experiments

```sh
# SciFact data download and retrieval/reranking experiments
python -m pip install -r requirements-benchmark.txt

# Additional Docling-based chunking scripts
python -m pip install -r requirements-docling.txt
```

See [benchmark commands](docs/BENCHMARKS.md) and [architecture](docs/ARCHITECTURE.md) for the separate execution paths.

## Tests

The lightweight suite does not download embedding models or call Gemini:

```sh
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python -m unittest evaluation.test_metrics -v
```

## Repository layout

| Location | Purpose |
|---|---|
| `src/ingestion/` | PDF extraction, structure detection and chunking |
| `src/retrieval/` | Dense, BM25 and hybrid search |
| `src/generation/` | Gemini answer generation |
| `src/benchmarks/` | SciFact download, evaluation and reranking |
| `src/rag_pipeline.py` | Interactive terminal QA |
| `evaluation/` | Metrics, custom-label template and supplied benchmark results |
| `tests/` | Automated ingestion, retrieval and generation-contract tests |
| `examples/` | Data-dependent manual retrieval/embedding demonstrations |
| `data/` | Local PDF and index directories |
| `docs/` | Architecture, benchmark documentation and verification |

## Scope

This is a command-line application; it does not include a web interface. Default PDF extraction handles text layers, not image-only scanned pages. Layout detection is heuristic. Retrieved context can be incomplete, and source-reference prompting does not guarantee factual answers. The project does not train or fine-tune an LLM. Pretrained models, raw datasets and generated binary indexes are obtained or built locally.

## References

- [BEIR SciFact dataset](https://huggingface.co/datasets/BeIR/scifact) and [SciFact](https://github.com/allenai/scifact).
- [Sentence Transformers](https://www.sbert.net/) and [FAISS](https://github.com/facebookresearch/faiss).
- [BGE embedding and reranker models](https://github.com/FlagOpen/FlagEmbedding).
- [Google Gen AI Python SDK](https://github.com/googleapis/python-genai).
- [PyMuPDF](https://pymupdf.readthedocs.io/) and optional [Docling](https://github.com/docling-project/docling).

External datasets, models and dependencies retain their own licenses. Raw SciFact corpus text is not bundled.

## License

Project-owned material is available for noncommercial learning, research and demonstration under [LICENSE.txt](LICENSE.txt). Commercial use requires written permission. External material remains governed by its own terms.
