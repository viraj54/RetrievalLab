# Architecture

## PDF question answering

`src.ingestion.ingest` reads PDFs from `data/documents/`. PyMuPDF extracts text blocks, coordinates and font information. The structure detector applies heuristics to identify headings/front matter. The section parser groups elements and the chunker preserves section and source metadata.

The default chunking targets 180 words, splits long elements at 260 words and overlaps split pieces by 30 words. This is heuristic layout processing; scanned pages require text/OCR preparation outside this implementation.

`all-MiniLM-L6-v2` embeds normalized text chunks. FAISS `IndexFlatIP` ranks normalized vectors by inner product. `chunks.json` and `faiss.index` must be rebuilt together to preserve positional alignment. Retrieval APIs expose positional chunk IDs.

The command-line QA pipeline uses dense retrieval with three passages by default. `bm25_search.py` provides keyword ranking over the same chunk metadata. `hybrid_search.py` combines dense and BM25 rankings with reciprocal rank fusion, constant 60. These retrievers are callable modules; the CLI is not automatically switched to hybrid search.

The Gemini generator sends the question and retrieved passage text, filenames and page numbers to the configured Google API. It requests context-grounded source references. Returned source metadata are the retrieved candidates; the application does not automatically verify the factual support of every generated citation.

The client is created at generation time. Empty retrieval returns without making a request. Temporary 503/UNAVAILABLE errors are retried at most three times. API errors are displayed by the CLI. Secrets and model ID are read from a local `.env` file.

## SciFact experiments

The benchmark is independent of the PDF index: BGE embeddings, scientific title/abstract passages, FAISS/BM25 candidate retrieval, and parent-document evaluation. Passage hits are collapsed by parent ID. The final supplied 100-candidate script uses a BGE cross-encoder on full parent title/abstract text, with 512-token truncation.

Dense/BM25 hybrid weights 0.7/0.3, 0.8/0.2 and 0.9/0.1 are evaluated on the training query split. Reranked MRR selects the hybrid, with nDCG@10 and MAP@100 tie-breakers. Only the selected hybrid is used on the test split. Here, “train” is a benchmark query split used for configuration selection; these scripts do not fine-tune BGE model weights.

The supplied top-50 variant is preserved as `run_scifact_reranking_top50.py`. The canonical `run_scifact_reranking.py` is the supplied 100-candidate version corresponding to the retained final result schema. They write to the same experiment location: use separate working copies to compare variants without mixing cached output.

Docling chunking scripts are additional experiments, not part of the default PyMuPDF ingestion path. Their extra dependencies are listed separately.
