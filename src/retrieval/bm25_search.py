
import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi


# Path to the existing structure-aware chunk metadata
METADATA_PATH = Path("data/processed/chunks.json")


def tokenize(text):
    """
    Convert text into lowercase tokens.

    Preserve technical terms such as:
    - USRP B210
    - UJIIndoorLoc
    - 1D-CNN
    - Wi-Fi
    - k-NN
    """
    return re.findall(
        r"[a-zA-Z0-9]+(?:[-_/][a-zA-Z0-9]+)*",
        text.lower()
    )


class BM25Search:
    def __init__(self, metadata_path=METADATA_PATH):
        self.metadata_path = Path(metadata_path)

        if not self.metadata_path.exists():
            raise FileNotFoundError(
                f"Chunk metadata not found: {self.metadata_path}"
            )

        # Load the same chunks used by FAISS
        with open(self.metadata_path, "r", encoding="utf-8") as file:
            self.chunks = json.load(file)

        if not self.chunks:
            raise ValueError("No chunks found in metadata.")

        # Tokenize every chunk to create the BM25 corpus
        self.tokenized_corpus = [
            tokenize(chunk["text"])
            for chunk in self.chunks
        ]

        # Build the BM25 index in memory
        self.bm25 = BM25Okapi(self.tokenized_corpus)

        print(
            f"BM25 index initialized with {len(self.chunks)} chunks."
        )

    def search(self, query, top_k=5):
        """
        Retrieve the most relevant chunks using BM25.
        Returns the same metadata structure as dense retrieval,
        with a BM25 score.
        """

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        tokenized_query = tokenize(query)

        if not tokenized_query:
            return []

        # Calculate BM25 relevance scores for all chunks
        scores = self.bm25.get_scores(tokenized_query)

        # Rank chunks by descending BM25 score
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda idx: float(scores[idx]),
            reverse=True
        )

        results = []

        for idx in ranked_indices[:min(top_k, len(self.chunks))]:
            result = self.chunks[idx].copy()
            result["score"] = float(scores[idx])
            result["chunk_id"] = idx
            results.append(result)

        return results


# Initialize once and reuse the index for subsequent queries
_bm25_search = None


def search_bm25(query, top_k=5):
    global _bm25_search

    if _bm25_search is None:
        _bm25_search = BM25Search()

    return _bm25_search.search(query, top_k)
