
from src.retrieval.hybrid_search import search_hybrid

queries = [
    "What is the proposed 3D model-aided floor localization system?",
    "What Wi-Fi signals were captured using USRP B210?",
    "What dataset was used for floor localization?",
    "Which machine learning models were evaluated?",
    "What were the floor localization results?",
    "What are the conclusions of the research paper?"
]

for query in queries:
    print("\n" + "=" * 100)
    print("QUERY:", query)
    print("=" * 100)

    results = search_hybrid(
        query,
        top_k=5,
        dense_k=10,
        bm25_k=10
    )

    for rank, result in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"RRF Score: {result['rrf_score']:.6f}")
        print(f"Dense Rank: {result['dense_rank']}")
        print(f"BM25 Rank: {result['bm25_rank']}")
        print(f"Dense Score: {result['dense_score']}")
        print(f"BM25 Score: {result['bm25_score']}")
        print(
            "Text:",
            result["text"][:600].replace("\n", " ")
        )
