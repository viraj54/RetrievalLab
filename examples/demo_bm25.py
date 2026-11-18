
from src.retrieval.bm25_search import search_bm25


queries = [
    "What is the proposed 3D model-aided floor localization system?",
    "What Wi-Fi signals were captured using USRP B210?",
    "What dataset was used for floor localization?",
    "Which machine learning models were evaluated?",
    "What were the floor localization results?",
    "What are the conclusions of the research paper?"
]


for query in queries:
    print("\n" + "=" * 90)
    print("QUERY:", query)
    print("=" * 90)

    results = search_bm25(query, top_k=5)

    for rank, result in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print(f"Score: {result['score']:.4f}")
        print(f"Page: {result.get('page')}")
        print(f"Section: {result.get('section', 'Unknown')}")
        print(f"Chunk ID: {result['chunk_id']}")
        print("Text:", result["text"][:600].replace("\n", " "))
