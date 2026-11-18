
from src.retrieval.search_index import search_documents
from src.generation.answer_generator import generate_answer


def ask_question(question, top_k=3):

    print("\nSearching documents...")

    # STEP 1: Retrieve relevant chunks
    retrieved_chunks = search_documents(
        question,
        top_k=top_k
    )

    print(f"Retrieved {len(retrieved_chunks)} passages.")

    print("\n========== RETRIEVED PASSAGES ==========")

    for i, chunk in enumerate(retrieved_chunks, start=1):
        print(f"\n--- Passage {i} ---")
        print("Document:", chunk.get("source"))
        print("Page:", chunk.get("page"))
        print("Score:", chunk.get("score"))
        print("Text:", chunk.get("text"))

    print("\n========================================")
    
    # STEP 2: Generate answer using retrieved context
    print("\nGenerating answer...")

    result = generate_answer(
        question,
        retrieved_chunks
    )

    return result


if __name__ == "__main__":

    print("=" * 60)
    print("                 RETRIEVALLAB")
    print("       Document Question Answering")
    print("=" * 60)

    while True:

        question = input("\nAsk a question (or type 'exit'): ")

        if question.lower().strip() == "exit":
            print("Exiting RetrievalLab.")
            break

        if not question.strip():
            continue

        try:

            result = ask_question(question)

            print("\n" + "=" * 60)
            print("ANSWER")
            print("=" * 60)

            print(result["answer"])

            print("\n" + "=" * 60)
            print("SOURCE REFERENCES")
            print("=" * 60)

            for i, source in enumerate(result["sources"], start=1):
                print(f"\n[Source {i}]")
                print(f"Document: {source.get('source', 'Unknown')}")
                print(f"Page: {source.get('page', 'Unknown')}")
                print(f"Chunk ID: {source.get('chunk_id', 'Unknown')}")
                print(f"Similarity Score: {source.get('score', 'N/A')}")

        except Exception as error:

            print(f"\nError: {error}")
