
import json
import statistics
from pathlib import Path


RAW_DIR = Path("data/benchmarks/scifact/raw")


def load_jsonl(filename):
    path = RAW_DIR / filename

    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


corpus = load_jsonl("corpus.jsonl")
queries = load_jsonl("queries.jsonl")
qrels_train = load_jsonl("qrels_train.jsonl")
qrels_test = load_jsonl("qrels_test.jsonl")


def print_text_statistics(name, records, field):
    lengths = [len(record[field].split()) for record in records]

    print(f"\n{name}")
    print("-" * 50)
    print("Records:", len(records))
    print("Average words:", round(statistics.mean(lengths), 2))
    print("Median words:", statistics.median(lengths))
    print("Minimum words:", min(lengths))
    print("Maximum words:", max(lengths))


print_text_statistics("CORPUS", corpus, "text")
print_text_statistics("QUERIES", queries, "text")


corpus_ids = {str(record["_id"]) for record in corpus}
query_ids = {str(record["_id"]) for record in queries}

train_query_ids = {str(record["query-id"]) for record in qrels_train}
test_query_ids = {str(record["query-id"]) for record in qrels_test}

print("\nID VALIDATION")
print("-" * 50)

print("Unique corpus IDs:", len(corpus_ids))
print("Unique query IDs:", len(query_ids))

print(
    "Train qrels query IDs missing from queries:",
    len(train_query_ids - query_ids)
)
print(
    "Test qrels query IDs missing from queries:",
    len(test_query_ids - query_ids)
)

print(
    "Train qrels document IDs missing from corpus:",
    len({
        str(record["corpus-id"])
        for record in qrels_train
    } - corpus_ids)
)
print(
    "Test qrels document IDs missing from corpus:",
    len({
        str(record["corpus-id"])
        for record in qrels_test
    } - corpus_ids)
)

print("Train/test query ID overlap:", len(train_query_ids & test_query_ids))

print("\nSAMPLE CORPUS RECORD")
print(json.dumps(corpus[0], indent=2, ensure_ascii=False)[:2000])

print("\nSAMPLE QUERY RECORD")
print(json.dumps(queries[0], indent=2, ensure_ascii=False))

print("\nSAMPLE TRAIN QREL")
print(json.dumps(qrels_train[0], indent=2, ensure_ascii=False))



from collections import Counter, defaultdict


def analyze_qrels(name, qrels):
    print(f"\n{name} ANALYSIS")
    print("=" * 55)

    # Count relevance grades
    score_counts = Counter(
        record["score"] for record in qrels
    )

    print("\nRelevance score distribution:")
    for score, count in sorted(score_counts.items()):
        print(f"Score {score}: {count} judgements")

    # Group relevant documents by query
    query_documents = defaultdict(list)

    for record in qrels:
        query_id = str(record["query-id"])
        document_id = str(record["corpus-id"])

        query_documents[query_id].append(document_id)

    document_counts = [
        len(documents)
        for documents in query_documents.values()
    ]

    print("\nQuery coverage:")
    print("Queries with relevance judgements:", len(query_documents))
    print("Total relevance judgements:", len(qrels))
    print("Average relevant documents per query:",
          round(statistics.mean(document_counts), 2))
    print("Minimum relevant documents per query:", min(document_counts))
    print("Maximum relevant documents per query:", max(document_counts))

    print("\nRelevant document count distribution:")
    print(Counter(document_counts).most_common())

    # Check queries without relevance judgements
    all_query_ids = {str(q["_id"]) for q in queries}
    covered_query_ids = set(query_documents)

    uncovered = all_query_ids - covered_query_ids

    print("\nQueries without relevance judgements:", len(uncovered))

    # Show examples
    print("\nSample query-to-document mappings:")

    for query_id in list(query_documents)[:5]:
        print(
            f"Query {query_id} -> "
            f"Documents: {query_documents[query_id]}"
        )


analyze_qrels("TRAIN", qrels_train)
analyze_qrels("TEST", qrels_test)
