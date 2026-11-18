
import csv
import json
import statistics
from pathlib import Path

from src.retrieval.search_index import search_documents
from src.retrieval.bm25_search import search_bm25
from src.retrieval.hybrid_search import search_hybrid

from evaluation.metrics import evaluate_retrieval


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

GROUND_TRUTH_PATH = PROJECT_ROOT / "evaluation" / "ground_truth.json"
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"

K_VALUES = (1, 3, 5)

DENSE_CANDIDATES = 10
BM25_CANDIDATES = 10
HYBRID_TOP_K = 10


# --------------------------------------------------
# LOAD GROUND TRUTH
# --------------------------------------------------

def load_ground_truth():
    if not GROUND_TRUTH_PATH.exists():
        raise FileNotFoundError(
            "Create evaluation/ground_truth.json using ground_truth.example.json and label the relevant chunks from your own index."
        )
    with open(GROUND_TRUTH_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    questions = dataset["questions"]

    if not questions:
        raise ValueError("Ground-truth dataset contains no questions.")

    for question in questions:
        if not question.get("relevant_chunk_ids"):
            raise ValueError(
                f"No relevant chunk IDs defined for {question['id']}"
            )

    return questions


# --------------------------------------------------
# RETRIEVAL METHODS
# --------------------------------------------------

def run_dense_retrieval(query):
    return search_documents(
        query,
        top_k=DENSE_CANDIDATES
    )


def run_bm25_retrieval(query):
    return search_bm25(
        query,
        top_k=BM25_CANDIDATES
    )


def run_hybrid_retrieval(query):
    return search_hybrid(
        query,
        top_k=HYBRID_TOP_K,
        dense_k=DENSE_CANDIDATES,
        bm25_k=BM25_CANDIDATES
    )


# --------------------------------------------------
# EXTRACT CHUNK IDS
# --------------------------------------------------

def extract_chunk_ids(results):
    """
    Extract unique chunk IDs while preserving ranking order.
    """
    chunk_ids = []
    seen = set()

    for result in results:
        chunk_id = int(result["chunk_id"])

        if chunk_id not in seen:
            chunk_ids.append(chunk_id)
            seen.add(chunk_id)

    return chunk_ids


# --------------------------------------------------
# RUN ONE RETRIEVAL METHOD
# --------------------------------------------------

def evaluate_method(method_name, retrieval_function, question):
    query = question["question"]
    relevant_ids = question["relevant_chunk_ids"]

    retrieved_results = retrieval_function(query)
    retrieved_ids = extract_chunk_ids(retrieved_results)

    metrics = evaluate_retrieval(
        retrieved_ids,
        relevant_ids,
        K_VALUES
    )

    return {
        "question_id": question["id"],
        "question": query,
        "method": method_name,
        "relevant_chunk_ids": relevant_ids,
        "retrieved_chunk_ids": retrieved_ids,
        "metrics": metrics
    }


# --------------------------------------------------
# RUN COMPLETE EVALUATION
# --------------------------------------------------

def run_evaluation():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    questions = load_ground_truth()

    retrieval_methods = {
        "Dense": run_dense_retrieval,
        "BM25": run_bm25_retrieval,
        "Hybrid": run_hybrid_retrieval
    }

    all_results = []

    total = len(questions) * len(retrieval_methods)
    completed = 0

    print("\nStarting RetrievalLab retrieval evaluation")
    print("=" * 65)

    for question in questions:
        print(f"\n{question['id']}: {question['question']}")

        for method_name, retrieval_function in retrieval_methods.items():
            result = evaluate_method(
                method_name,
                retrieval_function,
                question
            )

            all_results.append(result)
            completed += 1

            print(
                f"  {method_name:<8} "
                f"Top-5: {result['retrieved_chunk_ids'][:5]}"
            )

            print(
                f"           "
                f"Precision@5: "
                f"{result['metrics']['Precision@5']:.3f} | "
                f"Recall@5: "
                f"{result['metrics']['Recall@5']:.3f} | "
                f"MRR: "
                f"{result['metrics']['MRR']:.3f}"
            )

        print(f"Progress: {completed}/{total}")

    # Save detailed results
    save_detailed_results(all_results)

    # Calculate and save aggregate results
    summary = calculate_summary(all_results)

    save_summary(summary)

    print_summary(summary)

    print("\nEvaluation completed successfully.")


# --------------------------------------------------
# SAVE PER-QUESTION RESULTS
# --------------------------------------------------

def save_detailed_results(all_results):
    output_path = RESULTS_DIR / "per_query_results.csv"

    fieldnames = [
        "question_id",
        "question",
        "method",
        "relevant_chunk_ids",
        "retrieved_chunk_ids",
        "MRR"
    ]

    for k in K_VALUES:
        fieldnames.extend([
            f"Precision@{k}",
            f"Recall@{k}",
            f"HitRate@{k}",
            f"nDCG@{k}"
        ])

    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for result in all_results:
            row = {
                "question_id": result["question_id"],
                "question": result["question"],
                "method": result["method"],
                "relevant_chunk_ids": json.dumps(
                    result["relevant_chunk_ids"]
                ),
                "retrieved_chunk_ids": json.dumps(
                    result["retrieved_chunk_ids"]
                ),
                "MRR": result["metrics"]["MRR"]
            }

            row.update(result["metrics"])
            writer.writerow(row)

    print(f"\nDetailed results saved: {output_path}")


# --------------------------------------------------
# AGGREGATE METRICS
# --------------------------------------------------

def calculate_summary(all_results):
    summary = {}

    methods = sorted({
        result["method"]
        for result in all_results
    })

    for method in methods:
        method_results = [
            result for result in all_results
            if result["method"] == method
        ]

        metric_names = method_results[0]["metrics"].keys()

        summary[method] = {}

        for metric_name in metric_names:
            values = [
                result["metrics"][metric_name]
                for result in method_results
            ]

            summary[method][metric_name] = round(
                statistics.mean(values), 4
            )

    return summary


# --------------------------------------------------
# SAVE SUMMARY
# --------------------------------------------------

def save_summary(summary):
    output_path = RESULTS_DIR / "summary.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print(f"Summary saved: {output_path}")


# --------------------------------------------------
# PRINT COMPARISON
# --------------------------------------------------

def print_summary(summary):
    print("\n")
    print("=" * 75)
    print("RETRIEVALLAB RETRIEVAL EVALUATION SUMMARY")
    print("=" * 75)

    selected_metrics = [
        "Precision@5",
        "Recall@5",
        "HitRate@5",
        "MRR",
        "nDCG@5"
    ]

    header = f"{'Method':<12}"

    for metric in selected_metrics:
        header += f"{metric:>13}"

    print(header)
    print("-" * 75)

    for method, metrics in summary.items():
        row = f"{method:<12}"

        for metric in selected_metrics:
            row += f"{metrics[metric]:>13.4f}"

        print(row)

    print("=" * 75)


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    run_evaluation()
