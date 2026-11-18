
from datasets import load_dataset
from pathlib import Path

OUTPUT_DIR = Path("data/benchmarks/scifact/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

datasets_to_download = {
    "corpus": ("BeIR/scifact", "corpus", "corpus"),
    "queries": ("BeIR/scifact", "queries", "queries"),
    "qrels_train": ("BeIR/scifact-qrels", "default", "train"),
    "qrels_test": ("BeIR/scifact-qrels", "default", "test"),
}

for name, (dataset_id, config, split) in datasets_to_download.items():
    print(f"\nDownloading {name}...")

    dataset = load_dataset(
        dataset_id,
        name=config,
        split=split
    )

    output_path = OUTPUT_DIR / f"{name}.jsonl"
    dataset.to_json(output_path, orient="records", lines=True)

    print(f"Records: {len(dataset):,}")
    print(f"Fields: {dataset.column_names}")
    print(f"Saved to: {output_path}")
