
from datasets import get_dataset_config_names, get_dataset_split_names


DATASETS = {
    "BeIR/scifact": "Corpus and queries",
    "BeIR/scifact-qrels": "Relevance judgments",
}


def inspect_dataset(dataset_id, description):
    print("\n" + "=" * 65)
    print(f"DATASET: {dataset_id}")
    print(f"PURPOSE: {description}")
    print("=" * 65)

    try:
        configs = get_dataset_config_names(dataset_id)
        print("\nAvailable configurations:", configs)

        for config in configs:
            splits = get_dataset_split_names(
                dataset_id,
                config_name=config
            )
            print(f"\nConfiguration: {config}")
            print("Available splits:", splits)

    except Exception as error:
        print(f"Could not inspect dataset: {error}")


if __name__ == "__main__":
    for dataset_id, description in DATASETS.items():
        inspect_dataset(dataset_id, description)
