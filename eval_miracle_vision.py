"""
Evaluate text retrievers on MIRACL-Vision benchmarks.

Uses VLM-generated document descriptions (JSON files) as the corpus,
loads queries/qrels from nvidia/miracl-vision on HuggingFace,
and scores with various text retrievers.
"""
import argparse
import json
import os
from collections import defaultdict

from datasets import load_dataset
from tqdm import tqdm

from retrieval_scorers import (
    RETRIEVER_REGISTRY,
    clear_encoder_cache,
    run_retriever,
)


def load_text_documents(gen_dir, subset):
    """
    Load generated text descriptions and map image IDs to MIRACL doc IDs.

    The JSON contains [{file_name, text}, ...] or [[file_name, text], ...].
    We map these to MIRACL corpus doc IDs via the nvidia/miracl-vision dataset.
    """
    data_path = os.path.join(gen_dir, f"{subset.replace('/', '_')}.json")
    imagetext_data = json.load(open(data_path, "r"))

    img2text = {}
    for item in imagetext_data:
        if isinstance(item, list):
            img2text[item[0]] = item[1]
        else:
            img2text[item["file_name"]] = item["text"]

    dataset = load_dataset("nvidia/miracl-vision", f"corpus-{subset}", split="default")
    docs = {}
    for row in tqdm(dataset, desc=f"Loading MIRACL docs ({subset})"):
        docs[row["_id"]] = img2text[row["image_id"]]
    return docs


def evaluate_subset(subset, gen_dir, model_name):
    """Evaluate a single MIRACL-Vision language subset with the specified retriever."""
    queries_ds = load_dataset("nvidia/miracl-vision", f"queries-{subset}", split="default")
    queries = dict(zip(queries_ds["_id"], queries_ds["text"]))

    qrels = defaultdict(dict)
    qrels_ds = load_dataset("nvidia/miracl-vision", f"qrels-{subset}", split="default")
    for query_id, corpus_id, score in zip(
        qrels_ds["query-id"], qrels_ds["corpus-id"], qrels_ds["score"]
    ):
        qrels[str(query_id)][str(corpus_id)] = score

    documents = load_text_documents(gen_dir, subset)
    return run_retriever(model_name, queries, documents, qrels)


MIRACL_LANGUAGES = ["en", "de", "zh", "fr", "th", "ar", "yo", "sw", "id"]


def main():
    parser = argparse.ArgumentParser(description="Evaluate text retrievers on MIRACL-Vision")
    parser.add_argument(
        "--gen-dir", required=True,
        help="Directory containing generated document descriptions (JSON files)",
    )
    parser.add_argument(
        "--models", nargs="+", default=list(RETRIEVER_REGISTRY.keys()),
        help=f"Retriever model(s) to evaluate. Choices: {list(RETRIEVER_REGISTRY.keys())}",
    )
    parser.add_argument(
        "--languages", nargs="+", default=MIRACL_LANGUAGES,
        help="MIRACL-Vision language(s) to evaluate on",
    )
    parser.add_argument(
        "--output-file", default="evaluation_results_miracl.json",
        help="Path to save evaluation results",
    )
    args = parser.parse_args()

    results = []

    for model_name in args.models:
        print(f"\n{'='*60}")
        print(f"EVALUATING: {model_name}")
        print(f"{'='*60}")

        clear_encoder_cache()

        for lang in args.languages:
            print(f"\n  Language: {lang}")
            metrics = evaluate_subset(lang, args.gen_dir, model_name)
            metrics_dict = {str(k): v for k, v in metrics.items()}
            results.append({
                "gen_dir": args.gen_dir,
                "language": lang,
                "text_encoder": model_name,
                "metrics": metrics_dict,
            })

            with open(args.output_file, "w") as f:
                json.dump(results, f, indent=2)

        clear_encoder_cache()

    print(f"\nResults saved to {args.output_file}")


if __name__ == "__main__":
    main()
