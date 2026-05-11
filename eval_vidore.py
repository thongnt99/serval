"""
Evaluate text retrievers on ViDoRe-v2 benchmarks.

Uses VLM-generated document descriptions (JSON files) as the corpus,
loads queries/qrels from HuggingFace, and scores with various text retrievers.
"""
import argparse
import json
import os
from collections import defaultdict

from datasets import load_dataset

from retrieval_scorers import (
    RETRIEVER_REGISTRY,
    clear_encoder_cache,
    run_retriever,
)


def load_text_documents(gen_dir, subset):
    """Load generated text descriptions from a JSON file."""
    data_path = os.path.join(gen_dir, f"{subset.replace('/', '_')}.json")
    documents = json.load(open(data_path, "r"))
    return dict(documents)


def evaluate_subset(subset, gen_dir, model_name):
    """Evaluate a single ViDoRe subset with the specified retriever."""
    queries_ds = load_dataset(subset, "queries", split="test")
    queries = dict(zip(queries_ds["query-id"], queries_ds["query"]))

    qrels = defaultdict(dict)
    qrels_ds = load_dataset(subset, "qrels", split="test")
    for query_id, corpus_id, score in zip(
        qrels_ds["query-id"], qrels_ds["corpus-id"], qrels_ds["score"]
    ):
        qrels[str(query_id)][str(corpus_id)] = score

    documents = load_text_documents(gen_dir, subset)
    return run_retriever(model_name, queries, documents, qrels)


VIDORE_SUBSETS = [
    "vidore/synthetic_mit_biomedical_tissue_interactions_unfiltered",
    "vidore/synthetic_economics_macro_economy_2024_filtered_v1.0",
    "vidore/restaurant_esg_reports_beir",
    "vidore/synthetic_rse_restaurant_filtered_v1.0",
    "vidore/synthetic_axa_filtered_v1.0",
    "vidore/synthetic_rse_restaurant_filtered_v1.0_multilingual",
    "vidore/synthetic_mit_biomedical_tissue_interactions_unfiltered_multilingual",
    "vidore/synthetics_economics_macro_economy_2024_filtered_v1.0_multilingual",
    "vidore/synthetic_axa_filtered_v1.0_multilingual",
]


def main():
    parser = argparse.ArgumentParser(description="Evaluate text retrievers on ViDoRe-v2")
    parser.add_argument(
        "--gen-dir", required=True,
        help="Directory containing generated document descriptions (JSON files)",
    )
    parser.add_argument(
        "--models", nargs="+", default=list(RETRIEVER_REGISTRY.keys()),
        help=f"Retriever model(s) to evaluate. Choices: {list(RETRIEVER_REGISTRY.keys())}",
    )
    parser.add_argument(
        "--subsets", nargs="+", default=VIDORE_SUBSETS,
        help="ViDoRe subset(s) to evaluate on",
    )
    parser.add_argument(
        "--output-file", default="evaluation_results_vidore.json",
        help="Path to save evaluation results",
    )
    args = parser.parse_args()

    results = []

    for model_name in args.models:
        print(f"\n{'='*60}")
        print(f"EVALUATING: {model_name}")
        print(f"{'='*60}")

        clear_encoder_cache()

        for subset in args.subsets:
            print(f"\n  Subset: {subset}")
            metrics = evaluate_subset(subset, args.gen_dir, model_name)
            metrics_dict = {str(k): v for k, v in metrics.items()}
            results.append({
                "gen_dir": args.gen_dir,
                "subset": subset,
                "text_encoder": model_name,
                "metrics": metrics_dict,
            })

            with open(args.output_file, "w") as f:
                json.dump(results, f, indent=2)

        clear_encoder_cache()

    print(f"\nResults saved to {args.output_file}")


if __name__ == "__main__":
    main()
