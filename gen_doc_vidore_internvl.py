#!/usr/bin/env python3
"""
Generate text descriptions of ViDoRe document images using lmdeploy (InternVL3).

Outputs a JSON file of (corpus-id, description) pairs per subset.
"""
import argparse
import json
import os
from pathlib import Path
from typing import List, Tuple

from datasets import load_dataset
from tqdm import tqdm
from lmdeploy import pipeline, TurbomindEngineConfig, GenerationConfig, ChatTemplateConfig

INSTRUCTION = (
    "Provide a comprehensive description of the document in the image and "
    "extract all visible text and numerical values from the document."
)

ResultTuple = Tuple[str, str]


def load_documents(subset: str):
    """Load (corpus-id, image) pairs from a ViDoRe HuggingFace dataset."""
    ds = load_dataset(subset, "corpus", split="test")
    return [{"corpus-id": row["corpus-id"], "image": row["image"]} for row in ds]


def init_llm_pipeline(model_name: str):
    """Instantiate lmdeploy pipeline for InternVL3."""
    return pipeline(
        model_name,
        backend_config=TurbomindEngineConfig(session_len=16384, tp=1),
        chat_template_config=ChatTemplateConfig(model_name="internvl2_5"),
    )


def batch_generate(pipe, documents: list, batch_size: int) -> List[ResultTuple]:
    """Generate descriptions in batches using lmdeploy."""
    gen_config = GenerationConfig(
        top_k=40, top_p=0.8, temperature=0.8,
        max_new_tokens=5000, random_seed=42,
    )
    results: List[ResultTuple] = []

    for i in tqdm(range(0, len(documents), batch_size), desc="lmdeploy"):
        batch = documents[i : i + batch_size]
        requests = [(INSTRUCTION, row["image"]) for row in batch]
        responses = pipe(requests, gen_config)
        for doc, resp in zip(batch, responses):
            results.append((doc["corpus-id"], resp.text.strip()))
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Generate document descriptions for ViDoRe using lmdeploy (InternVL3)"
    )
    parser.add_argument("-s", "--subset", required=True, help="ViDoRe dataset subset")
    parser.add_argument("-b", "--batch-size", type=int, default=256, help="Batch size")
    parser.add_argument("--model-name", default="OpenGVLab/InternVL3-2B",
                        help="HuggingFace model checkpoint")
    parser.add_argument("--output-dir", default="generated_output_vidore_internvl",
                        help="Directory to save JSON results")
    args = parser.parse_args()

    documents = load_documents(args.subset)
    os.makedirs(args.output_dir, exist_ok=True)
    output_file = Path(args.output_dir) / f"{args.subset.replace('/', '_')}.json"

    pipe = init_llm_pipeline(args.model_name)
    results = batch_generate(pipe, documents, args.batch_size)

    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Done -> {output_file}")


if __name__ == "__main__":
    main()
