#!/usr/bin/env python3
"""
Generate text descriptions of ViDoRe document images using vLLM (Qwen2.5-VL).

Outputs a JSON file of (corpus-id, description) pairs per subset.
"""
import argparse
import json
import os
from pathlib import Path
from typing import List, Tuple

from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

INSTRUCTION = (
    "Provide a comprehensive description of the document in the image in English. "
    "Begin with a summary, then follow with details. "
    "Extract all visible text and numerical values from the document."
)

ResultTuple = Tuple[str, str]


def load_documents(subset: str):
    """Load (corpus-id, image) pairs from a ViDoRe HuggingFace dataset."""
    ds = load_dataset(subset, "corpus", split="test")
    return [{"corpus-id": row["corpus-id"], "image": row["image"]} for row in ds]


def init_vllm_model(model_name: str) -> Tuple[LLM, AutoProcessor]:
    """Instantiate vLLM model and processor."""
    llm = LLM(
        model=model_name,
        skip_tokenizer_init=True,
        task="generate",
        max_model_len=20000,
        trust_remote_code=True,
        tensor_parallel_size=1,
    )
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    return llm, processor


def batch_generate(
    llm: LLM,
    processor: AutoProcessor,
    documents: list,
    batch_size: int,
) -> List[ResultTuple]:
    """Generate descriptions in batches using vLLM."""
    params = SamplingParams(
        temperature=0,
        top_p=1.0,
        repetition_penalty=1.05,
        max_tokens=10000,
    )
    results: List[ResultTuple] = []

    for i in tqdm(range(0, len(documents), batch_size), desc="vLLM"):
        batch = documents[i : i + batch_size]
        requests = []
        for row in batch:
            msg = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": "[image_place_holder]"},
                    {"type": "text", "text": INSTRUCTION},
                ],
            }]
            prompt = processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            requests.append({"prompt": prompt, "multi_modal_data": {"image": row["image"]}})
        responses = llm.generate(requests, params)
        for doc, resp in zip(batch, responses):
            results.append((doc["corpus-id"], resp.outputs[0].text.strip()))
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Generate document descriptions for ViDoRe using vLLM (Qwen2.5-VL)"
    )
    parser.add_argument("-s", "--subset", required=True, help="ViDoRe dataset subset")
    parser.add_argument("-b", "--batch-size", type=int, default=2, help="Batch size")
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-VL-7B-Instruct-AWQ",
                        help="HuggingFace model checkpoint")
    parser.add_argument("--output-dir", default="generated_output_vidore",
                        help="Directory to save JSON results")
    args = parser.parse_args()

    documents = load_documents(args.subset)
    os.makedirs(args.output_dir, exist_ok=True)
    output_file = Path(args.output_dir) / f"{args.subset.replace('/', '_')}.json"

    llm, processor = init_vllm_model(args.model_name)
    results = batch_generate(llm, processor, documents, args.batch_size)

    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Done -> {output_file}")


if __name__ == "__main__":
    main()
