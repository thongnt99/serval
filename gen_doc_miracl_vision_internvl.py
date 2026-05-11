#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path
from itertools import islice
from typing import Iterator, Tuple, Dict

from datasets import load_dataset
from tqdm import tqdm
from lmdeploy import pipeline, TurbomindEngineConfig, GenerationConfig, ChatTemplateConfig

INSTRUCTION = "Extract all text and numerical values from the image:"
ResultTuple = Tuple[str, str]

def stream_documents(
    dataset_name: str = "nvidia/miracl-vision",
    language: str = "en"
) -> Iterator[Dict]:
    """
    Stream (file_name, image) dicts one by one, to avoid loading all images at once.
    """
    ds = load_dataset(dataset_name,
                      f"images-{language}",
                      split="default",
                      streaming=True)
    for row in ds:
        yield {"file_name": row["file_name"], "image": row["image"]}

def init_llm_pipeline(model_name: str):
    """Instantiate vLLM model and processor from a checkpoint."""
    return pipeline(
        model_name,
        backend_config=TurbomindEngineConfig(session_len=16384, tp=1),
        chat_template_config=ChatTemplateConfig(model_name='internvl2_5')
    )

def chunked_iterator(iterator: Iterator, chunk_size: int):
    """
    Yield lists of up to `chunk_size` items from `iterator`.
    """
    it = iter(iterator)
    while True:
        chunk = list(islice(it, chunk_size))
        if not chunk:
            break
        yield chunk

def process_chunk(
    pipe,
    chunk: Iterator[Dict]
) -> Iterator[ResultTuple]:
    """
    Send one chunk of documents to the LLM and yield (file_name, generated_text).
    """
    gen_config = GenerationConfig(
        top_k=40, top_p=0.8, temperature=0.8,
        max_new_tokens=5000, random_seed=42
    )
    # build requests
    requests = [(INSTRUCTION, doc["image"]) for doc in chunk]
    responses = pipe(requests, gen_config)
    for doc, resp in zip(chunk, responses):
        yield (doc["file_name"], resp.text.strip())

def main():
    parser = argparse.ArgumentParser(
        description="Streamed, chunked inference on image dataset"
    )
    parser.add_argument(
        "-d", "--dataset-name",
        default="nvidia/miracl-vision",
        help="Dataset name"
    )
    parser.add_argument(
        "-l", "--language",
        default="en",
        help="Language subset"
    )
    parser.add_argument(
        "-c", "--chunk-size",
        type=int,
        default=128,
        help="How many images to process per LLM call"
    )
    parser.add_argument(
        "--model-name",
        default="OpenGVLab/InternVL3-2B",
        help="vLLM or HF checkpoint"
    )
    parser.add_argument(
        "--output-dir",
        default="generated_output_miracl_vision_internvl3_2b",
        help="Where to write the single JSON result file"
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    output_file = Path(args.output_dir) / f"{args.language.replace('/','_')}.json"

    pipe = init_llm_pipeline(args.model_name)
    docs_stream = stream_documents(args.dataset_name, args.language)

    # Open file and write as a JSON array, streaming each item
    with open(output_file, "w") as f:
        f.write("[\n")
        first = True

        # Process in chunks
        for chunk in chunked_iterator(docs_stream, args.chunk_size):
            # run LLM on this chunk
            for file_name, text in tqdm(
                process_chunk(pipe, chunk),
                desc="LLM inference",
                total=len(chunk)
            ):
                entry = {"file_name": file_name, "text": text}
                # comma for all but the first item
                if not first:
                    f.write(",\n")
                else:
                    first = False
                json.dump(entry, f, indent=2)

        f.write("\n]\n")

    print(f"Done → {output_file}")

if __name__ == "__main__":
    main()