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

INSTRUCTION = (
    "Please summarize and extract the main textual content (skip metadata) "
    "of the document using the original language of the document."
)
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

def partitioned_stream(
    docs: Iterator[Dict],
    partition_index: int,
    num_partitions: int
) -> Iterator[Dict]:
    """
    Yield only those docs whose global index % num_partitions == partition_index.
    """
    for idx, doc in enumerate(docs):
        if idx % num_partitions == partition_index:
            yield doc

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
    requests = [(INSTRUCTION, doc["image"]) for doc in chunk]
    responses = pipe(requests, gen_config)
    for doc, resp in zip(chunk, responses):
        yield (doc["file_name"], resp.text.strip())

def main():
    parser = argparse.ArgumentParser(
        description="Streamed, chunked inference on image dataset (partitioned)"
    )
    parser.add_argument("-d", "--dataset-name",
                        default="nvidia/miracl-vision",
                        help="Dataset name")
    parser.add_argument("-l", "--language",
                        default="en",
                        help="Language subset")
    parser.add_argument("-c", "--chunk-size",
                        type=int,
                        default=128,
                        help="How many images to process per LLM call")
    parser.add_argument("--model-name",
                        default="OpenGVLab/InternVL3-8B",
                        help="vLLM or HF checkpoint")
    parser.add_argument("--output-dir",
                        default="generated_output_miracl_vision_internvl3_8b",
                        help="Where to write the JSON result files")
    parser.add_argument("--num-partitions",
                        type=int,
                        required=True,
                        help="Total number of partitions (GPUs)")
    parser.add_argument("--partition-index",
                        type=int,
                        required=True,
                        help="This process’s partition index (0-based)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = Path(args.output_dir) / f"{args.language}-{args.partition_index}.json"

    # Build stream, then filter to just this partition
    docs_stream = stream_documents(args.dataset_name, args.language)
    docs_stream = partitioned_stream(docs_stream,
                                     args.partition_index,
                                     args.num_partitions)

    pipe = init_llm_pipeline(args.model_name)

    with open(out_path, "w") as f:
        f.write("[\n")
        first = True
        for chunk in chunked_iterator(docs_stream, args.chunk_size):
            for file_name, text in tqdm(
                process_chunk(pipe, chunk),
                desc=f"Partition {args.partition_index} inference",
                total=len(chunk)
            ):
                entry = {"file_name": file_name, "text": text}
                if not first:
                    f.write(",\n")
                else:
                    first = False
                json.dump(entry, f, indent=2)
        f.write("\n]\n")

    print(f"[Partition {args.partition_index}] Done → {out_path}")

if __name__ == "__main__":
    main()
