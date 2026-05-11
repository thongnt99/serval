"""
Shared retrieval scoring functions for SERVAL evaluation.

Provides BM25, SPLADE, dense embedding (mE5, SFR, inf-retriever) scorers
and an ir_measures-based evaluation wrapper.
"""
import json
import os
from collections import defaultdict
from contextlib import nullcontext

import bm25s
import numpy as np
import Stemmer
import torch
import torch.nn.functional as F
import torch.amp as amp
from transformers import AutoTokenizer, AutoModel, AutoModelForMaskedLM
import ir_measures
from ir_measures import nDCG, R

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEFAULT_METRICS = [nDCG@1, nDCG@5, nDCG@10, nDCG@100, R@1, R@5, R@10, R@100]

# Cache for loaded tokenizer/model pairs
_encoders: dict = {}


def get_encoder(name, model_cls=AutoModel, tokenizer_cls=AutoTokenizer, **kwargs):
    """Load and cache a tokenizer + model pair."""
    if name not in _encoders:
        tok = tokenizer_cls.from_pretrained(name)
        mdl = model_cls.from_pretrained(name, **kwargs).to(DEVICE)
        mdl.eval()
        if DEVICE.type == "cuda":
            mdl.half()
        _encoders[name] = (tok, mdl)
    return _encoders[name]


def clear_encoder_cache():
    """Free all cached models and clear GPU memory."""
    _encoders.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# IR-measures evaluation wrapper
# ---------------------------------------------------------------------------
def evaluate(run, qrels, metrics=None):
    """Compute aggregated + per-query IR metrics."""
    if metrics is None:
        metrics = DEFAULT_METRICS
    res_aggregated = ir_measures.calc_aggregate(metrics, qrels, run)
    res_per_query = {}
    for m in ir_measures.iter_calc([nDCG@5], qrels, run):
        res_per_query[m.query_id] = m.value
    return res_aggregated, res_per_query


# ---------------------------------------------------------------------------
# BM25 scorer (grid-searches k1/b for best nDCG)
# ---------------------------------------------------------------------------
def bm25_score(queries, documents, qrels, metrics=None):
    if metrics is None:
        metrics = DEFAULT_METRICS

    stemmer = Stemmer.Stemmer("english")
    doc_ids = [str(d) for d in documents.keys()]
    doc_texts = list(documents.values())
    query_ids = [str(q) for q in queries.keys()]
    query_texts = list(queries.values())

    doc_tokens = bm25s.tokenize(doc_texts, stopwords="en", stemmer=stemmer)

    k1_values = np.linspace(0.5, 3.0, 16)
    b_values = np.linspace(0.2, 1.0, 9)
    best_ndcg = 0
    best_res = None
    best_param = None

    for k1 in k1_values:
        for b in b_values:
            retriever = bm25s.BM25(method="robertson", k1=k1, b=b)
            retriever.index(doc_tokens)

            q_toks = bm25s.tokenize(query_texts, stopwords="en", stemmer=stemmer)
            res, scores = retriever.retrieve(q_toks, k=100)

            run = defaultdict(dict)
            for idx in range(len(queries)):
                for j in range(res.shape[1]):
                    run[query_ids[idx]][doc_ids[res[idx, j]]] = scores[idx, j].item()

            eval_res, _ = evaluate(run, qrels, metrics)
            if sum(eval_res.values()) > best_ndcg:
                best_ndcg = sum(eval_res.values())
                best_res = eval_res
                best_param = (k1, b)
                print(f"BM25 new best (k1={k1:.2f}, b={b:.2f}): "
                      + ", ".join(f"{m}={best_res[m]:.3f}" for m in metrics))

    print(f"BM25 best params: k1={best_param[0]:.2f}, b={best_param[1]:.2f}")
    return best_res


# ---------------------------------------------------------------------------
# Text chunking utility
# ---------------------------------------------------------------------------
def chunk_text(text, tokenizer, max_length=128, stride=128):
    """Split a long text into overlapping token-level passages."""
    inputs = tokenizer(
        text,
        return_overflowing_tokens=True,
        truncation=True,
        max_length=max_length,
        stride=stride,
    )
    return [tokenizer.decode(ids, skip_special_tokens=True) for ids in inputs["input_ids"]]


# ---------------------------------------------------------------------------
# SPLADE scorer (max-passage aggregation)
# ---------------------------------------------------------------------------
def splade_score(
    queries,
    documents,
    qrels,
    metrics=None,
    model_checkpoint="naver/splade-v3",
    max_passage_len=512,
    passage_stride=0,
    batch_size=32,
):
    if metrics is None:
        metrics = DEFAULT_METRICS

    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
    model = AutoModelForMaskedLM.from_pretrained(model_checkpoint)
    model.to(DEVICE).eval()

    def embed(texts):
        all_embs = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            inputs = tokenizer(batch, padding=True, truncation=True, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                logits = model(**inputs, return_dict=True).logits
            reps = torch.log1p(F.relu(logits)) * inputs["attention_mask"][..., None]
            pooled = reps.max(dim=1).values
            all_embs.append(pooled.cpu())
        return torch.cat(all_embs, dim=0)

    q_ids, q_texts = zip(*queries.items())
    print(f"SPLADE: embedding {len(q_texts)} queries...")
    q_embs = embed(list(q_texts))

    passage_texts = []
    passage_to_doc = []
    for doc_id, doc_text in documents.items():
        chunks = chunk_text(doc_text, tokenizer, max_length=max_passage_len, stride=passage_stride)
        for chunk in chunks:
            passage_texts.append(chunk)
            passage_to_doc.append(doc_id)

    print(f"SPLADE: embedding {len(passage_texts)} passages from {len(documents)} documents...")
    p_embs = embed(passage_texts)

    sims_qp = q_embs @ p_embs.t()

    run = defaultdict(dict)
    for qi, qid in enumerate(q_ids):
        best_scores = {}
        for pi, doc_id in enumerate(passage_to_doc):
            doc_id = str(doc_id)
            score = float(sims_qp[qi, pi].item())
            if doc_id not in best_scores or score > best_scores[doc_id]:
                best_scores[doc_id] = score
        run[str(qid)] = best_scores

    aggregated, _ = evaluate(run, qrels, metrics)
    return aggregated


# ---------------------------------------------------------------------------
# Dense embedding scorer (supports mE5, SFR, inf-retriever, etc.)
# ---------------------------------------------------------------------------
def dense_score(
    queries,
    documents,
    qrels,
    metrics=None,
    checkpoint="infly/inf-retriever-v1",
    query_prefix="Instruct: Retrieve documents that contain answers to the given query \nQuery: ",
    doc_prefix="",
    pool="last",
    batch_size=32,
    max_query_len=2048,
    max_doc_len=2048,
):
    """
    Generic dense retriever scorer.

    Works with any HuggingFace encoder model. Supports last-token and mean pooling.
    """
    if metrics is None:
        metrics = DEFAULT_METRICS

    tok, mdl = get_encoder(checkpoint)

    def embed_texts(texts, max_len):
        embs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            inp = tok(batch, max_length=max_len, padding=True, truncation=True, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                ctx = amp.autocast("cuda") if DEVICE.type == "cuda" else nullcontext()
                with ctx:
                    out = mdl(**inp)
            attention_mask = inp["attention_mask"]
            if pool == "mean":
                last_hidden = out.last_hidden_state.masked_fill(~attention_mask[..., None].bool(), 0.0)
                emb = last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]
            elif pool == "last":
                left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
                if left_padding:
                    emb = out.last_hidden_state[:, -1]
                else:
                    sequence_lengths = attention_mask.sum(dim=1) - 1
                    emb = out.last_hidden_state[
                        torch.arange(attention_mask.shape[0], device=out.last_hidden_state.device),
                        sequence_lengths,
                    ]
            else:
                raise ValueError(f"Unknown pooling method: {pool}")
            normed = F.normalize(emb, p=2, dim=1).cpu()
            embs.append(normed)
        return torch.cat(embs, dim=0)

    q_ids, q_texts = zip(*queries.items())
    q_inputs = [f"{query_prefix}{q}" for q in q_texts]
    d_ids, d_texts = zip(*documents.items())
    d_inputs = [f"{doc_prefix}{d}" for d in d_texts]

    print(f"Dense ({checkpoint}): embedding {len(q_ids)} queries...")
    q_embs = embed_texts(q_inputs, max_query_len)
    print(f"Dense ({checkpoint}): embedding {len(d_ids)} documents...")
    d_embs = embed_texts(d_inputs, max_doc_len)

    sims = q_embs @ d_embs.t()
    run = defaultdict(dict)
    for qi, qid in enumerate(q_ids):
        for di, did in enumerate(d_ids):
            run[str(qid)][str(did)] = float(sims[qi, di].item())

    eval_res, _ = evaluate(run, qrels, metrics)
    return eval_res


# ---------------------------------------------------------------------------
# Retriever registry: maps short names to scorer + config
# ---------------------------------------------------------------------------
RETRIEVER_REGISTRY = {
    "bm25": {
        "scorer": bm25_score,
    },
    "splade": {
        "scorer": splade_score,
        "checkpoint": "naver/splade-v3",
    },
    "os1": {
        "scorer": splade_score,
        "checkpoint": "opensearch-project/opensearch-neural-sparse-encoding-v1",
    },
    "me5_base": {
        "scorer": dense_score,
        "checkpoint": "intfloat/multilingual-e5-base",
        "query_prefix": "query: ",
        "doc_prefix": "passage: ",
        "pool": "mean",
        "max_query_len": 512,
        "max_doc_len": 512,
    },
    "me5_large": {
        "scorer": dense_score,
        "checkpoint": "intfloat/multilingual-e5-large",
        "query_prefix": "query: ",
        "doc_prefix": "passage: ",
        "pool": "mean",
        "max_query_len": 512,
        "max_doc_len": 512,
    },
    "sfr": {
        "scorer": dense_score,
        "checkpoint": "Salesforce/SFR-Embedding-Mistral",
        "query_prefix": "Instruct: Retrieve documents that contain answers to the given query \nQuery: ",
        "doc_prefix": "",
        "pool": "last",
        "max_query_len": 512,
        "max_doc_len": 10000,
    },
    "inf_small": {
        "scorer": dense_score,
        "checkpoint": "infly/inf-retriever-v1-1.5b",
    },
    "inf": {
        "scorer": dense_score,
        "checkpoint": "infly/inf-retriever-v1",
    },
}


def run_retriever(model_name, queries, documents, qrels, metrics=None):
    """Dispatch to the appropriate scorer via the registry."""
    if model_name not in RETRIEVER_REGISTRY:
        raise ValueError(
            f"Unknown retriever: {model_name}. "
            f"Choose from: {list(RETRIEVER_REGISTRY.keys())}"
        )
    config = {k: v for k, v in RETRIEVER_REGISTRY[model_name].items() if k != "scorer"}
    scorer = RETRIEVER_REGISTRY[model_name]["scorer"]

    # Map 'checkpoint' to 'model_checkpoint' for splade_score
    if scorer is splade_score and "checkpoint" in config:
        config["model_checkpoint"] = config.pop("checkpoint")

    return scorer(queries, documents, qrels, metrics=metrics, **config)
