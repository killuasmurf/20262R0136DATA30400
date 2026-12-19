"""Frozen dense retrieval and optional BM25/dense reciprocal-rank fusion.

Run entirely on the user's machine. Only model artifacts are downloaded;
review texts are never sent to a hosted inference or external LLM service.
"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import argparse
from contextlib import nullcontext
import hashlib
import html
import importlib.metadata
import json
from pathlib import Path
import random
import re
import time

import numpy as np

from bm25_baseline import (
    SEED, read_json, write_json, ensure_split, stable_topk,
    save_submission, file_digest,
)

MODEL_ID = "facebook/contriever-msmarco"
DOC_LENGTH = 384
QUERY_LENGTH = 512
HTML = re.compile(r"<[^>]*>")


def clean(text):
    return " ".join(html.unescape(HTML.sub(" ", str(text or ""))).split())


def document_text(item):
    names = [("title", "Title"), ("store", "Store"),
             ("features", "Features"), ("description", "Description")]
    return "\n".join(f"{label}: {clean(item.get(key))}"
                     for key, label in names if clean(item.get(key))) or "Product"


def pack_reviews(query, tokenizer, max_length=QUERY_LENGTH):
    """Give each of the five reviews an equal token budget; never drop a review
    simply because the first review fills the whole model input.
    """
    reviews = query["reviews"]
    assert len(reviews) == 5
    per_review = (max_length - 2 - (len(reviews) - 1)) // len(reviews)
    combined = []
    for i, review in enumerate(reviews):
        if i:
            combined.append(tokenizer.sep_token_id)
        text = review.get("text", "") if isinstance(review, dict) else str(review)
        combined.extend(tokenizer.encode(clean(text), add_special_tokens=False,
                                         truncation=True, max_length=per_review))
    result = tokenizer.build_inputs_with_special_tokens(combined)
    assert len(result) <= max_length
    return result


def mean_pool(hidden, mask):
    # Accumulate in float32 even when the encoder runs in mixed precision.
    expanded = mask.unsqueeze(-1).to(dtype=hidden.dtype)
    return ((hidden * expanded).float().sum(dim=1) /
            mask.sum(dim=1).clamp(min=1).unsqueeze(-1).float())


def forward_vectors(model, batch, device, precision):
    import torch
    context = (torch.autocast("cuda", dtype=torch.bfloat16)
               if device == "cuda" and precision == "bf16" else nullcontext())
    with torch.inference_mode(), context:
        hidden = model(**batch, return_dict=True).last_hidden_state
        return mean_pool(hidden, batch["attention_mask"]).float().cpu().numpy()


def numpy_recall(rows, truth):
    return {f"recall_at_{k}": float(np.mean(np.any(rows[:, :k] == truth[:, None], axis=1)))
            for k in (1, 10, 100)}


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def encode_cached(token_ids, model, tokenizer, cache_path, batch_size, device, precision, label):
    import torch
    hidden = int(model.config.hidden_size)
    shape = (len(token_ids), hidden)
    progress_path = cache_path.with_suffix(".progress.json")
    done_path = cache_path.with_suffix(".done.json")
    if cache_path.exists() and done_path.exists():
        result = np.load(cache_path, mmap_mode="r")
        assert result.shape == shape
        print(f"Reusing completed {label} embeddings: {shape}", flush=True)
        return result
    # Stable sorting minimizes padding. Outputs are written back to original rows.
    order = sorted(range(len(token_ids)), key=lambda i: (len(token_ids[i]), i))
    if cache_path.exists() and progress_path.exists():
        result = np.load(cache_path, mmap_mode="r+")
        assert result.shape == shape
        position = int(read_json(progress_path)["completed"])
    else:
        result = np.lib.format.open_memmap(cache_path, mode="w+", dtype=np.float32, shape=shape)
        position = 0
    current_batch = batch_size
    start = time.monotonic()
    print(f"Encoding {label}: {position:,}/{len(order):,}; batch={current_batch}", flush=True)
    while position < len(order):
        selected = order[position:position + current_batch]
        features = [{"input_ids": token_ids[i], "attention_mask": [1] * len(token_ids[i])}
                    for i in selected]
        batch = tokenizer.pad(features, padding=True, pad_to_multiple_of=8, return_tensors="pt")
        batch = {k: v.to(device) for k, v in batch.items()}
        try:
            encoded = forward_vectors(model, batch, device, precision)
            assert np.isfinite(encoded).all()
            result[selected] = encoded
            position += len(selected)
            result.flush()
            write_json(progress_path, {"completed": position, "total": len(order)})
            if position == len(order) or position % 1024 < current_batch:
                elapsed = time.monotonic() - start
                print(f"  {label}: {position:,}/{len(order):,} ({elapsed/60:.1f} min this session)", flush=True)
            del encoded, batch
        except torch.OutOfMemoryError:
            del batch
            torch.cuda.empty_cache()
            if current_batch <= 1:
                raise
            current_batch = max(1, current_batch // 2)
            print(f"GPU memory limit: retrying same rows with batch={current_batch}", flush=True)
    write_json(done_path, {"shape": list(shape), "dtype": "float32", "label": label})
    return result


def search_dense(query_vectors, document_vectors, similarity="dot", topk=100,
                 batch_size=128, device="cuda", label="dense"):
    import torch
    docs = np.asarray(document_vectors, dtype=np.float32)
    if similarity == "cosine":
        docs = normalize(docs)
    doc_tensor = torch.from_numpy(np.ascontiguousarray(docs)).to(device)
    k = min(topk, len(docs))
    rows = np.empty((len(query_vectors), k), dtype=np.int32)
    scores = np.empty(rows.shape, dtype=np.float32)
    start = time.monotonic()
    for lo in range(0, len(query_vectors), batch_size):
        q = np.asarray(query_vectors[lo:lo + batch_size], dtype=np.float32)
        if similarity == "cosine":
            q = normalize(q)
        with torch.inference_mode():
            values = (torch.from_numpy(np.ascontiguousarray(q)).to(device) @ doc_tensor.T).cpu().numpy()
        assert np.isfinite(values).all()
        for j, score in enumerate(values):
            selected = stable_topk(score, k)
            rows[lo+j] = selected
            scores[lo+j] = score[selected]
    print(f"Exact {label}/{similarity} search: {len(rows):,} queries in "
          f"{time.monotonic()-start:.1f}s", flush=True)
    del doc_tensor
    return rows, scores


def rrf(lexical_rows, dense_rows, dense_weight=0.5, constant=60):
    """Fuse top-100 lists; absent items contribute zero, not a fake rank."""
    assert lexical_rows.shape == dense_rows.shape
    result = np.empty_like(dense_rows)
    for i, (lex, den) in enumerate(zip(lexical_rows, dense_rows)):
        values = {}
        for rank, item in enumerate(lex, 1):
            values[int(item)] = (1 - dense_weight) / (constant + rank)
        for rank, item in enumerate(den, 1):
            values[int(item)] = values.get(int(item), 0) + dense_weight / (constant + rank)
        ordered = sorted(values, key=lambda item: (-values[item], item))
        result[i] = ordered[:result.shape[1]]
    return result


def verify_candidates(path, expected_ids, catalog_size):
    cache = np.load(path, allow_pickle=False)
    assert cache["query_ids"].tolist() == expected_ids, f"Query order mismatch: {path}"
    rows = cache["indices"]
    assert rows.shape == (len(expected_ids), 100)
    assert rows.min() >= 0 and rows.max() < catalog_size
    assert all(len(set(row.tolist())) == 100 for row in rows)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--student-id", default="2026952795")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    os.environ.setdefault("HF_HOME", str(root / "hf_cache"))
    import torch
    from transformers import AutoTokenizer, AutoModel
    from huggingface_hub import HfApi
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable. Select conda_pytorch and check NVIDIA L4 before continuing.")
    device = "cuda"
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unsupported; rerun with --precision fp32.")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    out = root / "outputs" / "dense_pretrained"
    out.mkdir(parents=True, exist_ok=True)
    data = root / "data" / "project_release"
    split_path = root / "splits" / "seed42.json"
    if not split_path.exists():
        raise RuntimeError("Run the Stage 1 notebook first: fixed splits/seed42.json is missing.")
    catalog = read_json(data / "catalog.json")
    gold = read_json(data / "train_gold.json")
    test = read_json(data / "test_queries.json")
    assert (len(catalog), len(gold), len(test)) == (50000, 20000, 19858)
    val = ensure_split(gold, split_path)
    ids = [x["item_id"] for x in catalog]
    lookup = {x: i for i, x in enumerate(ids)}
    truth = np.asarray([lookup[q["item_id"]] for q in val], dtype=np.int32)
    val_ids = [q["query_id"] for q in val]
    test_ids = [q["query_id"] for q in test]
    previous = out / "model_source.json"
    if args.revision:
        revision = args.revision
    elif previous.exists() and read_json(previous)["model_id"] == args.model:
        revision = read_json(previous)["revision"]
    else:
        revision = HfApi().model_info(args.model).sha
    provenance = {
        "model_id": args.model, "revision": revision,
        "publisher_training_description": "Contriever: unsupervised CCNet + English Wikipedia; this checkpoint then fine-tuned on MS MARCO.",
        "publisher_source": "https://github.com/facebookresearch/contriever#pre-trained-models",
        "model_card": "https://huggingface.co/facebook/contriever-msmarco",
        "project_data_finetuning": False, "external_llm_api_calls": 0,
        "note": "Only weights/tokenizer files are downloaded; review text is processed locally.",
    }
    write_json(previous, provenance)
    print(f"Downloading/loading {args.model} at revision {revision}; no review text is uploaded.", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    model = AutoModel.from_pretrained(args.model, revision=revision,
                                      attn_implementation="sdpa").to(device).eval()
    config = {
        "model_id": args.model, "revision": revision,
        "doc_length": DOC_LENGTH, "query_length": QUERY_LENGTH,
        "query_aggregation": "equal token quota per review; concatenate five with SEP; mask-aware mean pooling",
        "document_format": "nonempty Title/Store/Features/Description fields in that order",
        "precision": args.precision, "seed": SEED,
        "input_sha256": {name: file_digest(data / name) for name in
                         ["catalog.json", "train_gold.json", "test_queries.json"]},
        "split_sha256": file_digest(split_path),
    }
    cache_name = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    cache = out / "cache" / cache_name
    cache.mkdir(parents=True, exist_ok=True)
    write_json(cache / "config.json", config)
    started = time.monotonic()
    print("Tokenizing catalog locally ...", flush=True)
    doc_tokens = tokenizer([document_text(x) for x in catalog], truncation=True,
                           max_length=DOC_LENGTH, padding=False)["input_ids"]
    doc_vectors = encode_cached(doc_tokens, model, tokenizer, cache / "documents.npy",
                                args.batch_size, device, args.precision, "documents")
    del doc_tokens
    print("Tokenizing validation reviews locally ...", flush=True)
    val_tokens = [pack_reviews(q, tokenizer) for q in val]
    val_vectors = encode_cached(val_tokens, model, tokenizer, cache / "validation.npy",
                                args.batch_size, device, args.precision, "validation")
    del val_tokens
    alternatives = {}
    candidate_sets = {}
    for similarity in ("dot", "cosine"):
        rows, scores = search_dense(val_vectors, doc_vectors, similarity, device=device, label="validation")
        alternatives[similarity] = numpy_recall(rows, truth)
        candidate_sets[similarity] = (rows, scores)
        print(similarity, json.dumps(alternatives[similarity]), flush=True)
    # The selected pure dense baseline is decided only on held-out validation.
    chosen = max(("dot", "cosine"), key=lambda key: alternatives[key]["recall_at_10"])
    val_rows, val_scores = candidate_sets[chosen]
    print(f"Selected similarity on validation: {chosen}", flush=True)
    np.savez_compressed(out / "val_candidates.npz", query_ids=np.asarray(val_ids),
                        indices=val_rows, scores=val_scores, truth=truth)
    metrics = {
        "method": "pretrained_dense", "model": provenance, "config": config,
        "similarity": chosen, "validation_alternatives": alternatives,
        "validation": alternatives[chosen], "kaggle_public_recall_at_10": None,
        "packages": {n: importlib.metadata.version(n) for n in
                     ("torch", "transformers", "huggingface-hub", "numpy", "scipy")},
        "cache_directory": str(cache),
    }
    # Optional extra comparison; never substitute this for pure dense submission.
    bm_dir = root / "outputs" / "bm25"
    bm_ids = read_json(bm_dir / "catalog_ids.json")
    assert bm_ids == ids, "BM25/dense catalog order mismatch."
    lexical_val = verify_candidates(bm_dir / "val_candidates.npz", val_ids, len(ids))
    hybrid_grid = []
    for constant in (10, 60):
        for weight in (0.25, 0.5, 0.75):
            combined = rrf(lexical_val, val_rows, weight, constant)
            score = numpy_recall(combined, truth)
            hybrid_grid.append({"rrf_constant": constant, "dense_weight": weight,
                                "validation": score})
    best_hybrid = max(hybrid_grid, key=lambda x: x["validation"]["recall_at_10"])
    metrics["hybrid_validation_grid"] = hybrid_grid
    metrics["hybrid_selected"] = best_hybrid
    write_json(out / "metrics.json", metrics)
    print("Best validation hybrid:", json.dumps(best_hybrid), flush=True)
    print("Tokenizing test reviews locally ...", flush=True)
    test_tokens = [pack_reviews(q, tokenizer) for q in test]
    test_vectors = encode_cached(test_tokens, model, tokenizer, cache / "test.npy",
                                 args.batch_size, device, args.precision, "test")
    del test_tokens
    test_rows, test_scores = search_dense(test_vectors, doc_vectors, chosen,
                                           device=device, label="test")
    np.savez_compressed(out / "test_candidates.npz", query_ids=np.asarray(test_ids),
                        indices=test_rows, scores=test_scores)
    save_submission(out / f"{args.student_id}_final.csv", test, test_rows, ids)
    lexical_test = verify_candidates(bm_dir / "test_candidates.npz", test_ids, len(ids))
    hybrid_rows = rrf(lexical_test, test_rows, best_hybrid["dense_weight"], best_hybrid["rrf_constant"])
    hybrid_out = root / "outputs" / "hybrid_pretrained"
    hybrid_out.mkdir(parents=True, exist_ok=True)
    save_submission(hybrid_out / f"{args.student_id}_final.csv", test, hybrid_rows, ids)
    hybrid_meta = {"method": "bm25_pretrained_dense_rrf", "selection": "validation Recall@10 only",
                   **best_hybrid, "kaggle_public_recall_at_10": None,
                   "input_candidates": "BM25 top100 + selected pretrained dense top100"}
    write_json(hybrid_out / "metrics.json", hybrid_meta)
    metrics["runtime_seconds"] = round(time.monotonic() - started, 1)
    write_json(out / "metrics.json", metrics)
    print("DONE - PURE DENSE VALIDATION:", json.dumps(metrics["validation"]), flush=True)
    print("DONE - HYBRID VALIDATION:", json.dumps(best_hybrid["validation"]), flush=True)
    print("Pure dense CSV:", out / f"{args.student_id}_final.csv", flush=True)
    print("Hybrid CSV:", hybrid_out / f"{args.student_id}_final.csv", flush=True)


if __name__ == "__main__":
    main()
