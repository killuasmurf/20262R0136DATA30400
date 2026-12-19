"""Fine-tune the Stage 2 retriever using only provided training pairs.

Product-disjoint validation; in-batch plus mined hard negatives; full encoder
updates; resumable training checkpoints; exact full-catalog evaluation.
"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import shutil
import time

import numpy as np
from scipy import sparse

from bm25_baseline import (
    SEED, read_json, write_json, file_digest, ensure_split, retrieve,
    save_submission,
)
from dense_retrieval import (
    DOC_LENGTH, QUERY_LENGTH, document_text, clean, pack_reviews,
    mean_pool, encode_cached, search_dense, numpy_recall, rrf,
    verify_candidates,
)


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def training_query(reviews, tokenizer, seed, max_length=QUERY_LENGTH):
    """Order augmentation only: keep the beginning of every review, matching
    the evidence budget used during evaluation. Never rewrite review text.
    """
    order = list(range(5))
    random.Random(seed).shuffle(order)
    budget = (max_length - 2 - 4) // 5
    tokens = []
    for j, idx in enumerate(order):
        if j:
            tokens.append(tokenizer.sep_token_id)
        tokens.extend(reviews[idx][:budget])
    result = tokenizer.build_inputs_with_special_tokens(tokens)
    assert len(result) <= max_length
    return result


def choose_hard_negative(index, epoch, positive, lexical, dense, seed=SEED):
    # Alternate sources across examples/epochs; choose among the top 20
    # eligible false matches to avoid repeating the same negative constantly.
    source = lexical if (index + epoch) % 2 == 0 else dense
    pool = [int(x) for x in source[index] if int(x) != int(positive)][:20]
    if not pool:
        raise ValueError("Hard-negative pool has no non-positive candidate.")
    return random.Random(seed + 1000003 * epoch + index).choice(pool)


def unique_documents(positives, negatives):
    # A hard negative for one query can be a positive for another. Deduplicate
    # globally and label by actual product identity, avoiding false negatives
    # arising from duplicate copies of the same correct product in a batch.
    document_rows = list(dict.fromkeys([int(x) for x in positives] +
                                       [int(x) for x in negatives]))
    positions = {doc: i for i, doc in enumerate(document_rows)}
    labels = [positions[int(p)] for p in positives]
    return document_rows, labels


def padded(tokenizer, sequences, device):
    features = [{"input_ids": x, "attention_mask": [1] * len(x)} for x in sequences]
    batch = tokenizer.pad(features, padding=True, pad_to_multiple_of=8, return_tensors="pt")
    return {k: v.to(device) for k, v in batch.items()}


def contrastive_loss(model, tokenizer, query_tokens, document_tokens, labels, temperature):
    import torch
    import torch.nn.functional as F
    queries = padded(tokenizer, query_tokens, "cuda")
    documents = padded(tokenizer, document_tokens, "cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        q_hidden = model(**queries, return_dict=True).last_hidden_state
        q = mean_pool(q_hidden, queries["attention_mask"])
        d_hidden = model(**documents, return_dict=True).last_hidden_state
        d = mean_pool(d_hidden, documents["attention_mask"])
    q = F.normalize(q.float(), dim=-1)
    d = F.normalize(d.float(), dim=-1)
    logits = (q @ d.T) / temperature
    target = torch.tensor(labels, dtype=torch.long, device="cuda")
    return F.cross_entropy(logits, target)


def rng_state():
    import torch
    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
    }


def restore_rng(state):
    import torch
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def save_training_checkpoint(path, model, optimizer, scheduler, config,
                             epoch, next_offset, global_step, loss_sum, loss_count):
    import torch
    payload = {
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "config": config,
        "epoch": epoch, "next_offset": next_offset, "global_step": global_step,
        "loss_sum": loss_sum, "loss_count": loss_count, "rng": rng_state(),
    }
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def save_best_model(path, model, tokenizer, selection):
    staging = path.parent / "best_new"
    previous = path.parent / "best_previous"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    model.save_pretrained(staging, safe_serialization=True)
    tokenizer.save_pretrained(staging)
    write_json(staging / "selection.json", selection)
    if previous.exists():
        shutil.rmtree(previous)
    if path.exists():
        path.rename(previous)
    staging.rename(path)
    if previous.exists():
        shutil.rmtree(previous)


def evaluate_epoch(model, tokenizer, doc_tokens, val_tokens, truth, val_ids, folder,
                   encoding_batch_size=64):
    folder.mkdir(parents=True, exist_ok=True)
    model.eval()
    docs = encode_cached(doc_tokens, model, tokenizer, folder / "documents.npy",
                          encoding_batch_size, "cuda", "bf16", "validation catalog")
    queries = encode_cached(val_tokens, model, tokenizer, folder / "validation.npy",
                             encoding_batch_size, "cuda", "bf16", "validation queries")
    choices, candidates = {}, {}
    for similarity in ("cosine", "dot"):
        rows, scores = search_dense(queries, docs, similarity, device="cuda", label="fine-tuned validation")
        choices[similarity] = numpy_recall(rows, truth)
        candidates[similarity] = (rows, scores)
    chosen = max(("cosine", "dot"), key=lambda name: choices[name]["recall_at_10"])
    rows, scores = candidates[chosen]
    np.savez_compressed(folder / "val_candidates.npz", query_ids=np.asarray(val_ids),
                        indices=rows, scores=scores, truth=truth)
    result = {"similarity": chosen, "validation": choices[chosen], "alternatives": choices,
              "embedding_directory": str(folder)}
    write_json(folder / "metrics.json", result)
    return result


def prepare_hard_negatives(root, train, truth, model, tokenizer, pretrained, ids, output):
    cache_path = output / "hard_negatives.npz"
    query_ids = [q["query_id"] for q in train]
    if cache_path.exists():
        saved = np.load(cache_path, allow_pickle=False)
        assert saved["query_ids"].tolist() == query_ids
        assert np.array_equal(saved["positive_rows"], truth)
        print("Reusing hard-negative pools.", flush=True)
        return saved["bm25"], saved["dense"]
    bm = root / "outputs" / "bm25"
    assert read_json(bm / "catalog_ids.json") == ids
    print("Mining BM25 hard negatives from training queries only ...", flush=True)
    vocab = read_json(bm / "vocabulary.json")
    weights = sparse.load_npz(bm / "weighted_document_terms.npz")
    lexical, _, _ = retrieve(train, vocab, weights, topk=50, label="training BM25 mining")
    del vocab, weights
    print("Mining frozen dense hard negatives from training queries only ...", flush=True)
    frozen = Path(pretrained["cache_directory"])
    assert (frozen / "documents.done.json").exists()
    doc_vectors = np.load(frozen / "documents.npy", mmap_mode="r")
    assert doc_vectors.shape[0] == len(ids)
    tokens = [pack_reviews(q, tokenizer) for q in train]
    query_vectors = encode_cached(tokens, model, tokenizer, output / "mining_queries.npy",
                                   64, "cuda", "bf16", "frozen training queries")
    dense, _ = search_dense(query_vectors, doc_vectors, pretrained["similarity"],
                             topk=50, device="cuda", label="training negative mining")
    np.savez_compressed(cache_path, query_ids=np.asarray(query_ids),
                        positive_rows=truth, bm25=lexical, dense=dense)
    return lexical, dense


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--student-id", default="2026952795")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--run-name", default="finetuned_ltr")
    args = parser.parse_args()
    assert args.epochs >= 1 and args.batch_size >= 2 and args.temperature > 0
    assert args.save_every >= 1
    root = args.root.expanduser().resolve()
    os.environ.setdefault("HF_HOME", str(root / "hf_cache"))
    import torch
    from transformers import AutoTokenizer, AutoModel
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("I need the L4 GPU with BF16 support and the conda_pytorch environment.")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    # These options avoid storing attention matrices and most activations.
    checkpoint_dir = root / "checkpoints" / args.run_name
    out = root / "outputs" / args.run_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    last_path = checkpoint_dir / "last.pt"
    best_dir = checkpoint_dir / "best"
    if not best_dir.exists() and (checkpoint_dir / "best_previous").exists():
        (checkpoint_dir / "best_previous").rename(best_dir)
    data = root / "data" / "project_release"
    pre_path = root / "outputs" / "dense_pretrained" / "metrics.json"
    pre = read_json(pre_path)
    assert (root / "outputs" / "dense_pretrained" / f"{args.student_id}_final.csv").exists(), \
        "I need Stage 2 to finish before I start fine-tuning."
    catalog = read_json(data / "catalog.json")
    gold = read_json(data / "train_gold.json")
    test = read_json(data / "test_queries.json")
    assert (len(catalog), len(gold), len(test)) == (50000, 20000, 19858)
    split_path = root / "splits" / "seed42.json"
    assert split_path.exists()
    val = ensure_split(gold, split_path)
    split = read_json(split_path)
    training_ids = set(split["train_query_ids"])
    train = [q for q in gold if q["query_id"] in training_ids]
    assert len(train) == 18000 and len(val) == 2000
    assert {q["item_id"] for q in train}.isdisjoint({q["item_id"] for q in val})
    ids = [p["item_id"] for p in catalog]
    lookup = {item: i for i, item in enumerate(ids)}
    truth_train = np.asarray([lookup[q["item_id"]] for q in train], dtype=np.int32)
    truth_val = np.asarray([lookup[q["item_id"]] for q in val], dtype=np.int32)
    val_ids = [q["query_id"] for q in val]
    test_ids = [q["query_id"] for q in test]
    source = pre["model"]
    config = {
        "method": "full_encoder_contrastive_learning_to_rank",
        "model_id": source["model_id"], "revision": source["revision"],
        "seed": SEED, "epochs": args.epochs, "batch_size": args.batch_size,
        "learning_rate": args.learning_rate, "temperature": args.temperature,
        "weight_decay": 0.01, "warmup_fraction": 0.1, "gradient_clip": 1.0,
        "precision": "bf16", "doc_length": DOC_LENGTH, "query_length": QUERY_LENGTH,
        "negative_strategy": "in-batch positives plus one hard negative per query; alternate BM25/dense top20 pools",
        "augmentation": "deterministic per-epoch permutation of the five reviews; equal review token quotas",
        "objective": "cross_entropy(cosine(query, candidate_products) / temperature, correct_product_index)",
        "parameters_updated": "all pretrained encoder parameters; no external LLM API",
        "split_sha256": file_digest(split_path), "pretrained_config": pre["config"],
        "validation_used_for": "checkpoint and similarity selection only; never gradient updates or mining queries",
    }
    config_path = out / "training_config.json"
    if config_path.exists():
        assert read_json(config_path) == config, \
            "I changed training settings. I must use a different --run-name to preserve this run."
    else:
        write_json(config_path, config)
    print("Training config:", json.dumps(config, indent=2), flush=True)
    tokenizer = AutoTokenizer.from_pretrained(source["model_id"], revision=source["revision"])
    model = AutoModel.from_pretrained(source["model_id"], revision=source["revision"],
                                      attn_implementation="sdpa").to("cuda").eval()
    mining_config = {"pretrained_config": pre["config"], "split": config["split_sha256"]}
    mining = out / "mining" / fingerprint(mining_config)
    mining.mkdir(parents=True, exist_ok=True)
    lexical, dense = prepare_hard_negatives(root, train, truth_train, model, tokenizer, pre, ids, mining)
    print("Preparing local token inputs ...", flush=True)
    doc_tokens = tokenizer([document_text(p) for p in catalog], truncation=True,
                           max_length=DOC_LENGTH, padding=False)["input_ids"]
    # Five short token arrays per training example; no text is sent elsewhere.
    review_tokens = [[tokenizer.encode(clean(r.get("text", "")), add_special_tokens=False,
                                       truncation=True, max_length=QUERY_LENGTH)
                      for r in q["reviews"]] for q in train]
    val_tokens = [pack_reviews(q, tokenizer) for q in val]
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        (no_decay if name.endswith("bias") or "LayerNorm.weight" in name else decay).append(parameter)
    optimizer = torch.optim.AdamW([
        {"params": decay, "weight_decay": 0.01},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=args.learning_rate)
    steps_per_epoch = math.ceil(len(train) / args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, int(total_steps * 0.1))
    def schedule(step):
        if step < warmup_steps:
            return step / warmup_steps
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    start_epoch, start_offset, global_step, epoch_loss, epoch_count = 1, 0, 0, 0.0, 0
    if last_path.exists():
        # Only load my own local checkpoint generated by this script.
        saved = torch.load(last_path, map_location="cpu", weights_only=False)
        assert saved["config"] == config
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start_epoch, start_offset = saved["epoch"], saved["next_offset"]
        global_step = saved["global_step"]
        epoch_loss, epoch_count = saved["loss_sum"], saved["loss_count"]
        restore_rng(saved["rng"])
        del saved
        print(f"Resuming epoch {start_epoch}, query offset {start_offset}, step {global_step}.", flush=True)
    else:
        # Cached mining must not alter the training RNG stream on a fresh run.
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
    history_path = out / "history.json"
    history = read_json(history_path) if history_path.exists() else []
    best_path = out / "best_selection.json"
    best = read_json(best_path) if best_path.exists() else None
    started = time.monotonic()
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        order = np.random.default_rng(SEED + epoch).permutation(len(train))
        offset = start_offset if epoch == start_epoch else 0
        loss_sum = epoch_loss if epoch == start_epoch else 0.0
        loss_count = epoch_count if epoch == start_epoch else 0
        print(f"EPOCH {epoch}/{args.epochs}: starting at query {offset:,}/{len(train):,}", flush=True)
        epoch_started = time.monotonic()
        for lo in range(offset, len(train), args.batch_size):
            indices = order[lo:lo + args.batch_size].tolist()
            positives = [int(truth_train[i]) for i in indices]
            negatives = [choose_hard_negative(i, epoch, truth_train[i], lexical, dense) for i in indices]
            candidate_rows, labels = unique_documents(positives, negatives)
            q_tokens = [training_query(review_tokens[i], tokenizer, SEED + epoch * 1000003 + i)
                        for i in indices]
            d_tokens = [doc_tokens[i] for i in candidate_rows]
            loss = contrastive_loss(model, tokenizer, q_tokens, d_tokens, labels, args.temperature)
            if not torch.isfinite(loss):
                raise RuntimeError("Training loss became nonfinite. My previous checkpoint remains available.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            loss_sum += float(loss.detach()) * len(indices)
            loss_count += len(indices)
            next_offset = lo + len(indices)
            if global_step % 25 == 0 or next_offset == len(train):
                elapsed = time.monotonic() - epoch_started
                print(f"  epoch={epoch} queries={next_offset:,}/{len(train):,} "
                      f"step={global_step}/{total_steps} mean_loss={loss_sum/max(1,loss_count):.4f} "
                      f"lr={scheduler.get_last_lr()[0]:.2e} time={elapsed/60:.1f}min", flush=True)
            del loss
            if global_step % args.save_every == 0:
                save_training_checkpoint(last_path, model, optimizer, scheduler, config,
                                         epoch, next_offset, global_step, loss_sum, loss_count)
                print("  Saved resumable training checkpoint.", flush=True)
        # Mark this epoch as trained but awaiting evaluation. If interrupted
        # during catalog encoding, I resume evaluation before starting next epoch.
        save_training_checkpoint(last_path, model, optimizer, scheduler, config,
                                 epoch, len(train), global_step, loss_sum, loss_count)
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Evaluating epoch {epoch} against the complete 50,000-product catalog ...", flush=True)
        evaluation = evaluate_epoch(model, tokenizer, doc_tokens, val_tokens, truth_val, val_ids,
                                    out / f"evaluation_epoch_{epoch:02d}")
        entry = {"epoch": epoch, "train_loss": loss_sum / max(1, loss_count),
                 "global_step": global_step, **evaluation}
        history = [x for x in history if x["epoch"] != epoch] + [entry]
        write_json(history_path, sorted(history, key=lambda x: x["epoch"]))
        print("EPOCH VALIDATION:", json.dumps(entry, indent=2), flush=True)
        if best is None or entry["validation"]["recall_at_10"] > best["validation"]["recall_at_10"]:
            save_best_model(best_dir, model, tokenizer, entry)
            best = entry
            write_json(best_path, best)
            print(f"New best fine-tuned checkpoint: epoch {epoch}.", flush=True)
        save_training_checkpoint(last_path, model, optimizer, scheduler, config,
                                 epoch + 1, 0, global_step, 0.0, 0)
        start_offset, epoch_loss, epoch_count = 0, 0.0, 0
    assert best is not None and best_dir.exists()
    print("Training complete. Loading validation-selected best checkpoint ...", flush=True)
    del optimizer, scheduler, model
    gc.collect()
    torch.cuda.empty_cache()
    model = AutoModel.from_pretrained(best_dir, attn_implementation="sdpa").to("cuda").eval()
    best_eval = Path(best["embedding_directory"])
    docs = np.load(best_eval / "documents.npy", mmap_mode="r")
    assert (best_eval / "documents.done.json").exists()
    val_saved = np.load(best_eval / "val_candidates.npz", allow_pickle=False)
    assert val_saved["query_ids"].tolist() == val_ids
    val_rows, val_scores = val_saved["indices"], val_saved["scores"]
    np.savez_compressed(out / "val_candidates.npz", query_ids=np.asarray(val_ids),
                        indices=val_rows, scores=val_scores, truth=truth_val)
    bm = root / "outputs" / "bm25"
    assert read_json(bm / "catalog_ids.json") == ids
    bm_val = verify_candidates(bm / "val_candidates.npz", val_ids, len(ids))
    hybrid_grid = []
    for constant in (10, 60):
        for weight in (0.25, 0.5, 0.75):
            rows = rrf(bm_val, val_rows, weight, constant)
            hybrid_grid.append({"rrf_constant": constant, "dense_weight": weight,
                                "validation": numpy_recall(rows, truth_val)})
    hybrid_choice = max(hybrid_grid, key=lambda x: x["validation"]["recall_at_10"])
    metrics = {
        "method": "fine_tuned_dense_ltr", "training": config,
        "best_epoch": best["epoch"], "similarity": best["similarity"],
        "validation": best["validation"], "pretrained_validation": pre["validation"],
        "hybrid_validation_grid": hybrid_grid, "hybrid_selected": hybrid_choice,
        "kaggle_public_recall_at_10": None, "external_llm_api_calls": 0,
        "checkpoint_directory": str(best_dir),
        "packages": {name: importlib.metadata.version(name) for name in
                     ("torch", "transformers", "numpy", "scipy")},
    }
    write_json(out / "metrics.json", metrics)
    test_tokens = [pack_reviews(q, tokenizer) for q in test]
    test_vectors = encode_cached(test_tokens, model, tokenizer, best_eval / "test.npy",
                                 64, "cuda", "bf16", "fine-tuned test queries")
    test_rows, test_scores = search_dense(test_vectors, docs, best["similarity"],
                                           device="cuda", label="fine-tuned test")
    np.savez_compressed(out / "test_candidates.npz", query_ids=np.asarray(test_ids),
                        indices=test_rows, scores=test_scores)
    save_submission(out / f"{args.student_id}_final.csv", test, test_rows, ids)
    bm_test = verify_candidates(bm / "test_candidates.npz", test_ids, len(ids))
    fused = rrf(bm_test, test_rows, hybrid_choice["dense_weight"], hybrid_choice["rrf_constant"])
    hybrid_out = root / "outputs" / ("hybrid_" + args.run_name)
    hybrid_out.mkdir(parents=True, exist_ok=True)
    save_submission(hybrid_out / f"{args.student_id}_final.csv", test, fused, ids)
    write_json(hybrid_out / "metrics.json", {
        "method": "bm25_finetuned_dense_rrf", **hybrid_choice,
        "kaggle_public_recall_at_10": None, "selection": "held-out validation only",
        "fine_tuned_checkpoint": str(best_dir),
    })
    metrics["training_and_evaluation_seconds_this_session"] = round(time.monotonic()-started, 1)
    write_json(out / "metrics.json", metrics)
    print("DONE - BEST FINE-TUNED VALIDATION:", json.dumps(best["validation"]), flush=True)
    print("DONE - FINE-TUNED HYBRID VALIDATION:", json.dumps(hybrid_choice["validation"]), flush=True)
    print("Fine-tuned CSV:", out / f"{args.student_id}_final.csv", flush=True)
    print("Hybrid CSV:", hybrid_out / f"{args.student_id}_final.csv", flush=True)
    print("Checkpoint to preserve:", best_dir, flush=True)


if __name__ == "__main__":
    main()
