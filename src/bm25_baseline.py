"""Deterministic BM25 baseline using only the supplied project files.

No external services, language-model APIs, pretrained models, or extra datasets.
The validation queries are held out from later supervised fitting, not removed
from the catalog: every retrieval evaluation searches all 50,000 products.
"""

import argparse
import csv
import hashlib
import html
import importlib.metadata
import json
from pathlib import Path
import random
import re
import sys
import time
from collections import Counter

import numpy as np
from scipy import sparse

SEED = 42
TOKEN_RE = re.compile(r"[a-z0-9]+")
HTML_RE = re.compile(r"<[^>]*>")
# Fixed preprocessing rules, not a downloaded corpus or model.
STOPWORDS = frozenset("""a an and are as at be been being but by can could did do
does doing for from had has have having he her here hers herself him himself his
how i if in into is it its itself me more most my myself no nor not of on once
only or other our ours ourselves out over own same she should so some such than
that the their theirs them themselves then there these they this those through
to too under until up us very was we were what when where which while who whom
why will with would you your yours yourself yourselves""".split())


def tokenize(text):
    text = html.unescape(HTML_RE.sub(" ", str(text))).lower()
    return [t for t in TOKEN_RE.findall(text) if len(t) > 1 and t not in STOPWORDS]


def read_json(path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    temporary.replace(path)


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def catalog_text(item):
    # All metadata fields contribute once; empty fields are allowed.
    return "\n".join(str(item.get(k) or "") for k in
                     ("title", "store", "features", "description"))


def query_text(query):
    reviews = query["reviews"]
    assert len(reviews) == 5, "Every query must contain five reviews."
    # Actual release stores each review as a dictionary, not a plain string.
    return "\n".join(r.get("text", "") if isinstance(r, dict) else str(r)
                     for r in reviews)


def make_counts(texts):
    vocab, indices, values, indptr = {}, [], [], [0]
    for row, text in enumerate(texts, 1):
        for token, count in Counter(tokenize(text)).items():
            idx = vocab.get(token)
            if idx is None:
                idx = len(vocab)
                vocab[token] = idx
            indices.append(idx)
            values.append(count)
        indptr.append(len(indices))
        if row % 10000 == 0:
            print(f"  Indexed {row:,} documents", flush=True)
    counts = sparse.csr_matrix(
        (np.asarray(values, dtype=np.float32),
         np.asarray(indices, dtype=np.int32),
         np.asarray(indptr, dtype=np.int64)),
        shape=(len(texts), len(vocab)), dtype=np.float32)
    counts.sort_indices()
    return counts, vocab


def bm25_weights(counts, k1=1.2, b=0.75):
    assert k1 > 0 and 0 <= b <= 1
    n, size = counts.shape
    lengths = np.asarray(counts.sum(axis=1)).ravel()
    average_length = float(lengths.mean())
    if average_length <= 0:
        raise ValueError("Catalog has no usable tokens.")
    # CSR contains one count per distinct term per document.
    df = np.bincount(counts.indices, minlength=size)
    idf = np.log1p((n - df + 0.5) / (df + 0.5)).astype(np.float32)
    normalizers = k1 * (1 - b + b * lengths / average_length)
    weights = counts.copy()
    f = weights.data.copy()
    weights.data = ((f * (k1 + 1)) /
                    (f + np.repeat(normalizers, np.diff(counts.indptr))))
    weights.data *= idf[weights.indices]
    return weights, average_length


def make_query_matrix(texts, vocab):
    indices, indptr = [], [0]
    for text in texts:
        # One contribution per unique query term: verbose reviews must not
        # repeatedly amplify an ordinary word's query-side contribution.
        terms = sorted({vocab[t] for t in tokenize(text) if t in vocab})
        indices.extend(terms)
        indptr.append(len(indices))
    return sparse.csr_matrix(
        (np.ones(len(indices), dtype=np.float32),
         np.asarray(indices, dtype=np.int32),
         np.asarray(indptr, dtype=np.int64)),
        shape=(len(texts), len(vocab)), dtype=np.float32)


def stable_topk(row, k):
    # Resolve even cutoff ties by catalog row, unlike plain argpartition.
    k = min(k, len(row))
    cutoff = np.partition(row, len(row) - k)[len(row) - k]
    above = np.flatnonzero(row > cutoff)
    tied = np.flatnonzero(row == cutoff)[:k - len(above)]
    selected = np.concatenate((above, tied))
    return selected[np.lexsort((selected, -row[selected]))]


def retrieve(queries, vocab, weighted_docs, topk=100, batch_size=64, label="queries"):
    results = np.empty((len(queries), min(topk, weighted_docs.shape[0])), dtype=np.int32)
    scores = np.empty(results.shape, dtype=np.float32)
    term_docs = weighted_docs.T.tocsc()
    start = time.monotonic()
    zero_overlap = 0
    for lo in range(0, len(queries), batch_size):
        hi = min(lo + batch_size, len(queries))
        q = make_query_matrix([query_text(x) for x in queries[lo:hi]], vocab)
        batch_scores = (q @ term_docs).toarray()
        assert np.isfinite(batch_scores).all()
        for j, row in enumerate(batch_scores):
            top = stable_topk(row, results.shape[1])
            results[lo + j] = top
            scores[lo + j] = row[top]
            zero_overlap += int(row[top[0]] == 0)
        if lo == 0 or hi == len(queries) or hi % 1024 == 0:
            print(f"  {label}: {hi:,}/{len(queries):,} "
                  f"({time.monotonic()-start:.1f}s)", flush=True)
    return results, scores, zero_overlap


def ensure_split(gold, path, val_size=2000):
    query_ids = [r["query_id"] for r in gold]
    item_ids = [r["item_id"] for r in gold]
    assert len(set(query_ids)) == len(query_ids)
    assert len(set(item_ids)) == len(item_ids), "Use a product-grouped split if duplicates exist."
    if path.exists():
        split = read_json(path)
        assert split["seed"] == SEED
        assert set(split["train_query_ids"]).isdisjoint(split["val_query_ids"])
        assert set(split["train_query_ids"]) | set(split["val_query_ids"]) == set(query_ids)
        assert len(split["val_query_ids"]) == val_size
    else:
        order = np.random.default_rng(SEED).permutation(len(gold))
        val_indices = sorted(order[:val_size].tolist())
        train_indices = sorted(order[val_size:].tolist())
        split = {
            "seed": SEED,
            "method": "fixed random product-disjoint 90/10 split; full catalog retained",
            "train_query_ids": [query_ids[i] for i in train_indices],
            "val_query_ids": [query_ids[i] for i in val_indices],
            "train_item_ids": [item_ids[i] for i in train_indices],
            "val_item_ids": [item_ids[i] for i in val_indices],
        }
        write_json(path, split)
    assert set(split["train_item_ids"]).isdisjoint(split["val_item_ids"])
    val_set = set(split["val_query_ids"])
    return [r for r in gold if r["query_id"] in val_set]


def save_submission(path, queries, candidates, catalog_ids):
    assert len(candidates) == len(queries)
    expected_ids = [q["query_id"] for q in queries]
    assert len(expected_ids) == len(set(expected_ids))
    header = ["query_id"] + [f"item_id_{i}" for i in range(1, 11)]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for q, row in zip(queries, candidates):
            assert len(set(row[:10].tolist())) == 10
            writer.writerow([q["query_id"]] + [catalog_ids[int(i)] for i in row[:10]])
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        assert next(reader) == header
        for expected, row in zip(expected_ids, reader, strict=True):
            assert row[0] == expected and len(row) == 11
            assert len(set(row[1:])) == 10
    print(f"Validated submission: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--student-id", default="2026952795")
    parser.add_argument("--k1", type=float, default=1.2)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--val-only", action="store_true")
    args = parser.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    # Respect course seed requirements when torch is installed; BM25 uses CPU.
    try:
        import torch
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
    except ImportError:
        pass
    started = time.monotonic()
    root = args.root.expanduser().resolve()
    data = root / "data" / "project_release"
    out = root / "outputs" / "bm25"
    out.mkdir(parents=True, exist_ok=True)
    paths = {name: data / name for name in
             ("catalog.json", "train_gold.json", "test_queries.json")}
    catalog, gold, test = [read_json(paths[n]) for n in paths]
    assert (len(catalog), len(gold), len(test)) == (50000, 20000, 19858)
    catalog_ids = [r["item_id"] for r in catalog]
    assert len(set(catalog_ids)) == len(catalog_ids)
    id_to_row = {s: i for i, s in enumerate(catalog_ids)}
    assert all(q["item_id"] in id_to_row for q in gold)
    val = ensure_split(gold, root / "splits" / "seed42.json")
    print(f"Fixed split: {len(gold)-len(val):,} training / {len(val):,} validation queries.", flush=True)
    print("Building BM25 on all 50,000 catalog products ...", flush=True)
    counts, vocab = make_counts([catalog_text(x) for x in catalog])
    weights, avgdl = bm25_weights(counts, args.k1, args.b)
    print(f"Vocabulary: {len(vocab):,}; average processed document length: {avgdl:.1f}.", flush=True)
    sparse.save_npz(out / "weighted_document_terms.npz", weights)
    write_json(out / "vocabulary.json", vocab)
    write_json(out / "catalog_ids.json", catalog_ids)
    val_rows, val_scores, val_zero = retrieve(val, vocab, weights, label="validation")
    truth = np.asarray([id_to_row[q["item_id"]] for q in val])
    recalls = {f"recall_at_{k}": float(np.mean(np.any(val_rows[:, :k] == truth[:, None], axis=1)))
               for k in (1, 10, 100)}
    val_ids = np.asarray([q["query_id"] for q in val])
    np.savez_compressed(out / "val_candidates.npz", query_ids=val_ids,
                        indices=val_rows, scores=val_scores, truth=truth)
    with (out / "validation_predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["query_id", "true_item_id", "hit_at_10"] +
                        [f"item_id_{i}" for i in range(1, 11)])
        for q, rows in zip(val, val_rows):
            ids = [catalog_ids[int(i)] for i in rows[:10]]
            writer.writerow([q["query_id"], q["item_id"], int(q["item_id"] in ids)] + ids)
    metrics = {
        "method": "bm25", "seed": SEED, "k1": args.k1, "b": args.b,
        "catalog_size": len(catalog), "validation_size": len(val),
        "metadata_fields": ["title", "store", "features", "description"],
        "query_aggregation": "concatenate five review texts; unique processed query terms",
        "preprocessing": "HTML removal/unescape; lowercase alphanumeric tokens; fixed stopwords; no stemming",
        "length_definition": "number of tokens after preprocessing",
        "tie_break": "ascending catalog row index",
        "validation_zero_overlap_queries": val_zero,
        "validation": recalls,
        "kaggle_public_recall_at_10": None,
        "input_sha256": {n: file_digest(p) for n, p in paths.items()},
        "packages": {n: importlib.metadata.version(n) for n in ("numpy", "scipy")},
        "python": sys.version,
    }
    write_json(out / "metrics.json", metrics)
    print("VALIDATION RESULTS:", json.dumps(recalls, indent=2), flush=True)
    if not args.val_only:
        test_rows, test_scores, test_zero = retrieve(test, vocab, weights, label="test")
        np.savez_compressed(out / "test_candidates.npz",
                            query_ids=np.asarray([q["query_id"] for q in test]),
                            indices=test_rows, scores=test_scores)
        save_submission(out / f"{args.student_id}_final.csv", test, test_rows, catalog_ids)
        metrics["test_zero_overlap_queries"] = test_zero
    metrics["runtime_seconds"] = round(time.monotonic() - started, 2)
    write_json(out / "metrics.json", metrics)
    print(f"Done in {metrics['runtime_seconds']:.1f} seconds. Metrics: {out / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
