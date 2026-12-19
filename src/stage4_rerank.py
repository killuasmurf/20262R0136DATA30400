"""My Stage 4: held-out fusion selection and local cross-encoder fine-tuning.

I preserve Stages 1-3 and use only the provided project texts and labels.
All trained model selection uses the original product-disjoint validation split.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')

import argparse
import fcntl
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
from bm25_baseline import SEED, read_json, write_json, file_digest, ensure_split, save_submission
from dense_retrieval import (document_text, clean, pack_reviews, encode_cached,
                             search_dense, verify_candidates, rrf)

MODEL_ID = 'cross-encoder/ms-marco-MiniLM-L6-v2'
QUERY_BUDGET, DOCUMENT_BUDGET = 300, 209


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:20]


def array_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def seed_everything():
    import torch
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def recalls(rows, truth):
    return {f'recall_at_{k}': float(np.any(rows[:, :k] == truth[:, None], axis=1).mean())
            for k in (1, 10, 50, 100) if k <= rows.shape[1]}


def fusion_universe(sources):
    """I represent the <=300-document union without a dense 50,000-item matrix."""
    n, depth = sources[0].shape
    width = sum(s.shape[1] for s in sources)
    ids = np.full((n, width), -1, np.int32)
    ranks = np.zeros((len(sources), n, width), np.int16)
    for i in range(n):
        union = sorted(set(int(x) for s in sources for x in s[i]))
        ids[i, :len(union)] = union
        positions = {doc: j for j, doc in enumerate(union)}
        for m, source in enumerate(sources):
            for rank, doc in enumerate(source[i], 1):
                ranks[m, i, positions[int(doc)]] = rank
    return ids, ranks


def fusion_scores(ranks, weights, constant):
    scores = np.zeros(ranks.shape[1:], np.float32)
    for rank, weight in zip(ranks, weights):
        if weight:
            scores += np.where(rank > 0, weight / (constant + np.maximum(rank, 1)), 0)
    return scores


def select_fusion(sources, truth, out):
    ids, ranks = fusion_universe(sources)
    grid = []
    # I use a modest, fixed grid rather than repeatedly consulting Kaggle.
    for constant in (0, 10, 60):
        for fine_weight in (.6, .75, .9, 1.0):
            remainder = 1.0 - fine_weight
            for pretrained_share in ((0,) if not remainder else (0, .5, 1.0)):
                weights = [remainder * (1-pretrained_share),
                           remainder * pretrained_share, fine_weight]
                scores = fusion_scores(ranks, weights, constant)
                # ids are sorted, so a stable sort breaks equal scores by catalog row.
                order = np.argsort(-scores, axis=1, kind='stable')[:, :10]
                top = np.take_along_axis(ids, order, axis=1)
                metric = float(np.any(top == truth[:, None], axis=1).mean())
                grid.append({'constant': constant, 'weights_bm25_pretrained_finetuned': weights,
                             'recall_at_10': metric})
    best = max(grid, key=lambda x: x['recall_at_10'])
    write_json(out / 'fusion_grid.json', {'selected': best, 'grid': grid})
    print('My selected three-way fusion:', json.dumps(best), flush=True)
    return best


def build_candidates(sources, settings, mandatory, k=100):
    """I keep all 10 fallback products and fill the pool using selected fusion.

    I never inject the gold target into validation or test candidate pools.
    """
    n = len(sources[0])
    result = np.empty((n, k), np.int32)
    weights = settings['weights_bm25_pretrained_finetuned']
    constant = settings['constant']
    for i in range(n):
        values = {}
        for source, weight in zip(sources, weights):
            if weight:
                for rank, doc in enumerate(source[i], 1):
                    doc = int(doc)
                    values[doc] = values.get(doc, 0.0) + weight/(constant + rank)
        # A fallback product absent from a zero-weight source still remains eligible.
        for doc in mandatory[i, :10]:
            values.setdefault(int(doc), 0.0)
        ordered = sorted(values, key=lambda doc: (-values[doc], doc))
        selected = set(int(x) for x in mandatory[i, :10])
        for doc in ordered:
            if len(selected) >= k:
                break
            selected.add(doc)
        chosen = [doc for doc in ordered if doc in selected]
        assert len(chosen) == k and len(set(chosen)) == k
        result[i] = chosen
    return result


def query_parts(queries, tokenizer):
    return [[tokenizer.encode(clean(r.get('text', '')), add_special_tokens=False,
                              truncation=True, max_length=QUERY_BUDGET)
             for r in q['reviews']] for q in queries]


def balanced_query(parts, sep_id, seed=None):
    assert len(parts) == 5
    order = list(range(5))
    if seed is not None:
        random.Random(seed).shuffle(order)
    quota = (QUERY_BUDGET-4)//5
    result = []
    for j, i in enumerate(order):
        if j:
            result.append(sep_id)
        result.extend(parts[i][:quota])
    assert len(result) <= QUERY_BUDGET
    return result


def pair_feature(query, document, tokenizer):
    tokens = tokenizer.build_inputs_with_special_tokens(query, document)
    assert len(tokens) <= 512
    return {'input_ids': tokens, 'attention_mask': [1]*len(tokens),
            'token_type_ids': tokenizer.create_token_type_ids_from_sequences(query, document)}


def pair_batch(pairs, tokenizer, device='cuda'):
    batch = tokenizer.pad(pairs, padding=True, pad_to_multiple_of=8, return_tensors='pt')
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def score_pairs(model, tokenizer, queries, documents, candidates, destination,
                config_key, batch_size=96):
    """I atomically checkpoint scored query blocks and halve inference batches on OOM."""
    import torch
    destination.mkdir(parents=True, exist_ok=True)
    expected = {'key': config_key, 'candidates_sha256': array_digest(candidates),
                'shape': list(candidates.shape), 'query_budget': QUERY_BUDGET,
                'document_budget': DOCUMENT_BUDGET}
    manifest = destination / 'manifest.json'
    if manifest.exists():
        assert read_json(manifest) == expected, 'Scoring inputs changed; I need a fresh run name.'
    else:
        write_json(manifest, expected)
    score_path, progress_path = destination/'scores.npy', destination/'progress.json'
    start = 0
    if progress_path.exists():
        start = read_json(progress_path)['completed_queries']
        assert score_path.exists()
    if score_path.exists():
        scores = np.lib.format.open_memmap(score_path, mode='r+')
        assert scores.shape == candidates.shape
    else:
        scores = np.lib.format.open_memmap(score_path, mode='w+', dtype=np.float32,
                                          shape=candidates.shape)
    block_size = 32
    began, initial = time.monotonic(), start
    model.eval()
    current_batch = batch_size
    for lo in range(start, len(queries), block_size):
        hi = min(lo+block_size, len(queries))
        features = [pair_feature(queries[i], documents[int(doc)], tokenizer)
                    for i in range(lo, hi) for doc in candidates[i]]
        values = []
        offset = 0
        while offset < len(features):
            take = min(current_batch, len(features)-offset)
            try:
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                    batch = pair_batch(features[offset:offset+take], tokenizer)
                    logits = model(**batch, return_dict=True).logits.reshape(-1)
                    value = logits.float().cpu().numpy()
                assert len(value) == take and np.isfinite(value).all()
                values.extend(value.tolist())
                offset += take
                del batch, logits
            except torch.OutOfMemoryError:
                if current_batch <= 1:
                    raise
                current_batch = max(1, current_batch//2)
                gc.collect()
                torch.cuda.empty_cache()
                print('I reduced inference batch size to', current_batch, flush=True)
        scores[lo:hi] = np.asarray(values, np.float32).reshape(hi-lo, candidates.shape[1])
        scores.flush()
        write_json(progress_path, {'completed_queries': hi})
        if (lo//block_size) % 10 == 0 or hi == len(queries):
            rate = (hi-initial)*candidates.shape[1]/max(.001, time.monotonic()-began)
            remaining = (len(queries)-hi)*candidates.shape[1]/max(1, rate)/60
            print(f'  Scoring {destination.name}: {hi:,}/{len(queries):,} queries; '
                  f'{rate:.0f} pairs/s; estimated {remaining:.1f} min left', flush=True)
    result = np.asarray(scores)
    assert np.isfinite(result).all()
    elapsed = time.monotonic()-began
    rate = ((len(queries)-initial)*candidates.shape[1]/elapsed) if len(queries)>initial else None
    return result, rate


def percentile_scores(scores):
    # I blend rank percentiles because raw retrieval scores and CE logits have different scales.
    n = scores.shape[1]
    order = np.argsort(-scores, axis=1, kind='stable')
    ranks = np.empty(order.shape, np.int32)
    np.put_along_axis(ranks, order, np.broadcast_to(np.arange(n), order.shape), axis=1)
    return 1.0-ranks/max(1, n-1)


def retrieval_percentiles(candidates):
    n = candidates.shape[1]
    return np.broadcast_to(1.0-np.arange(n)/(n-1), candidates.shape).astype(np.float32)


def rerank(candidates, ce_scores, alpha):
    ce = percentile_scores(ce_scores)
    score = alpha*ce + (1-alpha)*retrieval_percentiles(candidates)
    order = np.argsort(-score, axis=1, kind='stable')
    return np.take_along_axis(candidates, order, axis=1)


def select_reranker(candidates, ce_scores, truth):
    grid = []
    for alpha in (0, .25, .5, .75, 1.0):
        rows = rerank(candidates, ce_scores, alpha)
        grid.append({'cross_encoder_weight': alpha, 'validation': recalls(rows, truth)})
    best = max(grid, key=lambda x: x['validation']['recall_at_10'])
    return {'selected': best, 'grid': grid}


def choose_group(positive, fine, lexical, index, epoch, group_size, catalog_size):
    rng = random.Random(SEED + epoch*1000003 + index)
    result, used = [int(positive)], {int(positive)}
    # I mix very hard, moderately hard and lexical negatives rather than only easy randoms.
    pools = [(fine[:10], 3), (fine[10:50], 2), (lexical[:50], 1)]
    for pool, count in pools:
        choices = list(dict.fromkeys(int(x) for x in pool if int(x) not in used))
        rng.shuffle(choices)
        for doc in choices[:count]:
            if len(result) < group_size:
                result.append(doc)
                used.add(doc)
    while len(result) < group_size:
        doc = rng.randrange(catalog_size)
        if doc not in used:
            result.append(doc)
            used.add(doc)
    assert result[0] == positive and len(set(result)) == group_size
    return result


def save_checkpoint(path, model, optimizer, scheduler, state, config):
    import torch
    payload = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
               'scheduler': scheduler.state_dict(), 'state': state, 'config': config,
               'rng_python': random.getstate(), 'rng_numpy': np.random.get_state(),
               'rng_torch': torch.get_rng_state(), 'rng_cuda': torch.cuda.get_rng_state_all()}
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def save_model(model, tokenizer, path, selection):
    staging = path.parent/'best_new'
    previous = path.parent/'best_previous'
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    model.save_pretrained(staging, safe_serialization=True)
    tokenizer.save_pretrained(staging)
    write_json(staging/'selection.json', selection)
    if previous.exists():
        shutil.rmtree(previous)
    if path.exists():
        path.rename(previous)
    staging.rename(path)
    if previous.exists():
        shutil.rmtree(previous)


def mine_training(root, train, truth, ids, stage3, out):
    import torch
    from transformers import AutoModel, AutoTokenizer
    config = {'checkpoint': stage3['checkpoint_directory'],
              'best_epoch': stage3['best_epoch'], 'training': stage3['training'],
              'query_ids': [q['query_id'] for q in train]}
    folder = out/'mining'/fingerprint(config)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder/'hard_negatives.npz'
    if target.exists():
        with np.load(target, allow_pickle=False) as saved:
            assert saved['query_ids'].tolist() == config['query_ids']
            assert np.array_equal(saved['truth'], truth)
            return saved['fine'], saved['bm25']
    checkpoint = Path(stage3['checkpoint_directory'])
    print('I mine updated negatives using my completed Stage 3 retriever.', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModel.from_pretrained(checkpoint, attn_implementation='sdpa').to('cuda').eval()
    selection = read_json(root/'outputs'/'finetuned_ltr'/'best_selection.json')
    directory = Path(selection['embedding_directory'])
    assert (directory/'documents.done.json').exists()
    vectors = np.load(directory/'documents.npy', mmap_mode='r')
    assert vectors.shape[0] == len(ids)
    tokens = [pack_reviews(q, tokenizer) for q in train]
    queries = encode_cached(tokens, model, tokenizer, folder/'queries.npy',
                             64, 'cuda', 'bf16', 'Stage 4 mining')
    fine, _ = search_dense(queries, vectors, stage3['similarity'], topk=100,
                           device='cuda', label='Stage 4 training negative mining')
    del model, vectors, queries, tokens
    gc.collect()
    torch.cuda.empty_cache()
    # I reuse the lexical training pool only after verifying the original query order.
    matches = sorted((root/'outputs'/'finetuned_ltr'/'mining').glob('*/hard_negatives.npz'))
    lexical = None
    for path in matches:
        with np.load(path, allow_pickle=False) as saved:
            if saved['query_ids'].tolist() == config['query_ids'] and np.array_equal(saved['positive_rows'], truth):
                lexical = saved['bm25'].copy()
                break
    if lexical is None:
        from scipy import sparse
        from bm25_baseline import retrieve
        bm = root/'outputs'/'bm25'
        assert read_json(bm/'catalog_ids.json') == ids
        vocab = read_json(bm/'vocabulary.json')
        weights = sparse.load_npz(bm/'weighted_document_terms.npz')
        lexical, _, _ = retrieve(train, vocab, weights, topk=50, label='Stage 4 lexical mining')
    np.savez_compressed(target, query_ids=np.asarray(config['query_ids']), truth=truth,
                        fine=fine, bm25=lexical)
    return fine, lexical


def run(args):
    import torch
    import torch.nn.functional as F
    from huggingface_hub import HfApi
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    began = time.monotonic()
    root = args.root.expanduser().resolve()
    out, checkpoint_dir = root/'outputs'/args.run_name, root/'checkpoints'/args.run_name
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('HF_HOME', str(root/'hf_cache'))
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    seed_everything()
    print('My GPU:', torch.cuda.get_device_name(0), flush=True)
    assert shutil.disk_usage(root).free > 3*1024**3, 'I need at least 3 GB of free disk space.'
    data = root/'data'/'project_release'
    catalog, gold, test = [read_json(data/name) for name in
                            ('catalog.json', 'train_gold.json', 'test_queries.json')]
    assert (len(catalog), len(gold), len(test)) == (50000, 20000, 19858)
    ids = [p['item_id'] for p in catalog]
    lookup = {item: i for i, item in enumerate(ids)}
    split_path = root/'splits'/'seed42.json'
    assert split_path.exists(), 'I reuse my existing split; I do not create a new validation set.'
    val = ensure_split(gold, split_path)
    training_ids = set(read_json(split_path)['train_query_ids'])
    train = [q for q in gold if q['query_id'] in training_ids]
    assert len(train) == 18000 and len(val) == 2000
    assert {q['item_id'] for q in train}.isdisjoint(q['item_id'] for q in val)
    truth = np.asarray([lookup[q['item_id']] for q in val], np.int32)
    train_truth = np.asarray([lookup[q['item_id']] for q in train], np.int32)
    val_ids, test_ids = [[q['query_id'] for q in queries] for queries in (val, test)]
    stage3 = read_json(root/'outputs'/'finetuned_ltr'/'metrics.json')
    assert stage3['training']['split_sha256'] == file_digest(split_path)
    assert read_json(root/'outputs'/'bm25'/'catalog_ids.json') == ids
    sources_val, sources_test, input_hashes = [], [], {}
    for name in ('bm25', 'dense_pretrained', 'finetuned_ltr'):
        for split_name, queries, collection in [('val', val_ids, sources_val),
                                                ('test', test_ids, sources_test)]:
            path = root/'outputs'/name/f'{split_name}_candidates.npz'
            collection.append(verify_candidates(path, queries, len(ids)))
            input_hashes[f'{name}/{split_name}'] = file_digest(path)
    for name in ('catalog.json', 'train_gold.json', 'test_queries.json'):
        digest = file_digest(data/name)
        assert digest == stage3['training']['pretrained_config']['input_sha256'][name]
        input_hashes[name] = digest
    source_path = out/'model_source.json'
    if source_path.exists():
        source = read_json(source_path)
        assert source['model_id'] == MODEL_ID
    else:
        source = {'model_id': MODEL_ID, 'revision': HfApi().model_info(MODEL_ID).sha,
                  'publisher_model_card': 'https://huggingface.co/'+MODEL_ID,
                  'documented_finetuning': 'MS MARCO Passage Ranking',
                  'amazon_product_finetuning': 'Not documented for this published checkpoint',
                  'inference_location': 'Local SageMaker GPU only; no text API calls'}
        write_json(source_path, source)
    config = {'seed': SEED, 'source': source, 'epochs': args.epochs,
              'queries_per_microbatch': args.queries_per_batch, 'group_size': args.group_size,
              'accumulation': args.accumulation, 'learning_rate': args.learning_rate,
              'weight_decay': .01, 'warmup': .1, 'gradient_clip': 1.0,
              'query_budget': QUERY_BUDGET, 'document_budget': DOCUMENT_BUDGET,
              'max_pair_length': 512, 'candidates': args.candidates,
              'precision': 'bf16', 'split_sha256': file_digest(split_path),
              'implementation_sha256': file_digest(Path(__file__)),
              'inputs_sha256': input_hashes, 'stage3_training': stage3['training'],
              'stage3_best_epoch': stage3['best_epoch'],
              'objective': 'groupwise softmax cross-entropy: 1 positive and 7 mixed negatives',
              'validation_policy': 'Fixed original 2000 queries; no validation gradient updates',
              'selection_policy': 'Validation Recall@10; Kaggle not used for automatic selection',
              'scoring': 'Cross-encoder rank percentile blended with fusion rank percentile',
              'negatives': 'Updated Stage 3 top10/top50, BM25 and one random product',
              'max_hours_this_invocation': args.max_hours}
    config_path = out/'config.json'
    if config_path.exists():
        previous = read_json(config_path)
        # I can extend the wall-clock allowance when resuming, keeping model settings fixed.
        previous.pop('max_hours_this_invocation', None)
        compare = dict(config)
        compare.pop('max_hours_this_invocation', None)
        assert previous == compare, 'I must use a new run name for changed model settings.'
    else:
        write_json(config_path, config)
    identity_config = dict(config)
    identity_config.pop('max_hours_this_invocation')
    print('My Stage 4 configuration:', json.dumps(config, indent=2), flush=True)

    print('I tune fusion using validation queries only.', flush=True)
    fusion = select_fusion(sources_val, truth, out)
    original_choice = stage3['hybrid_selected']
    old_val = rrf(sources_val[0], sources_val[2], original_choice['dense_weight'],
                  original_choice['rrf_constant'])
    old_test = rrf(sources_test[0], sources_test[2], original_choice['dense_weight'],
                   original_choice['rrf_constant'])
    assert abs(recalls(old_val, truth)['recall_at_10']-
               original_choice['validation']['recall_at_10']) < 1e-9
    # I force the previous hybrid's 10 products into each candidate pool before reranking.
    val_candidates = build_candidates(sources_val, fusion, old_val, args.candidates)
    test_candidates = build_candidates(sources_test, fusion, old_test, args.candidates)
    fusion_metrics = recalls(val_candidates, truth)
    original_metrics = recalls(old_val, truth)
    fallback_is_original = original_metrics['recall_at_10'] >= fusion_metrics['recall_at_10']
    fallback_val = old_val if fallback_is_original else val_candidates
    fallback_test = old_test if fallback_is_original else test_candidates
    fallback_metrics = recalls(fallback_val, truth)
    coverage = {'fine_tuned': recalls(sources_val[2], truth),
                'original_stage3_hybrid': original_metrics,
                'stage4_candidate_pool': fusion_metrics,
                'candidate_pool_recall': float(np.any(val_candidates == truth[:, None], axis=1).mean()),
                'pool_size': args.candidates,
                'union_all_three_recall': float(np.any(
                    np.concatenate(sources_val, axis=1) == truth[:, None], axis=1).mean())}
    write_json(out/'candidate_coverage.json', coverage)
    print('My candidate coverage:', json.dumps(coverage, indent=2), flush=True)
    for label, rows in [('val', val_candidates), ('test', test_candidates)]:
        np.savez_compressed(out/f'{label}_candidates.npz', indices=rows,
                            query_ids=np.asarray(val_ids if label == 'val' else test_ids))
    retrieval_dir = out/'retrieval_only'
    retrieval_dir.mkdir(exist_ok=True)
    filename = f'{args.student_id}_final.csv'
    save_submission(retrieval_dir/filename, test, fallback_test, ids)
    # I create a complete fallback submission before any new GPU training.
    save_submission(out/filename, test, fallback_test, ids)
    write_json(out/'final_selection.json', {'method': 'retrieval_fallback',
                                           'validation': fallback_metrics, 'complete': False})

    fine_pool, lexical_pool = mine_training(root, train, train_truth, ids, stage3, out)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=source['revision'])
    assert tokenizer.num_special_tokens_to_add(pair=True) == 3
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, revision=source['revision'], attn_implementation='sdpa').to('cuda')
    assert model.config.num_labels == 1, 'I need one relevance logit for each query-product pair.'
    print('I tokenize my local review and catalog texts.', flush=True)
    documents = tokenizer([document_text(p) for p in catalog], add_special_tokens=False,
                           truncation=True, max_length=DOCUMENT_BUDGET)['input_ids']
    train_parts, val_parts = query_parts(train, tokenizer), query_parts(val, tokenizer)
    val_queries = [balanced_query(p, tokenizer.sep_token_id) for p in val_parts]
    del val_parts
    best_dir, last_path = checkpoint_dir/'best', checkpoint_dir/'last.pt'
    if not best_dir.exists() and (checkpoint_dir/'best_previous').exists():
        (checkpoint_dir/'best_previous').rename(best_dir)
    best_path, history_path = out/'best_cross_encoder.json', out/'history.json'
    best = read_json(best_dir/'selection.json') if (best_dir/'selection.json').exists() else None
    if best is not None:
        write_json(best_path, best)
    history = read_json(history_path) if history_path.exists() else []

    def evaluate_current(tag, extra=None):
        nonlocal best, history
        settings_key = fingerprint({'config': identity_config, 'tag': tag})
        scores, rate = score_pairs(model, tokenizer, val_queries, documents, val_candidates,
                                    out/'validation_scores'/tag, settings_key, args.inference_batch)
        selection = select_reranker(val_candidates, scores, truth)
        entry = {'tag': tag, **selection, **(extra or {})}
        history = [x for x in history if x['tag'] != tag]+[entry]
        write_json(history_path, history)
        print('My reranker validation:', json.dumps(entry, indent=2), flush=True)
        if best is None or entry['selected']['validation']['recall_at_10'] > best['selected']['validation']['recall_at_10']:
            save_model(model, tokenizer, best_dir, entry)
            best = entry
            write_json(best_path, best)
            print('I saved my best validation-selected cross-encoder.', flush=True)
        return rate, entry

    # I measure generic reranking before training, both as an ablation and a throughput check.
    rate, _ = evaluate_current('pretrained', {'epoch': 0, 'train_loss': None})
    if rate is None:
        # I benchmark a short fresh prefix if all baseline validation scores were cached.
        benchmark_path = out/'benchmark'/str(time.time_ns())
        _, rate = score_pairs(model, tokenizer, val_queries[:32], documents, val_candidates[:32],
                              benchmark_path, 'throughput-only', args.inference_batch)
    predicted_test_seconds = len(test)*args.candidates/max(1, rate)
    print(f'My measured rate is {rate:.0f} pairs/s. Test inference estimate: '
          f'{predicted_test_seconds/60:.1f} minutes before safety margin.', flush=True)
    # I reserve final inference plus one full validation sweep with conservative speed margins.
    reserve = 2.0*predicted_test_seconds + 2.0*len(val)*args.candidates/max(1, rate) + 1200
    stop_training_at = began + args.max_hours*3600 - reserve
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        (no_decay if name.endswith('bias') or 'LayerNorm.weight' in name else decay).append(parameter)
    optimizer = torch.optim.AdamW([{'params': decay, 'weight_decay': .01},
                                   {'params': no_decay, 'weight_decay': 0}], lr=args.learning_rate)
    microsteps_per_epoch = math.ceil(len(train)/args.queries_per_batch)
    steps_per_epoch = math.ceil(microsteps_per_epoch/args.accumulation)
    total_steps = args.epochs*steps_per_epoch
    warmup = max(1, int(.1*total_steps))
    def schedule(step):
        return step/warmup if step < warmup else max(0., (total_steps-step)/max(1, total_steps-warmup))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    state = {'epoch': 1, 'offset': 0, 'global_step': 0, 'loss_sum': 0., 'loss_count': 0}
    checkpoint_config = dict(config)
    checkpoint_config.pop('max_hours_this_invocation')
    if last_path.exists():
        saved = torch.load(last_path, map_location='cpu', weights_only=False)
        assert saved['config'] == checkpoint_config
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        state = saved['state']
        random.setstate(saved['rng_python'])
        np.random.set_state(saved['rng_numpy'])
        torch.set_rng_state(saved['rng_torch'])
        torch.cuda.set_rng_state_all(saved['rng_cuda'])
        del saved
        print('I resume my training state:', state, flush=True)
    else:
        seed_everything()
    stopped_for_budget = False
    for epoch in range(state['epoch'], args.epochs+1):
        epoch_started = time.monotonic()
        order = np.random.default_rng(SEED+epoch).permutation(len(train))
        offset = state['offset'] if epoch == state['epoch'] else 0
        model.train()
        optimizer.zero_grad(set_to_none=True)
        # I checkpoint only complete optimizer updates, so accumulation resumes exactly.
        while offset < len(train):
            if time.monotonic() >= stop_training_at:
                stopped_for_budget = True
                print('I stop new training updates to reserve time for final inference.', flush=True)
                break
            group_end = min(len(train), offset+args.queries_per_batch*args.accumulation)
            update_size = group_end-offset
            while offset < group_end:
                hi = min(group_end, offset+args.queries_per_batch)
                indices = order[offset:hi].tolist()
                features = []
                for i in indices:
                    q = balanced_query(train_parts[i], tokenizer.sep_token_id, SEED+epoch*1000003+i)
                    candidate_rows = choose_group(train_truth[i], fine_pool[i], lexical_pool[i],
                                                   i, epoch, args.group_size, len(ids))
                    features.extend(pair_feature(q, documents[doc], tokenizer) for doc in candidate_rows)
                try:
                    batch = pair_batch(features, tokenizer)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        logits = model(**batch, return_dict=True).logits.reshape(len(indices), args.group_size)
                    loss = F.cross_entropy(logits.float(), torch.zeros(len(indices), device='cuda', dtype=torch.long))
                    assert bool(torch.isfinite(loss)), 'My training loss must stay finite.'
                    (loss*(len(indices)/update_size)).backward()
                except torch.OutOfMemoryError as error:
                    raise RuntimeError('Training ran out of memory. My last checkpoint is safe. '
                                       'I can restart with a new run name and queries_per_batch=2.') from error
                state['loss_sum'] += float(loss.detach())*len(indices)
                state['loss_count'] += len(indices)
                offset = hi
                del batch, logits, loss
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            state.update(epoch=epoch, offset=offset, global_step=state['global_step']+1)
            if state['global_step'] % 50 == 0 or offset == len(train):
                print(f"  Epoch {epoch}/{args.epochs}: {offset:,}/{len(train):,} queries; "
                      f"mean loss {state['loss_sum']/max(1,state['loss_count']):.4f}; "
                      f"{(time.monotonic()-epoch_started)/60:.1f} min", flush=True)
            if state['global_step'] % 250 == 0:
                save_checkpoint(last_path, model, optimizer, scheduler, state, checkpoint_config)
        save_checkpoint(last_path, model, optimizer, scheduler, state, checkpoint_config)
        if state['loss_count']:
            tag = f"epoch_{epoch:02d}_step_{state['global_step']:06d}"
            _, entry = evaluate_current(tag, {'epoch': epoch, 'global_step': state['global_step'],
                                      'train_loss': state['loss_sum']/state['loss_count'],
                                      'completed_training_queries': offset,
                                      'partial_epoch': offset < len(train)})
        if stopped_for_budget:
            break
        state.update(epoch=epoch+1, offset=0, loss_sum=0., loss_count=0)
        save_checkpoint(last_path, model, optimizer, scheduler, state, checkpoint_config)
        # I stop after two completed epochs without a new best Recall@10 checkpoint.
        if best is not None and epoch >= 2 and epoch-int(best.get('epoch', 0)) >= 2:
            print('I stop after two epochs without validation improvement.', flush=True)
            break
    del model, optimizer, scheduler, train_parts
    gc.collect()
    torch.cuda.empty_cache()
    assert best is not None
    model = AutoModelForSequenceClassification.from_pretrained(best_dir, attn_implementation='sdpa').to('cuda').eval()
    test_parts = query_parts(test, tokenizer)
    test_queries = [balanced_query(p, tokenizer.sep_token_id) for p in test_parts]
    del test_parts
    key = fingerprint({'checkpoint_selection': best, 'config': checkpoint_config})
    scores, _ = score_pairs(model, tokenizer, test_queries, documents, test_candidates,
                            out/'test_scores'/best['tag'], key, args.inference_batch)
    alpha = best['selected']['cross_encoder_weight']
    pure_rows = rerank(test_candidates, scores, 1.0)
    blended_rows = rerank(test_candidates, scores, alpha)
    for folder_name, rows in [('cross_encoder_only', pure_rows), ('cross_encoder_blend', blended_rows)]:
        folder = out/folder_name
        folder.mkdir(exist_ok=True)
        save_submission(folder/filename, test, rows, ids)
    best_ce_metric = best['selected']['validation']['recall_at_10']
    use_ce = best_ce_metric > fallback_metrics['recall_at_10']
    selected_rows = blended_rows if use_ce else fallback_test
    selection = {'method': 'cross_encoder_blend' if use_ce else 'retrieval_fallback',
                 'validation': best['selected']['validation'] if use_ce else fallback_metrics,
                 'best_cross_encoder': best, 'retrieval_fallback': fallback_metrics,
                 'fusion': fusion, 'complete': True, 'stopped_training_for_budget': stopped_for_budget,
                 'selection': 'Original held-out validation Recall@10; no Kaggle feedback used',
                 'final_csv': str(out/filename)}
    save_submission(out/filename, test, selected_rows, ids)
    write_json(out/'final_selection.json', selection)
    metrics = {'method': 'stage4_hybrid_cross_encoder', **selection, 'config': config,
               'candidate_coverage': coverage, 'history': history, 'external_llm_api_calls': 0,
               'seconds_this_invocation': round(time.monotonic()-began, 1),
               'packages': {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'numpy', 'scipy')}}
    write_json(out/'metrics.json', metrics)
    # I keep held-out per-query decisions for the report's success and failure analysis.
    best_val_scores = np.load(out/'validation_scores'/best['tag']/'scores.npy')
    ce_val = rerank(val_candidates, best_val_scores, alpha)
    chosen_val = ce_val if use_ce else fallback_val
    with (out/'validation_diagnostics.jsonl').open('w', encoding='utf-8') as handle:
        for i, q in enumerate(val):
            record = {'query_id': q['query_id'], 'correct_item_id': q['item_id'],
                      'correct_in_pool': bool(truth[i] in val_candidates[i]),
                      'stage3_hybrid_hit10': bool(truth[i] in old_val[i,:10]),
                      'stage4_hit10': bool(truth[i] in chosen_val[i,:10]),
                      'stage4_top10': [ids[int(row)] for row in chosen_val[i,:10]]}
            handle.write(json.dumps(record)+'\n')
    print('\nMY STAGE 4 IS COMPLETE', flush=True)
    print(json.dumps(selection, indent=2), flush=True)
    print('My final submission:', out/filename, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--student-id', default='2026952795')
    parser.add_argument('--run-name', default='stage4_rerank')
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--queries-per-batch', type=int, default=4)
    parser.add_argument('--group-size', type=int, default=8)
    parser.add_argument('--accumulation', type=int, default=2)
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    parser.add_argument('--inference-batch', type=int, default=96)
    parser.add_argument('--candidates', type=int, default=100, choices=(50, 100))
    parser.add_argument('--max-hours', type=float, default=7.5)
    args = parser.parse_args()
    assert args.epochs >= 1 and args.queries_per_batch >= 1 and args.group_size == 8
    assert args.accumulation >= 1 and args.learning_rate > 0 and args.max_hours > 0
    assert args.inference_batch >= 1
    lock_path = args.root.expanduser().resolve()/'logs'/f'{args.run_name}.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('My Stage 4 is already running. I must not launch a duplicate process.')
        status_path = args.root.expanduser().resolve()/'outputs'/args.run_name/'runtime.json'
        status = {'state': 'running', 'pid': os.getpid(), 'started_unix': time.time(),
                  'command': 'stage4_rerank.py', 'run_name': args.run_name}
        write_json(status_path, status)
        try:
            run(args)
        except BaseException as error:
            status.update(state='failed', finished_unix=time.time(),
                          error_type=type(error).__name__, error=str(error))
            write_json(status_path, status)
            raise
        else:
            status.update(state='complete', finished_unix=time.time())
            write_json(status_path, status)


if __name__ == '__main__':
    main()
