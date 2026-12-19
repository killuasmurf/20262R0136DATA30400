"""My Stage 5: category-assisted retrieval, wider pools and a reused reranker.

I preserve Stage 4, use only supplied labels, and never filter by one category.
I select complete configurations by the original held-out Recall@10.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
import argparse
import fcntl
import gc
import importlib.metadata
import json
import math
from pathlib import Path
import random
import shutil
import time

import numpy as np
from bm25_baseline import SEED, read_json, write_json, file_digest, ensure_split, save_submission
from dense_retrieval import (clean, document_text, pack_reviews, mean_pool, encode_cached,
                             search_dense, verify_candidates)
from finetune_retrieval import training_query, unique_documents, padded, rng_state, restore_rng
import stage4_rerank as s4


def release_gpu():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def category_labels(taxonomy_path, queries):
    categories = [line.strip() for line in taxonomy_path.read_text().splitlines() if line.strip()]
    assert len(categories) == len(set(categories)) == 500
    mapping = {label: i for i, label in enumerate(categories)}
    assert all(q['category_path'] in mapping for q in queries)
    return categories, np.asarray([mapping[q['category_path']] for q in queries], np.int64)


def union_rows(sources):
    """I use -1 only as padding; it is never a product or an eligible prediction."""
    width = sum(source.shape[1] for source in sources)
    rows = np.full((len(sources[0]), width), -1, np.int32)
    for i in range(len(rows)):
        ids = sorted(set(int(d) for source in sources for d in source[i] if d >= 0))
        rows[i, :len(ids)] = ids
    return rows


def seed_score_matrix(candidates, old_rows, old_scores):
    assert old_rows.shape == old_scores.shape and len(candidates) == len(old_rows)
    result = np.full(candidates.shape, np.nan, np.float32)
    result[candidates < 0] = -np.inf
    for i in range(len(candidates)):
        known = {int(d): float(s) for d, s in zip(old_rows[i], old_scores[i])
                 if d >= 0 and np.isfinite(s)}
        for j, d in enumerate(candidates[i]):
            if int(d) in known:
                result[i, j] = known[int(d)]
    return result


def score_incremental(model, tokenizer, queries, documents, candidates, folder, key,
                      seeds, batch_size=96, deadline=None):
    """I reuse scores by query and product ID, not by their old column position."""
    import torch
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {'key': key, 'rows_sha256': s4.array_digest(candidates),
                'shape': list(candidates.shape), 'query_budget': s4.QUERY_BUDGET,
                'document_budget': s4.DOCUMENT_BUDGET}
    if (folder/'manifest.json').exists():
        assert read_json(folder/'manifest.json') == manifest, 'I need a new run name after changing inputs.'
    else:
        write_json(folder/'manifest.json', manifest)
    path, progress = folder/'scores.npy', folder/'progress.json'
    existed=path.exists()
    if existed:
        scores = np.lib.format.open_memmap(path, mode='r+')
        assert scores.shape == candidates.shape
    else:
        temporary=folder/'scores.initial.npy'
        initial=np.lib.format.open_memmap(temporary,mode='w+',shape=candidates.shape,dtype=np.float32)
        initial[:]=seed_score_matrix(candidates,*seeds)
        initial.flush()
        del initial
        temporary.replace(path)
        scores=np.lib.format.open_memmap(path,mode='r+')
    start = read_json(progress)['completed_queries'] if existed and progress.exists() else 0
    processed, began, current_batch = 0, time.monotonic(), batch_size
    model.eval()
    for lo in range(start, len(candidates), 32):
        if deadline is not None and time.monotonic() >= deadline:
            print('I stop incremental scoring at my soft deadline; my fallback CSV is safe.', flush=True)
            return scores, None, False
        hi = min(len(candidates), lo+32)
        positions = [(i, j) for i in range(lo, hi) for j in range(candidates.shape[1])
                     if candidates[i,j] >= 0 and np.isnan(scores[i,j])]
        offset = 0
        while offset < len(positions):
            batch_positions = positions[offset:offset+current_batch]
            features = [s4.pair_feature(queries[i], documents[int(candidates[i,j])], tokenizer)
                        for i,j in batch_positions]
            try:
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                    batch = s4.pair_batch(features, tokenizer)
                    logits = model(**batch, return_dict=True).logits.reshape(-1)
                    values = logits.float().cpu().numpy()
                assert len(values) == len(batch_positions) and np.isfinite(values).all()
                for (i,j), value in zip(batch_positions, values):
                    scores[i,j] = value
                processed += len(values)
                offset += len(batch_positions)
                del batch, logits
            except torch.OutOfMemoryError:
                if current_batch <= 1:
                    raise
                current_batch = max(1, current_batch//2)
                release_gpu()
                print('I reduced reranker inference batch size to', current_batch, flush=True)
        scores.flush()
        write_json(progress, {'completed_queries': hi})
        if lo % 320 == 0 or hi == len(candidates):
            rate = processed/max(.001, time.monotonic()-began)
            print(f'  {folder.name}: {hi:,}/{len(candidates):,} queries; '
                  f'{processed:,} newly scored pairs; {rate:.0f} new pairs/s', flush=True)
    assert np.isfinite(scores[candidates >= 0]).all()
    rate = processed/(time.monotonic()-began) if processed else None
    speed_path=folder/'throughput.json'
    if rate is not None:
        write_json(speed_path,{'new_pairs_per_second':rate,'new_pairs':processed})
    elif speed_path.exists():
        rate=read_json(speed_path)['new_pairs_per_second']
    return scores, rate, True


def make_pool(sources, weights, constant, mandatory, depth):
    """I include all fallback top-ten IDs without consulting a target label."""
    all_ids, ranks = s4.fusion_universe(sources)
    score = s4.fusion_scores(ranks, weights, constant)
    score[all_ids < 0] = -np.inf
    order = np.argsort(-score, axis=1, kind='stable')
    ordered = np.take_along_axis(all_ids, order, axis=1)
    width = all_ids.shape[1] if depth == 'all' else int(depth)
    pool = np.full((len(all_ids), width), -1, np.int32)
    for i, row in enumerate(ordered):
        eligible = [int(d) for d in row if d >= 0]
        target = min(width, len(eligible))
        chosen = set(int(d) for d in mandatory[i,:10])
        assert chosen.issubset(eligible)
        for d in eligible:
            if len(chosen) >= target:
                break
            chosen.add(d)
        selected = [d for d in eligible if d in chosen]
        assert len(selected) == target and target >= 10
        pool[i,:target] = selected
    return pool


def align_scores(pool, master_ids, master_scores):
    result = np.full(pool.shape, -np.inf, np.float32)
    for i in range(len(pool)):
        lookup = {int(d): float(score) for d, score in zip(master_ids[i], master_scores[i]) if d >= 0}
        for j,d in enumerate(pool[i]):
            if d >= 0:
                result[i,j] = lookup[int(d)]
    assert np.isfinite(result[pool >= 0]).all()
    return result


def blended_rows(pool, scores, alpha):
    """I normalize ranks by the number of real candidates, excluding padding."""
    valid = pool >= 0
    counts = valid.sum(axis=1)
    assert (counts >= 10).all()
    ce_order = np.argsort(-scores, axis=1, kind='stable')
    ce_rank = np.empty(pool.shape, np.int32)
    np.put_along_axis(ce_rank, ce_order, np.broadcast_to(np.arange(pool.shape[1]), pool.shape), axis=1)
    denom = np.maximum(1, counts-1)[:,None]
    retrieval=(1-np.arange(pool.shape[1])[None,:]/denom).astype(np.float32)
    combined = alpha*(1-ce_rank/denom)+(1-alpha)*retrieval
    combined[~valid] = -np.inf
    order = np.argsort(-combined, axis=1, kind='stable')
    return np.take_along_axis(pool, order, axis=1)


def coverage(rows, truth):
    return float(np.any((rows >= 0) & (rows == truth[:,None]), axis=1).mean())


def negative_pair(index, epoch, positive, fine, lexical):
    rng = random.Random(SEED + 1000003*epoch + index)
    result = []
    for row in (fine[index], lexical[index]):
        pool = [int(d) for d in row if int(d) != int(positive) and int(d) not in result][:30]
        assert pool
        result.append(rng.choice(pool))
    return result


def save_dense_state(path, model, head, optimizer, scheduler, state, identity):
    import torch
    tmp = path.with_suffix('.tmp')
    torch.save({'encoder': model.state_dict(), 'category_head': head.state_dict(),
                'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                'state': state, 'identity': identity, 'rng': rng_state()}, tmp)
    tmp.replace(path)


def evaluate_dense(model, head, tokenizer, docs_tokens, val_tokens, truth, labels, val_ids, folder):
    import torch
    folder.mkdir(parents=True, exist_ok=True)
    model.eval()
    head.eval()
    docs = encode_cached(docs_tokens, model, tokenizer, folder/'documents.npy', 64, 'cuda', 'bf16', 'category catalog')
    queries = encode_cached(val_tokens, model, tokenizer, folder/'validation.npy', 64, 'cuda', 'bf16', 'category validation')
    alternatives, options = {}, {}
    for similarity in ('cosine', 'dot'):
        rows, scores = search_dense(queries, docs, similarity, topk=100, device='cuda', label='category validation')
        alternatives[similarity] = s4.recalls(rows, truth)
        options[similarity] = (rows, scores)
    chosen = max(alternatives, key=lambda key: alternatives[key]['recall_at_10'])
    rows, scores = options[chosen]
    np.savez_compressed(folder/'val_candidates.npz', indices=rows, scores=scores,
                        query_ids=np.asarray(val_ids), truth=truth)
    with torch.inference_mode():
        logits = head(torch.as_tensor(np.asarray(queries), device='cuda'))
        y = torch.as_tensor(labels, device='cuda')
        accuracy = float((logits.argmax(1)==y).float().mean().cpu())
        top5 = float((logits.topk(5,dim=1).indices==y[:,None]).any(1).float().mean().cpu())
    result = {'similarity': chosen, 'validation': alternatives[chosen], 'alternatives': alternatives,
              'category_query_accuracy_top1': accuracy, 'category_query_accuracy_top5': top5,
              'embedding_directory': str(folder)}
    write_json(folder/'metrics.json', result)
    return result


def train_category(args, root, train, val, catalog, truth_train, truth_val, cat_train, cat_val,
                   categories, val_ids, config, stop_at, out):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer
    stage3 = read_json(root/'outputs/finetuned_ltr/metrics.json')
    fine_pool, lexical_pool = s4.mine_training(root, train, truth_train,
                                               [p['item_id'] for p in catalog], stage3,
                                               root/'outputs/stage4_rerank')
    checkpoint = root/'checkpoints/finetuned_ltr/best'
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModel.from_pretrained(checkpoint, attn_implementation='sdpa').to('cuda')
    s4.seed_everything()
    head = torch.nn.Sequential(torch.nn.LayerNorm(model.config.hidden_size),
                                torch.nn.Linear(model.config.hidden_size,len(categories))).to('cuda')
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    documents = tokenizer([document_text(p) for p in catalog], truncation=True,
                            max_length=384, padding=False)['input_ids']
    parts = [[tokenizer.encode(clean(r.get('text','')), add_special_tokens=False,
                                truncation=True, max_length=512) for r in q['reviews']] for q in train]
    val_tokens = [pack_reviews(q,tokenizer) for q in val]
    decay, no_decay = [], []
    for name,parameter in model.named_parameters():
        (no_decay if name.endswith('bias') or 'LayerNorm.weight' in name else decay).append(parameter)
    optimizer = torch.optim.AdamW([
        {'params':decay, 'lr':args.learning_rate, 'weight_decay':.01},
        {'params':no_decay, 'lr':args.learning_rate, 'weight_decay':0},
        {'params':head.parameters(), 'lr':3e-4, 'weight_decay':.01},
    ])
    total_steps = math.ceil(len(train)/args.batch_size)*args.epochs
    warmup = max(1,int(.1*total_steps))
    def schedule(step):
        return step/warmup if step < warmup else max(0.,(total_steps-step)/max(1,total_steps-warmup))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,schedule)
    ckpt_dir = root/'checkpoints'/args.run_name
    ckpt_dir.mkdir(parents=True,exist_ok=True)
    last = ckpt_dir/'last.pt'
    state = {'epoch':1,'offset':0,'step':0,'total_loss':0.,'rank_loss':0.,'category_loss':0.,'count':0}
    if last.exists():
        saved = torch.load(last,map_location='cpu',weights_only=False)
        assert saved['identity']==config
        model.load_state_dict(saved['encoder']);head.load_state_dict(saved['category_head'])
        optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
        state = saved['state'];restore_rng(saved['rng']);del saved
        print('I resume category training:',state,flush=True)
    history_path = out/'category_history.json'
    history = read_json(history_path) if history_path.exists() else []
    for epoch in range(state['epoch'],args.epochs+1):
        order=np.random.default_rng(SEED+epoch).permutation(len(train))
        offset=state['offset']
        model.train();head.train();optimizer.zero_grad(set_to_none=True)
        epoch_start=time.monotonic()
        while offset < len(train) and time.monotonic() < stop_at:
            indices=order[offset:offset+args.batch_size].tolist()
            positives=[int(truth_train[i]) for i in indices]
            negatives=[d for i in indices for d in negative_pair(i,epoch,truth_train[i],fine_pool,lexical_pool)]
            doc_rows,targets=unique_documents(positives,negatives)
            q_ids=[training_query(parts[i],tokenizer,SEED+epoch*1000003+i) for i in indices]
            q_batch=padded(tokenizer,q_ids,'cuda')
            d_batch=padded(tokenizer,[documents[i] for i in doc_rows],'cuda')
            target=torch.as_tensor(targets,device='cuda',dtype=torch.long)
            category=torch.as_tensor(cat_train[indices],device='cuda',dtype=torch.long)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                q=mean_pool(model(**q_batch,return_dict=True).last_hidden_state,q_batch['attention_mask'])
                d=mean_pool(model(**d_batch,return_dict=True).last_hidden_state,d_batch['attention_mask'])
                q_cat=head(q);d_cat=head(d[target])
            logits=F.normalize(q.float(),dim=1) @ F.normalize(d.float(),dim=1).T/.05
            rank_loss=F.cross_entropy(logits,target)
            category_loss=.5*(F.cross_entropy(q_cat.float(),category)+F.cross_entropy(d_cat.float(),category))
            coefficient=args.category_weight*min(1.,(state['step']+1)/100)
            loss=rank_loss+coefficient*category_loss
            assert bool(torch.isfinite(loss))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters())+list(head.parameters()),1.)
            optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True)
            count=len(indices);offset+=count
            state.update(epoch=epoch,offset=offset,step=state['step']+1,count=state['count']+count,
                         total_loss=state['total_loss']+float(loss.detach())*count,
                         rank_loss=state['rank_loss']+float(rank_loss.detach())*count,
                         category_loss=state['category_loss']+float(category_loss.detach())*count)
            del q_batch,d_batch,q,d,q_cat,d_cat,logits,loss,rank_loss,category_loss
            if state['step']%50==0 or offset==len(train):
                print(f"  Category epoch {epoch}/{args.epochs}: {offset:,}/18,000; "
                      f"ranking={state['rank_loss']/state['count']:.3f}; "
                      f"category={state['category_loss']/state['count']:.3f}; "
                      f"{(time.monotonic()-epoch_start)/60:.1f} min",flush=True)
            if state['step']%250==0:
                save_dense_state(last,model,head,optimizer,scheduler,state,config)
        save_dense_state(last,model,head,optimizer,scheduler,state,config)
        if not state['count']:
            break
        tag=f"epoch_{epoch:02d}_step_{state['step']:06d}"
        folder=out/'category_evaluation'/tag
        evaluation=evaluate_dense(model,head,tokenizer,documents,val_tokens,truth_val,cat_val,val_ids,folder)
        encoder_dir=ckpt_dir/tag/'encoder'
        encoder_dir.mkdir(parents=True,exist_ok=True)
        model.save_pretrained(encoder_dir,safe_serialization=True);tokenizer.save_pretrained(encoder_dir)
        torch.save(head.state_dict(),encoder_dir.parent/'category_head.pt')
        entry={'tag':tag,'epoch':epoch,'partial_epoch':offset<len(train),'trained_queries':offset,
               'rank_loss':state['rank_loss']/state['count'],
               'category_loss':state['category_loss']/state['count'],
               'encoder_directory':str(encoder_dir),**evaluation}
        history=[x for x in history if x['tag']!=tag]+[entry]
        write_json(history_path,history)
        print('My category-assisted validation:',json.dumps(entry,indent=2),flush=True)
        if offset<len(train):
            break
        state.update(epoch=epoch+1,offset=0,total_loss=0.,rank_loss=0.,category_loss=0.,count=0)
        save_dense_state(last,model,head,optimizer,scheduler,state,config)
    del model,head,optimizer,scheduler,documents,parts
    release_gpu()
    return history


def cached_stage4(root, split_name, query_ids, size):
    folder=root/'outputs/stage4_rerank'
    rows=verify_candidates(folder/f'{split_name}_candidates.npz',query_ids,size)
    selected=read_json(folder/'best_cross_encoder.json')
    directory=folder/('validation_scores' if split_name=='val' else 'test_scores')/selected['tag']
    assert read_json(directory/'progress.json')['completed_queries']==len(query_ids)
    manifest=read_json(directory/'manifest.json')
    assert manifest['candidates_sha256']==s4.array_digest(rows)
    assert manifest['query_budget']==s4.QUERY_BUDGET and manifest['document_budget']==s4.DOCUMENT_BUDGET
    scores=np.load(directory/'scores.npy',mmap_mode='r')
    assert scores.shape==rows.shape and np.isfinite(scores).all()
    return rows,scores


def evaluate_grid(old_sources, category_sources, master, master_scores, mandatory, truth, out):
    """I select pool depth and rank blend by end-to-end Recall@10, not category accuracy."""
    grid=[]
    designs=[{'category_tag':None,'new_dense_weight':0.,'depth':depth} for depth in (100,200,'all')]
    for tag in category_sources:
        designs.extend({'category_tag':tag,'new_dense_weight':weight,'depth':depth}
                       for weight in (.25,.5,.75) for depth in (100,200,'all'))
    for design in designs:
        tag=design['category_tag'];weight=design['new_dense_weight']
        sources=old_sources if tag is None else old_sources+[category_sources[tag]]
        weights=[.2*(1-weight),.2*(1-weight),.6*(1-weight)]+([] if tag is None else [weight])
        pool=make_pool(sources,weights,10,mandatory,design['depth'])
        scores=align_scores(pool,master,master_scores)
        new_pairs=np.mean([len(set(int(x) for x in pool[i] if x>=0)-
                                  set(int(x) for x in mandatory[i] if x>=0)) for i in range(len(pool))])
        for alpha in (0,.25,.5,.75,1.):
            ranked=blended_rows(pool,scores,alpha)
            metric=float(np.any(ranked[:,:10]==truth[:,None],axis=1).mean())
            grid.append({**design,'cross_encoder_weight':alpha,'weights':weights,'rrf_constant':10,
                         'validation':{'recall_at_10':metric,'candidate_coverage':coverage(pool,truth)},
                         'mean_pool_size':float((pool>=0).sum(axis=1).mean()),
                         'mean_pairs_not_in_stage4_cache':float(new_pairs)})
        print('My pool comparison:',json.dumps(design),'best Recall@10:',
              max(x['validation']['recall_at_10'] for x in grid[-5:]),flush=True)
    write_json(out/'reranking_grid.json',grid)
    return grid


def run(args):
    import torch
    from transformers import AutoModel,AutoModelForSequenceClassification,AutoTokenizer
    began=time.monotonic();deadline=began+args.max_hours*3600
    root=args.root.expanduser().resolve()
    os.environ.setdefault('HF_HOME',str(root/'hf_cache'))
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    s4.seed_everything()
    out=root/'outputs'/args.run_name;out.mkdir(parents=True,exist_ok=True)
    assert shutil.disk_usage(root).free>6*1024**3,'I need at least 6 GB free for resumable checkpoints.'
    oldout=root/'outputs/stage4_rerank'
    stage4=read_json(oldout/'metrics.json')
    assert stage4['complete'] and stage4['method']=='cross_encoder_blend'
    data=root/'data/project_release'
    catalog,gold,test=[read_json(data/name) for name in ('catalog.json','train_gold.json','test_queries.json')]
    assert (len(catalog),len(gold),len(test))==(50000,20000,19858)
    ids=[p['item_id'] for p in catalog];lookup={d:i for i,d in enumerate(ids)}
    split_path=root/'splits/seed42.json'
    assert split_path.exists()
    val=ensure_split(gold,split_path)
    training_ids=set(read_json(split_path)['train_query_ids'])
    train=[q for q in gold if q['query_id'] in training_ids]
    assert len(train)==18000 and len(val)==2000
    assert {q['item_id'] for q in train}.isdisjoint(q['item_id'] for q in val)
    val_ids,test_ids=[[q['query_id'] for q in queries] for queries in (val,test)]
    truth_train=np.asarray([lookup[q['item_id']] for q in train],np.int32)
    truth_val=np.asarray([lookup[q['item_id']] for q in val],np.int32)
    categories,cat_train=category_labels(data/'category_taxonomy.txt',train)
    _,cat_val=category_labels(data/'category_taxonomy.txt',val)
    write_json(out/'category_labels.json',categories)
    assert read_json(root/'outputs/bm25/catalog_ids.json')==ids
    sources_val,sources_test=[],[]
    hashes={}
    for name in ('bm25','dense_pretrained','finetuned_ltr'):
        for split_name,query_ids,target in [('val',val_ids,sources_val),('test',test_ids,sources_test)]:
            path=root/'outputs'/name/f'{split_name}_candidates.npz'
            target.append(verify_candidates(path,query_ids,len(ids)))
            hashes[f'{name}/{split_name}']=file_digest(path)
    old_val,old_val_scores=cached_stage4(root,'val',val_ids,len(ids))
    old_test,old_test_scores=cached_stage4(root,'test',test_ids,len(ids))
    alpha4=stage4['best_cross_encoder']['selected']['cross_encoder_weight']
    baseline_val=s4.rerank(old_val,old_val_scores,alpha4)
    baseline_test=s4.rerank(old_test,old_test_scores,alpha4)
    baseline_metric=float(np.any(baseline_val[:,:10]==truth_val[:,None],axis=1).mean())
    assert abs(baseline_metric-stage4['validation']['recall_at_10'])<1e-9
    filename=f'{args.student_id}_final.csv'
    baseline_dir=out/'stage4_fallback';baseline_dir.mkdir(exist_ok=True)
    save_submission(baseline_dir/filename,test,baseline_test,ids)
    assert file_digest(baseline_dir/filename)==file_digest(oldout/filename), 'My saved scores must reproduce Stage 4 exactly.'
    print('My Stage 4 fallback is preserved. Validation Recall@10:',baseline_metric,flush=True)
    model_dir=root/'checkpoints/stage4_rerank/best'
    assert read_json(model_dir/'selection.json')==stage4['best_cross_encoder']
    for path in [model_dir/'model.safetensors',root/'checkpoints/finetuned_ltr/best/model.safetensors']:
        assert path.exists()
        hashes[str(path.relative_to(root))]=file_digest(path)
    for name in ('catalog.json','train_gold.json','test_queries.json','category_taxonomy.txt'):
        hashes[name]=file_digest(data/name)
        if name!='category_taxonomy.txt':
            assert hashes[name]==stage4['config']['inputs_sha256'][name]
    identity={'seed':SEED,'epochs':args.epochs,'batch_size':args.batch_size,
              'learning_rate':args.learning_rate,'category_head_learning_rate':3e-4,
              'category_weight':args.category_weight,'category_weight_ramp_steps':100,
              'category_count':500,'category_objective':'mean query and positive-document category cross-entropy',
              'category_head':'shared LayerNorm + Linear; no category filtering',
              'ranking_objective':'in-batch contrastive CE / temperature .05 with two updated hard negatives',
              'initialization':'Stage 3 best encoder; Stage 4 best cross-encoder stays frozen',
              'doc_length':384,'query_length':512,'split_sha256':file_digest(split_path),
              'source_sha256':file_digest(Path(__file__)),'inputs_sha256':hashes,
              'rerank_query_budget':s4.QUERY_BUDGET,'rerank_document_budget':s4.DOCUMENT_BUDGET,
              'old_cross_encoder_selection':stage4['best_cross_encoder'],
              'category_effect_isolated':False,'external_llm_api_calls':0}
    if (out/'config.json').exists():
        assert read_json(out/'config.json')==identity,'I need a new run name after changing model settings.'
    else:
        write_json(out/'config.json',identity)
    shutil.copy2(oldout/filename,out/filename)
    print('My Stage 5 configuration:',json.dumps(identity,indent=2),flush=True)
    write_json(out/'final_selection.json',{'method':'stage4_fallback','validation_recall_at_10':baseline_metric,
                                          'complete':False,'csv':str(out/filename)})
    key=s4.fingerprint(identity)
    print('I first test wider pools from my existing retrievers.',flush=True)
    tokenizer=AutoTokenizer.from_pretrained(model_dir)
    documents=tokenizer([document_text(p) for p in catalog],add_special_tokens=False,
                         truncation=True,max_length=s4.DOCUMENT_BUDGET)['input_ids']
    val_queries=[s4.balanced_query(parts,tokenizer.sep_token_id) for parts in s4.query_parts(val,tokenizer)]
    model=AutoModelForSequenceClassification.from_pretrained(model_dir,attn_implementation='sdpa').to('cuda').eval()
    wide_val=union_rows(sources_val)
    wide_scores,rate,complete=score_incremental(model,tokenizer,val_queries,documents,wide_val,
                    out/'scores/old_wide_validation',key,(old_val,old_val_scores),args.inference_batch,deadline-900)
    category_history=[];grid=[];master_val=wide_val;master_scores=wide_scores
    if complete:
        grid=evaluate_grid(sources_val,{},wide_val,wide_scores,baseline_val,truth_val,out)
        if rate is None:
            empty_rows=np.full((32,1),-1,np.int32);empty_scores=np.full((32,1),-np.inf,np.float32)
            _,rate,_=score_incremental(model,tokenizer,val_queries[:32],documents,old_val[:32],
                     out/'scores/speed_check',key,(empty_rows,empty_scores),args.inference_batch,deadline-900)
        assert rate is not None and rate>0
        write_json(out/'inference_speed.json',{'new_pairs_per_second':rate})
        print(f'My measured cross-encoder rate is {rate:.0f} new pairs/s.',flush=True)
    del model
    release_gpu()
    if complete:
        # I reserve a conservative extra 300 pairs/query, validation, test encoding and finalization.
        inference_reserve=len(test)*300/max(1,rate)*1.4+1800
        train_stop=min(began+args.train_hours*3600,deadline-inference_reserve)
        existing_history=out/'category_history.json'
        if time.monotonic()<train_stop:
            print('I start category-assisted continuation training.',flush=True)
            category_history=train_category(args,root,train,val,catalog,truth_train,truth_val,
                       cat_train,cat_val,categories,val_ids,identity,train_stop,out)
        elif existing_history.exists():
            category_history=read_json(existing_history)
        else:
            print('My measured inference cost leaves no safe training window; I retain the wider-pool experiment.',flush=True)
        new_sources={}
        for entry in category_history:
            path=Path(entry['embedding_directory'])/'val_candidates.npz'
            new_sources[entry['tag']]=verify_candidates(path,val_ids,len(ids))
        if new_sources:
            master_val=union_rows(sources_val+list(new_sources.values()))
            model=AutoModelForSequenceClassification.from_pretrained(model_dir,attn_implementation='sdpa').to('cuda').eval()
            expanded_key=s4.fingerprint({'base':key,'tags':list(new_sources)})
            expanded,extra_rate,expanded_complete=score_incremental(model,tokenizer,val_queries,documents,
                   master_val,out/'scores'/('category_wide_validation_'+expanded_key),
                   expanded_key,(wide_val,wide_scores),
                   args.inference_batch,deadline-900)
            del model
            release_gpu()
            if expanded_complete:
                master_scores=expanded
                rate=extra_rate or rate
                grid=evaluate_grid(sources_val,new_sources,master_val,master_scores,baseline_val,truth_val,out)
            else:
                master_val,master_scores=wide_val,wide_scores
                print('I retain completed old-pool comparisons; expanded validation was incomplete.',flush=True)

    # I compare full configurations and avoid spending test time on a validation loser.
    candidates=sorted([x for x in grid if x['validation']['recall_at_10']>baseline_metric],
                       key=lambda x:(-x['validation']['recall_at_10'],x['mean_pairs_not_in_stage4_cache']))
    selected=None
    for choice in candidates:
        estimate=choice['mean_pairs_not_in_stage4_cache']*len(test)/max(1,rate)*1.5
        estimate+=900 if choice['category_tag'] is not None else 300
        if time.monotonic()+estimate<deadline:
            selected=choice
            print('My best time-feasible configuration:',json.dumps(selected,indent=2),flush=True)
            break
    final_test=baseline_test;final_val=baseline_val;final_method='stage4_fallback'
    scored_test_complete=True
    if selected is not None:
        selected_tag=selected['category_tag'];test_sources=list(sources_test)
        if selected_tag is not None:
            entry=next(x for x in category_history if x['tag']==selected_tag)
            dense_model=AutoModel.from_pretrained(entry['encoder_directory'],attn_implementation='sdpa').to('cuda').eval()
            dense_tokenizer=AutoTokenizer.from_pretrained(entry['encoder_directory'])
            tokens=[pack_reviews(q,dense_tokenizer) for q in test]
            folder=Path(entry['embedding_directory'])
            queries=encode_cached(tokens,dense_model,dense_tokenizer,folder/'test.npy',64,'cuda','bf16','category test')
            doc_vectors=np.load(folder/'documents.npy',mmap_mode='r')
            rows,scores=search_dense(queries,doc_vectors,entry['similarity'],topk=100,device='cuda',label='category test')
            np.savez_compressed(folder/'test_candidates.npz',indices=rows,scores=scores,query_ids=np.asarray(test_ids))
            test_sources.append(rows)
            del dense_model,dense_tokenizer,tokens,queries,doc_vectors
            release_gpu()
        test_pool=make_pool(test_sources,selected['weights'],10,baseline_test,selected['depth'])
        np.savez_compressed(out/'selected_test_candidates.npz',indices=test_pool,query_ids=np.asarray(test_ids))
        test_queries=[s4.balanced_query(parts,tokenizer.sep_token_id) for parts in s4.query_parts(test,tokenizer)]
        model=AutoModelForSequenceClassification.from_pretrained(model_dir,attn_implementation='sdpa').to('cuda').eval()
        selected_key=s4.fingerprint({'base':key,'selected':selected})
        test_scores,_,scored_test_complete=score_incremental(model,tokenizer,test_queries,documents,test_pool,
                 out/'scores'/('selected_test_'+selected_key),selected_key,
                 (old_test,old_test_scores),args.inference_batch,deadline)
        if scored_test_complete:
            final_test=blended_rows(test_pool,test_scores,selected['cross_encoder_weight'])
            val_sources=list(sources_val)
            if selected_tag is not None:
                entry=next(x for x in category_history if x['tag']==selected_tag)
                val_sources.append(verify_candidates(Path(entry['embedding_directory'])/'val_candidates.npz',val_ids,len(ids)))
            pool=make_pool(val_sources,selected['weights'],10,baseline_val,selected['depth'])
            final_val=blended_rows(pool,align_scores(pool,master_val,master_scores),selected['cross_encoder_weight'])
            assert abs(float(np.any(final_val[:,:10]==truth_val[:,None],axis=1).mean())-
                       selected['validation']['recall_at_10'])<1e-9
            final_method='category_assisted_hybrid_rerank' if selected_tag else 'wider_pool_rerank'
        del model
        release_gpu()
    save_submission(out/filename,test,final_test,ids)
    metric=float(np.any(final_val[:,:10]==truth_val[:,None],axis=1).mean())
    result={'method':final_method,'validation':{'recall_at_10':metric},
            'baseline_stage4_validation':baseline_metric,'baseline_stage4_public_kaggle':.68697,
            'selected_proposal':selected,'selected_test_scoring_complete':scored_test_complete,
            'complete':True,'category_history':category_history,'config':identity,
            'comparisons':grid,'cross_encoder_retrained':False,'category_hard_filtering':False,
            'category_effect_isolated':False,'selection':'Original validation only; no automatic Kaggle selection',
            'seconds_this_invocation':round(time.monotonic()-began,1),'soft_budget_hours':args.max_hours,
            'external_llm_api_calls':0,'final_csv':str(out/filename),
            'packages':{name:importlib.metadata.version(name) for name in ('torch','transformers','numpy','scipy')}}
    write_json(out/'metrics.json',result)
    write_json(out/'final_selection.json',{k:v for k,v in result.items() if k not in ('comparisons','config','category_history')})
    with (out/'validation_diagnostics.jsonl').open('w') as handle:
        for i,q in enumerate(val):
            row={'query_id':q['query_id'],'correct_item_id':q['item_id'],
                 'stage4_hit10':bool(truth_val[i] in baseline_val[i,:10]),
                 'stage5_hit10':bool(truth_val[i] in final_val[i,:10]),
                 'stage5_top10':[ids[int(d)] for d in final_val[i,:10]]}
            handle.write(json.dumps(row)+'\n')
    print('\nMY STAGE 5 IS COMPLETE',flush=True)
    print('My selected method:',final_method,'validation Recall@10:',metric,flush=True)
    print('My submission:',out/filename,flush=True)
    print('My Stage 4 submission and checkpoints are unchanged.',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--student-id',default='2026952795')
    parser.add_argument('--run-name',default='stage5_category')
    parser.add_argument('--epochs',type=int,default=3)
    parser.add_argument('--batch-size',type=int,default=12)
    parser.add_argument('--learning-rate',type=float,default=1e-5)
    parser.add_argument('--category-weight',type=float,default=.1)
    parser.add_argument('--inference-batch',type=int,default=96)
    parser.add_argument('--max-hours',type=float,default=4.5)
    parser.add_argument('--train-hours',type=float,default=1.5)
    args=parser.parse_args()
    assert args.epochs>=1 and args.batch_size>=2 and args.learning_rate>0 and args.category_weight>=0
    assert args.max_hours>0 and args.train_hours>=0 and args.inference_batch>=1
    root=args.root.expanduser().resolve()
    lock_path=root/'logs'/f'{args.run_name}.lock';lock_path.parent.mkdir(parents=True,exist_ok=True)
    with lock_path.open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('My Stage 5 worker is already running.')
        status_path=root/'outputs'/args.run_name/'runtime.json'
        state={'state':'running','pid':os.getpid(),'started_unix':time.time()}
        write_json(status_path,state)
        try:run(args)
        except BaseException as error:
            state.update(state='failed',error_type=type(error).__name__,error=str(error),finished_unix=time.time())
            write_json(status_path,state)
            raise
        else:
            state.update(state='complete',finished_unix=time.time());write_json(status_path,state)


if __name__=='__main__':
    main()
