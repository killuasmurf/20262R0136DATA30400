"""I reproduce the selected Stage 5 prediction from saved encoders and reranker."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import argparse
import gc
import json
from pathlib import Path
import sys

REPO=Path(__file__).resolve().parent
sys.path.insert(0,str(REPO/'src'))
import numpy as np
from bm25_baseline import read_json,write_json,file_digest,make_counts,catalog_text,bm25_weights,retrieve,save_submission
from dense_retrieval import document_text,pack_reviews,encode_cached,search_dense,rrf
import stage4_rerank as s4
import stage5_category as s5


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-dir',type=Path,default=REPO/'data/project_release')
    parser.add_argument('--artifacts-dir',type=Path,default=REPO/'artifacts')
    parser.add_argument('--work-dir',type=Path,default=REPO/'work/inference')
    parser.add_argument('--output',type=Path,default=REPO/'predictions/reproduced_final.csv')
    args=parser.parse_args()
    root=args.work_dir.expanduser().resolve();root.mkdir(parents=True,exist_ok=True)
    artifacts=args.artifacts_dir.expanduser().resolve()
    os.environ.setdefault('HF_HOME',str(root/'hf_cache'))
    import torch
    from transformers import AutoModel,AutoTokenizer,AutoModelForSequenceClassification
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'I need an L4-class CUDA GPU with BF16 support.'
    s4.seed_everything()
    manifest=read_json(artifacts/'selection.json')
    expected=read_json(REPO/'configs/final_selection_portable.json')
    assert manifest==expected,'I need the checkpoint bundle matching this repository.'
    for name,digest in manifest['artifact_sha256'].items():
        assert file_digest(artifacts/name)==digest,f'Checkpoint mismatch: {name}'
    data=args.data_dir.expanduser().resolve()
    for name in ['catalog.json','test_queries.json']:
        assert file_digest(data/name)==manifest['data_sha256'][name],f'Data mismatch: {name}'
    inputs={'artifacts':manifest,'data_directory':str(data),'encoder_precision':'bf16','pair_batch_size':96}
    if (root/'manifest.json').exists():
        assert read_json(root/'manifest.json')==inputs,'I use a new work directory when changing inputs.'
    else:write_json(root/'manifest.json',inputs)
    catalog=read_json(data/'catalog.json');test=read_json(data/'test_queries.json')
    ids=[p['item_id'] for p in catalog]
    assert len(ids)==50000 and len(test)==19858
    print('I retrieve BM25 candidates from the complete catalog.',flush=True)
    counts,vocab=make_counts([catalog_text(p) for p in catalog])
    weights,_=bm25_weights(counts,1.2,.75)
    bm,_,_=retrieve(test,vocab,weights,topk=100,label='final BM25')
    del counts,vocab,weights
    results=[]
    for label,model_path,revision,similarity in [
        ('pretrained',manifest['pretrained_model_id'],manifest['pretrained_revision'],manifest['pretrained_similarity']),
        ('stage3',str(artifacts/'stage3_encoder'),None,manifest['stage3_similarity']),
        ('category',str(artifacts/'category_encoder'),None,manifest['category_similarity']),
    ]:
        print('I encode and retrieve:',label,flush=True)
        folder=root/label;folder.mkdir(exist_ok=True)
        options={'revision':revision} if revision is not None else {}
        tokenizer=AutoTokenizer.from_pretrained(model_path,**options)
        model=AutoModel.from_pretrained(model_path,attn_implementation='sdpa',**options).to('cuda').eval()
        docs=tokenizer([document_text(p) for p in catalog],truncation=True,max_length=384,padding=False)['input_ids']
        queries=[pack_reviews(q,tokenizer) for q in test]
        d=encode_cached(docs,model,tokenizer,folder/'documents.npy',64,'cuda','bf16',label+' catalog')
        q=encode_cached(queries,model,tokenizer,folder/'queries.npy',64,'cuda','bf16',label+' queries')
        rows,_=search_dense(q,d,similarity,topk=100,device='cuda',label=label)
        results.append(rows)
        del model,tokenizer,docs,queries,d,q
        gc.collect();torch.cuda.empty_cache()
    pre,fine,category=results
    old_hybrid=rrf(bm,fine,manifest['stage3_hybrid']['dense_weight'],manifest['stage3_hybrid']['rrf_constant'])
    old_pool=s4.build_candidates([bm,pre,fine],manifest['stage4_fusion'],old_hybrid,100)
    ce_path=artifacts/'cross_encoder'
    ce_tokenizer=AutoTokenizer.from_pretrained(ce_path)
    ce=AutoModelForSequenceClassification.from_pretrained(ce_path,attn_implementation='sdpa').to('cuda').eval()
    docs=ce_tokenizer([document_text(p) for p in catalog],add_special_tokens=False,
                      truncation=True,max_length=s4.DOCUMENT_BUDGET)['input_ids']
    queries=[s4.balanced_query(p,ce_tokenizer.sep_token_id) for p in s4.query_parts(test,ce_tokenizer)]
    old_scores,_=s4.score_pairs(ce,ce_tokenizer,queries,docs,old_pool,root/'stage4_scores',
                                s4.fingerprint(inputs),96)
    old_predictions=s4.rerank(old_pool,old_scores,manifest['stage4_cross_encoder_weight'])
    setting=manifest['stage5_selection']
    pool=s5.make_pool([bm,pre,fine,category],setting['weights'],setting['rrf_constant'],
                      old_predictions,setting['depth'])
    scores,_,complete=s5.score_incremental(ce,ce_tokenizer,queries,docs,pool,root/'stage5_scores',
                                           s4.fingerprint(inputs),(old_pool,old_scores),96)
    assert complete
    prediction=s5.blended_rows(pool,scores,setting['cross_encoder_weight'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    save_submission(args.output,test,prediction,ids)
    actual=file_digest(args.output)
    print('My reproduced CSV:',args.output,flush=True)
    print('SHA-256:',actual,flush=True)
    print('Exact match with submitted CSV:',actual==manifest['submitted_csv_sha256'],flush=True)
    write_json(root/'reproduction_check.json',{'csv_sha256':actual,
                'submitted_csv_sha256':manifest['submitted_csv_sha256'],
                'byte_identical':actual==manifest['submitted_csv_sha256']})


if __name__=='__main__':main()
