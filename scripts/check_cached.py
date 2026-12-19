"""I verify saved predictions using NumPy, without loading model libraries."""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
REPO=Path(__file__).resolve().parents[1]


def read_json(path):return json.loads(Path(path).read_text())


def file_digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def load_function(path,name,namespace):
    # I load only the already-verified experiment function, excluding unrelated library imports.
    tree=ast.parse(path.read_text())
    node=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name==name)
    module=ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]))
    exec(compile(module,str(path),'exec'),namespace)
    return namespace[name]


def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);args=p.parse_args()
    project=args.project.resolve();out=project/'outputs/stage5_category'
    metrics=read_json(out/'metrics.json');setting=metrics['selected_proposal']
    assert metrics['complete'] and metrics['selected_test_scoring_complete']
    assert file_digest(REPO/'src/stage5_category.py')==metrics['config']['source_sha256']
    blend=load_function(REPO/'src/stage5_category.py','blended_rows',{'np':np})
    save_submission=load_function(REPO/'src/bm25_baseline.py','save_submission',{'csv':csv})
    with np.load(out/'selected_test_candidates.npz',allow_pickle=False) as saved:
        candidates=saved['indices'];query_ids=saved['query_ids'].tolist()
    expected=hashlib.sha256(np.ascontiguousarray(candidates).tobytes()).hexdigest()
    caches=[path.parent for path in (out/'scores').glob('selected_test_*/manifest.json')
            if read_json(path)['rows_sha256']==expected]
    assert len(caches)==1,'I need exactly one completed cache matching my selected candidates.'
    cache=caches[0]
    assert read_json(cache/'progress.json')['completed_queries']==19858
    scores=np.load(cache/'scores.npy',mmap_mode='r')
    prediction=blend(candidates,scores,setting['cross_encoder_weight'])
    data=project/'data/project_release'
    queries=read_json(data/'test_queries.json');catalog=read_json(data/'catalog.json')
    assert query_ids==[q['query_id'] for q in queries]
    folder=REPO/'work/verification';folder.mkdir(parents=True,exist_ok=True)
    target=folder/'from_saved_scores.csv'
    save_submission(target,queries,prediction,[item['item_id'] for item in catalog])
    submitted=out/'2026952795_final.csv'
    assert file_digest(target)==file_digest(submitted),'My cache must reproduce the submitted CSV exactly.'
    assert (REPO/'predictions/2026952795_final.csv').read_bytes()==submitted.read_bytes()
    print('PASS: saved Stage 5 scores reproduce the submitted CSV byte for byte (NumPy-only check).')


if __name__=='__main__':main()
