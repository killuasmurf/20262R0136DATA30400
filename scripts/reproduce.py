"""I run all five training/evaluation stages without notebook edits."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def file_hash(path):
    digest=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def main():
    repo=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-dir',type=Path,default=repo/'data/project_release')
    parser.add_argument('--work-dir',type=Path,default=repo/'work/training')
    parser.add_argument('--from-stage',type=int,choices=range(1,6),default=1)
    parser.add_argument('--plan-only',action='store_true')
    args=parser.parse_args()
    data=args.data_dir.expanduser().resolve();work=args.work_dir.expanduser().resolve()
    expected=json.loads((repo/'configs/final_selection_portable.json').read_text())
    target=work/'data/project_release'
    if not args.plan_only:
        for name,digest in expected['data_sha256'].items():
            assert file_hash(data/name)==digest,f'Data mismatch: {name}'
        (work/'data').mkdir(parents=True,exist_ok=True)
        if target.is_symlink():assert target.resolve()==data
        elif not target.exists():target.symlink_to(data,target_is_directory=True)
        else:assert target.resolve()==data,'I use a fresh work directory or point --data-dir at its existing data.'
        (work/'splits').mkdir(exist_ok=True)
        split=work/'splits/seed42.json';saved=repo/'splits/seed42.json'
        if split.exists():assert split.read_bytes()==saved.read_bytes()
        else:shutil.copy2(saved,split)
    common=['--root',str(work),'--student-id','2026952795']
    source=repo/'src'
    commands=[
        [sys.executable,'-u',str(source/'bm25_baseline.py'),*common],
        [sys.executable,'-u',str(source/'dense_retrieval.py'),*common,
         '--revision',expected['pretrained_revision']],
        [sys.executable,'-u',str(source/'finetune_retrieval.py'),*common,'--epochs','2'],
        [sys.executable,'-u',str(source/'stage4_rerank.py'),*common,'--epochs','4','--max-hours','48'],
        [sys.executable,'-u',str(source/'stage5_category.py'),*common,'--epochs','3',
         '--max-hours','48','--train-hours','24'],
    ]
    environment=dict(os.environ)
    environment['HF_HOME']=str(work/'hf_cache')
    environment['TOKENIZERS_PARALLELISM']='false'
    # I pin Stage 4's pretrained starting revision using its existing source-manifest interface.
    if not args.plan_only:
        stage4=work/'outputs/stage4_rerank';stage4.mkdir(parents=True,exist_ok=True)
        manifest=stage4/'model_source.json'
        recorded=json.loads((repo/'results/stage4_rerank/model_source.json').read_text())
        if manifest.exists():assert json.loads(manifest.read_text())==recorded
        else:manifest.write_text(json.dumps(recorded,indent=2))
    for stage,command in enumerate(commands,1):
        if stage<args.from_stage:continue
        print('STAGE',stage,':',subprocess.list2cmdline(command),flush=True)
        if not args.plan_only:subprocess.run(command,check=True,env=environment)
    if not args.plan_only:
        original=work/'outputs/stage5_category/2026952795_final.csv'
        destination=repo/'predictions/retrained_final.csv';destination.parent.mkdir(exist_ok=True)
        shutil.copy2(original,destination)
        print('My retrained submission:',destination,flush=True)


if __name__=='__main__':main()
