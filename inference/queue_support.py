"""Atomic work claims and stage completion receipts for this one local run."""
from pathlib import Path
import json
import os
import time

OUT=Path(__file__).resolve().parents[1]


def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=1));tmp.replace(path)


def status(stage,worker,state,**details):
    dump(OUT/'workers'/f'{stage}_{worker}.json',dict(stage=stage,worker=str(worker),state=state,pid=os.getpid(),time=time.time(),**details))


def claim(stage,tag):
    path=OUT/'locks'/stage/(tag+'.json');path.parent.mkdir(parents=True,exist_ok=True)
    for attempt in range(2):
        try:
            fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
            with os.fdopen(fd,'w') as file:json.dump(dict(pid=os.getpid(),time=time.time()),file)
            return path
        except FileExistsError:
            try:
                owner=json.loads(path.read_text())
                os.kill(int(owner['pid']),0)
                return None
            except ProcessLookupError:
                try:path.unlink()
                except FileNotFoundError:pass
            except (json.JSONDecodeError,KeyError,PermissionError,FileNotFoundError):
                return None
    return None


def release(path):
    if path is None:return
    try:
        owner=json.loads(path.read_text())
        if owner['pid']==os.getpid():path.unlink()
    except FileNotFoundError:pass


def state(stage,row):
    tag=row['tag']
    if stage=='cache':
        failed=OUT/'cache_failures'/(tag+'.json')
        if failed.exists():return 'failed'
        return 'complete' if Path(row['cache']).exists() and Path(row['cache']).with_suffix('.json').exists() else None
    folder='stage2_ours' if stage=='decode' else 'recgen'
    receipt=OUT/folder/tag/'done.json' if stage=='decode' else OUT/folder/(tag+'.json')
    if not receipt.exists():return None
    value=json.loads(receipt.read_text())
    return 'failed' if value.get('error') else 'complete'


def pending(stage,rows):
    # Re-scans keep stage workers independent of static shard counts, and permit helpers to join later.
    for row in rows:
        if state(stage,row):continue
        if stage=='decode' and not state('cache',row):continue
        lock=claim(stage,row['tag'])
        if lock:
            if state(stage,row):release(lock);continue
            yield row,lock


def all_done(stage,rows):
    return all(state(stage,row) is not None for row in rows)
