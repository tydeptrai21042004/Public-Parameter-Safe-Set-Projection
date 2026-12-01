"""Deterministic task scheduling and bounded execution for the fast protocol."""
import json, os, time, multiprocessing as mp
from pathlib import Path
from collections import defaultdict

FAST_METHODS=['proposal_msscp','dm_qim','stdm_qim','dc_dm','dc_stdm','hess_nha2023','qwt_qsvd_zhang2022_blind','camd_qim2024','hahn_dm2026']
DETECTION_IDS={'clean','N02','N14','N26','N37','N44','N56','R02','R05','R08','R11','R14','R17','R20','R23'}
SENSITIVITY_IDS={'clean','N02','N05','N14','N26','N37','N44','R02','R05','R08','R11','R17','R20'}

def atomic_json(path,obj):
    path=Path(path); tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2)); tmp.replace(path)

def deadline_reached():
    return time.time()>=float(os.environ.get('MSSCP_DEADLINE','inf'))

def worker_count(value='auto'):
    n=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1)
    # Kaggle CPU quota may be lower than the affinity mask.
    try:
        q,p=Path('/sys/fs/cgroup/cpu.max').read_text().split()
        if q!='max': n=min(n,max(1,int(q)//int(p)))
    except (OSError,ValueError): pass
    try:
        mem=int(Path('/sys/fs/cgroup/memory.max').read_text().strip()); n=min(n,max(1,mem//(2*1024**3)))
    except (OSError,ValueError): pass
    return max(1,min(n,8)) if value=='auto' else max(1,int(value))

def parallel_results(fn,tasks,workers,initializer,initargs):
    if not tasks: return
    # Spawn prevents inheriting active BLAS, Numba or Playwright state.
    if workers==1 and 'MSSCP_DEADLINE' not in os.environ:
        initializer(*initargs)
        try:
            for task in tasks: yield fn(task)
        finally:
            from .runner import _WORKER
            _WORKER['engine'].__exit__(None,None,None)
            _WORKER['engine'].browser=_WORKER['engine'].p=None
        return
    pool=mp.get_context('spawn').Pool(workers,initializer=initializer,initargs=initargs)
    finished=False
    try:
        it=pool.imap_unordered(fn,tasks,chunksize=1)
        for _ in tasks:
            while not deadline_reached():
                try: result=it.next(timeout=2); break
                except mp.TimeoutError: continue
            else: return
            yield result
        finished=True
    finally:
        if finished: pool.close()
        else: pool.terminate()
        pool.join()

def progress(out,track,total,done,failed,start,initial=0,final=False):
    elapsed=time.monotonic()-start; rate=(done-initial+failed)/max(elapsed,1e-9)
    pending=max(0,total-done-failed)
    atomic_json(Path(out)/f'progress_{track}.json',dict(track=track,planned=total,complete=done,failed=failed,pending=pending,elapsed_seconds=elapsed,eta_seconds=pending/rate if rate else None,status=('complete' if done==total else 'incomplete') if final else 'running'))

def stratified_hosts(hosts,limit):
    if limit is None or limit>=len(hosts): return hosts
    groups=defaultdict(list)
    for h in hosts: groups[h['dataset']].append(h)
    result=[]
    while len(result)<limit:
        for g in groups.values():
            if g and len(result)<limit: result.append(g.pop(0))
    return result
