"""Time-budgeted orchestration, with explicit completeness and ZIP export."""
import json, os, signal, subprocess, sys, time, zipfile, sqlite3, csv, shutil
from pathlib import Path
from watermark_pipeline.revision.fast_runtime import FAST_METHODS, DETECTION_IDS, SENSITIVITY_IDS, atomic_json, worker_count


def launch(cmd, deadline, env):
    if time.time()>=deadline: return 'not_started',None
    e={**env,'MSSCP_DEADLINE':str(deadline-20)}
    print('\n=== '+ ' '.join(map(str,cmd))+' ===',flush=True)
    p=subprocess.Popen(cmd,env=e,start_new_session=True)
    try:
        rc=p.wait(timeout=max(1,deadline-time.time())); return ('finished' if rc==0 else 'failed'),rc
    except subprocess.TimeoutExpired:
        os.killpg(p.pid,signal.SIGTERM)
        try: p.wait(timeout=5)
        except subprocess.TimeoutExpired: os.killpg(p.pid,signal.SIGKILL); p.wait()
        return 'deadline',p.returncode


def package(out,deadline):
    dest=out.with_suffix('.zip'); temp=dest.with_suffix('.part.zip')
    # Result CSV/DB and run metadata are mandatory; embedding/negative caches are
    # optional accelerators. Store them last, only while the time reserve permits.
    # Flush committed WAL records after a forced stop before archiving the DB.
    for db in out.rglob('cases.sqlite'):
        conn=sqlite3.connect(db,timeout=2)
        try: conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        finally: conn.close()
    files=[p for p in out.rglob('*') if p.is_file() and not p.name.endswith(('.tmp','.part','.tmp.sqlite','-shm','-wal'))]
    files.sort(key=lambda p:(any(x in p.relative_to(out).parts for x in ('embeddings','negative_cache','checkpoints')),str(p)))
    skipped=0
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for p in files:
            if time.time()>=deadline-20:
                skipped+=1; continue
            z.write(p,str(p.relative_to(out.parent)))
        z.writestr(out.name+'/archive_status.json',json.dumps({'skipped_files_due_to_deadline':skipped},indent=2))
    temp.replace(dest); print('ZIP:',dest,flush=True)
    return dest


def orchestrate(args):
    started=time.time(); budget=args.time_budget_hours*3600
    if not 0<args.time_budget_hours<=11.5: raise SystemExit('Choose a positive time budget no greater than 11.5 hours.')
    deadline=started+budget; reserve=min(1800,max(30,budget*.08)); compute_end=deadline-reserve
    root=Path(__file__).resolve().parents[1]; script=root/'scripts/run_revision.py'
    out=Path(args.output).resolve(); data=Path(args.data_dir).resolve()
    # Isolate changed protocol from V25 outputs and from other execution modes.
    if args.output=='revision_results': out=out.with_name('revision_results_'+args.mode+'_v26')
    if args.data_dir=='revision_data': data=data.with_name('revision_data_'+args.mode+'_v26')
    out.mkdir(parents=True,exist_ok=True)
    fast=args.mode=='fast'; smoke=args.mode=='smoke'; workers=worker_count(args.workers or 'auto')
    methods=FAST_METHODS if not smoke else ['proposal_msscp','dm_qim']
    if args.methods not in (['primary'],['all']): raise SystemExit('Fast protocol fixes method selection; use --mode full for custom methods.')
    dev=10 if fast else 2; test=10 if fast else 2; negatives=1000 if fast else 8
    hosts=None if fast else (1 if smoke else 3)
    # Smoke/pilot intentionally use tiny local disjoint datasets unless --download.
    download=fast or args.download
    env={**os.environ,'MSSCP_FAST':'1','MSSCP_NUM_THREADS':'1','PYTHONUNBUFFERED':'1','MPLBACKEND':'Agg'}
    base=[sys.executable,str(script),'--mode','full','--data-dir',str(data),'--output',str(out),'--seed',str(args.seed),'--workers',str(workers),'--dev-per-source',str(dev),'--test-per-source',str(test),'--negative-hosts',str(negatives),'--quantile',str(args.quantile),'--weight',str(args.weight),'--resume']
    config={'version':'26','mode':args.mode,'seed':args.seed,'workers':workers,'dev_per_source':dev,'test_per_source':test,'negative_hosts':negatives,'methods':methods,'normal_conditions':60,'operational_conditions':24,'diagnostic_host_limit':12 if fast else hosts,'ablation_host_limit':8 if fast else hosts,'sensitivity_dev_limit':12 if fast else hosts,'sensitivity_conditions':sorted(SENSITIVITY_IDS),'detection_conditions':sorted(DETECTION_IDS),'download':download,'quantile':args.quantile,'weight':args.weight}
    cfg=out/'fast_config.json'
    if cfg.exists():
        old=json.loads(cfg.read_text()); old.pop('workers',None); compare={k:v for k,v in config.items() if k!='workers'}
        if old!=compare: raise SystemExit('Protocol changed: choose a fresh output directory.')
    atomic_json(cfg,config)
    stages=[]
    def add(name,weight,extra): stages.append((name,weight,base+['--track',name]+extra))
    if not (data/'manifest.json').exists(): add('prepare',.5,['--download'] if download else [])
    else:
        mf=json.loads((data/'manifest.json').read_text())
        if fast:
            from collections import Counter
            counts=Counter((r['dataset'],r['split']) for r in mf['hosts']); expected={('bundled','test'):12,('div2k','test'):10,('coco','test'):10,('div2k','development'):10,('coco','development'):10,('coco','negative_calibration'):500,('coco','negative_test'):500}
            if mf['mode']!='expanded' or counts!=expected: raise SystemExit('Existing manifest does not match fast protocol; choose fresh --data-dir.')
    if not (out/'public_profile.json').exists(): add('calibrate',.7,[])
    common=['--methods',*methods]+(['--max-hosts',str(hosts)] if hosts else [])
    short=['--case-limit','2'] if smoke else (['--case-limit','5'] if not fast else [])
    add('normal',2.5,common+short)
    add('operational',2.5,common+short)
    add('diagnostics',.5,['--methods',*methods,'--max-hosts',str(12 if fast else hosts)]+short)
    add('detection',2.,['--methods',*methods,'--condition-ids',*sorted(DETECTION_IDS)]+short)
    add('ablation',.65,['--max-hosts',str(8 if fast else hosts),'--condition-ids',*sorted(SENSITIVITY_IDS)]+short)
    add('hyperparameters',.85,['--sensitivity-dev-limit',str(12 if fast else hosts),'--condition-ids',*sorted(SENSITIVITY_IDS)]+short)
    add('baseline-validation',.25,['--methods',*[m for m in methods if m!='proposal_msscp'],'--max-hosts','1' if smoke else '2'])
    status={'mode':args.mode,'budget_hours':args.time_budget_hours,'stages':{},'status':'running'}; atomic_json(out/'pipeline_status.json',status)
    prerequisite=True
    for i,(name,weight,cmd) in enumerate(stages):
        remaining=max(0,compute_end-time.time()); stage_end=min(compute_end,time.time()+remaining*weight/sum(w for _,w,_ in stages[i:]))
        if not prerequisite: state,rc='blocked',None
        else: state,rc=launch(cmd,stage_end,env)
        loc=out/('ablation' if name=='ablation' else 'hyperparameters' if name=='hyperparameters' else '')
        prog=loc/f'progress_{"all" if name=="hyperparameters" else name}.json'
        record={'process':state,'returncode':rc,'budget_seconds':max(0,stage_end-(compute_end-remaining))}
        if prog.exists():
            record['coverage']=json.loads(prog.read_text())
            if record['coverage']['status']!='complete': state='incomplete'
        if name in ('normal','operational','diagnostics','detection','ablation','hyperparameters') and state=='finished' and not prog.exists(): state='incomplete'
        if name=='baseline-validation' and state=='finished':
            f=out/'baseline_validation.csv'; records=list(csv.DictReader(f.open())) if f.exists() else []
            if not records or any(r['status']!='complete' for r in records): state='incomplete'
        record['status']='complete' if state=='finished' else state; status['stages'][name]=record
        if name in ('prepare','calibrate') and state!='finished': prerequisite=False
        if name=='prepare' and state=='finished': shutil.copyfile(data/'manifest.json',out/'dataset_manifest.json')
        atomic_json(out/'pipeline_status.json',status)
    if (data/'manifest.json').exists(): shutil.copyfile(data/'manifest.json',out/'dataset_manifest.json')
    if (out/'all_cases.csv').exists():
        state,rc=launch([sys.executable,str(root/'scripts/report_revision.py'),str(out)],min(deadline-45,time.time()+reserve*.45),env)
        status['stages']['report']={'status':'complete' if state=='finished' else state,'returncode':rc}
    else: status['stages']['report']={'status':'blocked'}
    status['status']='complete' if all(x['status']=='complete' for x in status['stages'].values()) else 'incomplete'
    status['elapsed_seconds']=time.time()-started; atomic_json(out/'pipeline_status.json',status)
    with (out/'runtime_profile.csv').open('w',newline='') as f:
        columns=['stage','status','budget_seconds','planned','complete','failed','pending','elapsed_seconds','eta_seconds']; writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore'); writer.writeheader()
        for name,r in status['stages'].items(): writer.writerow({'stage':name,'status':r['status'],'budget_seconds':r.get('budget_seconds'),**{k:v for k,v in r.get('coverage',{}).items() if k!='status'}})
    lines=['# V26 execution report','',f"Mode: {args.mode}; pipeline status: **{status['status']}**.",f"Compute and reporting elapsed: {status['elapsed_seconds']/3600:.3f} hours.",'','| Stage | Status | Complete / planned | Failed | Pending |','|---|---|---:|---:|---:|']
    for name,r in status['stages'].items():
        c=r.get('coverage',{}); lines.append(f"| {name} | {r['status']} | {c.get('complete','—')} / {c.get('planned','—')} | {c.get('failed','—')} | {c.get('pending','—')} |")
    lines.extend(['','Only measured successful cases are summarized. An incomplete stage must not be represented as a complete scientific experiment.','Detection at 0.1% FPR is unresolved with 500 calibration hosts. Fast-mode ablation and sensitivity use the declared 13-condition subset.','See fast_config.json, dataset_manifest.json, coverage.csv and pipeline_status.json for the exact scope.'])
    (out/'final_report.md').write_text('\n'.join(lines)+'\n')
    if args.export_zip or fast: package(out,deadline)
    print('PIPELINE STATUS:',status['status'],flush=True)
    return 0 if status['status']=='complete' else 2
