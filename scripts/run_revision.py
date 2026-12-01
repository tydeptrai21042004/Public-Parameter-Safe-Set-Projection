#!/usr/bin/env python3
"""One entry point for major revision. Run from repository root."""
import argparse,json,sys,os
# Avoid worker oversubscription before importing NumPy/SciPy.
for _k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[_k]=os.environ.get("MSSCP_NUM_THREADS","1")
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from watermark_pipeline.revision.data import prepare,host_image,sha
from watermark_pipeline.revision.proposal import calibrate,Profile,legacy_profile,Proposal
from watermark_pipeline.revision.workflows import Engine
from watermark_pipeline.revision.runner import run,run_detection,ablations,BLIND,SIDE,NEW_BASELINES,stable
from watermark_pipeline.revision.fast_runtime import worker_count,DETECTION_IDS,SENSITIVITY_IDS

def main():
    p=argparse.ArgumentParser(); p.add_argument('--track',choices=['prepare','calibrate','all','normal','operational','diagnostics','detection','ablation','hyperparameters','baseline-validation','matched','security','mathematics'],default='all'); p.add_argument('--data-dir',default='revision_data'); p.add_argument('--output',default='revision_results'); p.add_argument('--download',action='store_true'); p.add_argument('--negative-hosts',type=int,default=1000); p.add_argument('--methods',nargs='+',default=['primary']); p.add_argument('--seed',type=int,default=42); p.add_argument('--max-hosts',type=int); p.add_argument('--case-limit',type=int); p.add_argument('--dev-limit',type=int); p.add_argument('--quantile',type=float,default=.8); p.add_argument('--weight',type=float,default=.1); p.add_argument('--resume',action='store_true',help='SQLite always resumes completed matching cases'); p.add_argument('--legacy-pilot',action='store_true',help='Explicit uncalibrated smoke-only profile; not publication proposal'); p.add_argument('--mode',choices=['fast','full','smoke','pilot'],default='full'); p.add_argument('--workers',default=None); p.add_argument('--time-budget-hours',type=float,default=11); p.add_argument('--export-zip',action='store_true'); p.add_argument('--dev-per-source',type=int,default=20); p.add_argument('--test-per-source',type=int,default=50); p.add_argument('--condition-ids',nargs='+'); p.add_argument('--sensitivity-dev-limit',type=int,default=None); args=p.parse_args()
    if args.mode!='full':
        if args.track!='all': p.error('--mode fast/pilot/smoke orchestrates all tracks; use --mode full for individual tracks')
        from run_fast_revision import orchestrate
        return orchestrate(args)
    workers=worker_count(args.workers or '1'); condition_ids=set(args.condition_ids) if args.condition_ids else None
    root=Path(__file__).resolve().parents[1]; data=Path(args.data_dir); out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    mf=data/'manifest.json'; profile_file=out/'public_profile.json'
    if args.track=='prepare' or not mf.exists(): manifest=prepare(root,data,args.download,args.negative_hosts,args.seed,args.dev_per_source,args.test_per_source)
    else: manifest=json.loads(mf.read_text())
    if args.track=='prepare': print(mf); return
    if args.track=='baseline-validation':
        from watermark_pipeline.revision.baseline_validation import validate
        from watermark_pipeline.baselines.methods import BASELINE_METHOD_IDS
        chosen=list(BASELINE_METHOD_IDS)+NEW_BASELINES+['dm_qim','stdm_qim'] if args.methods in (['primary'],['all']) else NEW_BASELINES if args.methods==['new'] else args.methods
        unknown=set(chosen)-set(BASELINE_METHOD_IDS)-set(NEW_BASELINES)-{'dm_qim','stdm_qim'}
        if unknown: raise SystemExit('Unknown baseline(s): '+', '.join(sorted(unknown)))
        validate(root,manifest,out,chosen,args.max_hosts or 2); return
    if args.download and manifest['mode']!='expanded': raise SystemExit('Existing local pilot manifest; run --track prepare --download first or choose a new data-dir')
    if args.seed!=manifest['seed']: raise SystemExit('Seed must match dataset manifest')
    dev=[r for r in manifest['hosts'] if r['split']=='development'][:args.dev_limit]
    for r in dev:
        if sha(r['path'])!=r['sha256']: raise SystemExit('Development image changed')
    from watermark_pipeline.revision.runner import code_hash
    signature=stable([[(r['id'],r['sha256']) for r in dev],args.seed,args.quantile,args.weight,args.legacy_pilot,code_hash()])
    if args.track=='calibrate' or not profile_file.exists():
        if args.legacy_pilot: profile=legacy_profile()
        else:
            with Engine() as e: profile=calibrate([host_image(r['path']) for r in dev],e,args.seed,args.quantile,args.weight)
        profile.metadata['signature']=signature; profile.metadata['manifest_sha256']=sha(mf); profile.metadata['legacy_pilot']=args.legacy_pilot; profile.save(profile_file)
        print('Profile:',profile.metadata.get('field_counts'),profile.delta,flush=True)
    else:
        profile=Profile.load(profile_file)
        if profile.metadata.get('manifest_sha256')!=sha(mf): raise SystemExit('Manifest mismatch; use a fresh output directory')
        if profile.metadata.get('signature')!=signature: raise SystemExit('Calibration arguments changed; use a fresh output directory or explicitly recalibrate')
    if args.track=='calibrate': return
    ids=[]
    for x in args.methods:
        ids.extend(BLIND if x=='primary' else BLIND+SIDE if x=='all' else ['proposal_msscp'] if x=='proposal' else NEW_BASELINES if x=='new' else [x])
    ids=list(dict.fromkeys(ids));
    if args.track in {'matched','security','mathematics'}:
        from watermark_pipeline.revision.extended import matched,security,math_validation
        if args.track=='matched': matched(root,manifest,profile,out,args.seed,workers,args.max_hosts,args.case_limit)
        elif args.track=='security': security(root,manifest,profile,out,args.seed,args.max_hosts)
        else: math_validation(root,manifest,profile,out,args.seed)
        return
    if args.track=='detection': run_detection(root,manifest,profile,out,ids,args.seed,args.case_limit,workers,condition_ids); return
    if args.track=='ablation':
        from watermark_pipeline.revision.runner import profile_identity
        variants=ablations(profile); scope={}; unique={'proposal_msscp':variants.pop('proposal_msscp')}
        fingerprints={stable(profile_identity(unique['proposal_msscp'].profile)):'proposal_msscp'}
        for name,m in variants.items():
            fingerprint=stable(profile_identity(m.profile))
            if fingerprint in fingerprints: scope[name]={'status':'mathematically_identical','equivalent_to':fingerprints[fingerprint]}
            else: unique[name]=m; fingerprints[fingerprint]=name; scope[name]={'status':'included'}
        (out/'ablation_scope.json').write_text(json.dumps(scope,indent=2))
        run(root,manifest,profile,out/'ablation',ids,'ablation',args.seed,args.max_hosts,args.case_limit,unique,workers,condition_ids); return
    if args.track=='hyperparameters':
        # Development-only, one-dimensional sensitivity of the actual V27
        # operator. Period changes require refitting transport (calibration table).
        import numpy as np
        from watermark_pipeline.revision.fast_runtime import stratified_hosts
        from watermark_pipeline.revision.runner import profile_identity
        p=profile; d=p.delta; tr=p.metadata.get('transport'); variants={}
        if tr is not None:
            md={k:v for k,v in p.metadata.items() if k not in ('matched_50','v26_reference','additive_transport','calibration_candidates')}
            for penalty in (.025,.05,.1,.2,.4):
                variants[f'A_penalty_{penalty}']=Proposal(Profile(p.indices,d,p.down,p.up,{**md,'transport':{**tr,'penalty':penalty}}))
            reserve=np.asarray(p.metadata['synthesis_reserve']); guard=np.minimum(d/2,np.maximum(.415*d,reserve+.05))
            variants['A_narrow_safe_set']=Proposal(Profile(p.indices,d,guard,guard,md))
            guard=np.minimum(d/2,np.maximum(.25*d,reserve+.05))
            variants['A_wide_safe_set']=Proposal(Profile(p.indices,d,guard,guard,md))
        else:
            variants={f'A_delta_{d}':Proposal(legacy_profile(d,.085)) for d in (10,14.5,20)}
        unique={}; seen=set()
        for name,m in variants.items():
            key=stable(profile_identity(m.profile))
            if key not in seen: unique[name]=m; seen.add(key)
        dm={**manifest,'hosts':[dict(r,split='test') for r in stratified_hosts(dev,args.sensitivity_dev_limit)]}
        run(root,dm,profile,out/'hyperparameters',ids,'all',args.seed,args.max_hosts,args.case_limit,unique,workers,condition_ids); return
    run(root,manifest,profile,out,ids,args.track,args.seed,args.max_hosts,args.case_limit,workers=workers,condition_ids=condition_ids)
if __name__=='__main__': sys.exit(main())
