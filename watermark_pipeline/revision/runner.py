"""Resumable independent suites. SQLite stores one terminal row per full identity."""
from pathlib import Path
import hashlib,json,sqlite3,time,pickle,os,math
from functools import lru_cache
from contextlib import closing
from .fast_runtime import parallel_results, progress, deadline_reached, atomic_json, stratified_hosts
import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from watermark_pipeline.shared.metrics import psnr,ssim,mse,nc,ncc,ber,to_bits
from .attacks import normal60,apply_normal,normalize,Condition
from .workflows import operational24,Engine,Workflow
from .proposal import Profile,Proposal,legacy_profile
from .qim import QIM
from .recent_baselines import CAMDQIM,HahnDM
from .data import host_image,payloads,sha
from .detection import evaluate

BLIND=['hess_nha2023','zhu2021_iwt_svd_adapted','qwt_qsvd_zhang2022_blind','dm_qim','stdm_qim','dc_dm','dc_stdm','hahn_dm2026','proposal_msscp']
SIDE=['camd_qim2024','guo2017_dwt_qr_fa','kumar2021','gaata2022_dwt_hess_fwa','dwt_hd_svd_2025','roy2018_dwt_svd','dwt_wht_svd_2024','qwt_qsvd_zhang2022_semiblind']

NEW_BASELINES=['dc_dm','dc_stdm','camd_qim2024','hahn_dm2026']
NULL_COMPATIBLE={'proposal_msscp','dm_qim','stdm_qim','dc_dm','dc_stdm','hahn_dm2026'}

def profile_identity(p):
    return {'indices':p.indices.tolist(),'delta':p.delta,'down':p.down.tolist(),'up':p.up.tolist(),'transport':p.metadata.get('transport'),'box_projection':p.metadata.get('box_projection',True)}

def stable(x): return hashlib.sha256(json.dumps(x,sort_keys=True,default=str).encode()).hexdigest()

@lru_cache(maxsize=1)
def code_hash():
    root=Path(__file__).resolve().parents[1]; return stable([(str(p.relative_to(root)),sha(p)) for p in sorted(root.rglob('*.py'))])

@lru_cache(maxsize=1)
def environment():
    import importlib.metadata as md,platform
    from PIL import features
    packages={}
    for name in ['numpy','scipy','Pillow','scikit-image','opencv-python-headless','pandas','numba','playwright','PyMuPDF','scikit-learn','PyWavelets']:
        try: packages[name]=md.version(name)
        except md.PackageNotFoundError: packages[name]=None
    return {'python':platform.python_version(),'platform':platform.platform(),'packages':packages,'jpeg':features.version_codec('jpg'),'jpeg2000':features.version_codec('jpg_2000'),'webp':features.version_module('webp')}

def methods(ids,profile):
    out={}
    for m in ids:
        if m=='proposal_msscp': out[m]=Proposal(profile)
        elif m=='dm_qim': out[m]=QIM(False)
        elif m=='stdm_qim': out[m]=QIM(True)
        elif m=='dc_dm': out[m]=QIM(False,delta=24.,alpha=.75)
        elif m=='dc_stdm': out[m]=QIM(True,delta=24.,alpha=.75)
        elif m=='camd_qim2024': out[m]=CAMDQIM()
        elif m=='hahn_dm2026': out[m]=HahnDM()
        else:
            from watermark_pipeline.baselines.methods import build_baselines
            out[m]=build_baselines([m])[m]
    return out

def access(m):
    if m=='guo2017_dwt_qr_fa': return 'semi_blind_host_derived_permutation'
    if m=='camd_qim2024': return 'semi_blind_embedding_metadata'
    if m=='hahn_dm2026': return 'blind_algorithm_key'
    if m in {'dm_qim','stdm_qim','dc_dm','dc_stdm','proposal_msscp'} or m.startswith('A'): return 'blind_public_parameters'
    from watermark_pipeline.evaluation_policy import access_profile
    return access_profile(m)['access_class']

class Store:
    def __init__(self,out):
        self.out=Path(out); self.out.mkdir(parents=True,exist_ok=True); self.db=sqlite3.connect(self.out/'cases.sqlite'); self.db.execute('PRAGMA journal_mode=WAL'); self.db.execute('PRAGMA synchronous=NORMAL'); self.db.execute('create table if not exists cases (id text primary key, row text not null)'); self.db.execute('create table if not exists planned (id text primary key, config_id text, method text, access text, track text)'); self.db.commit(); (self.out/'embeddings').mkdir(exist_ok=True)
    def has(self,key):
        r=self.db.execute('select row from cases where id=?',(key,)).fetchone(); return r is not None and json.loads(r[0])['status']=='complete'
    def put(self,row):
        self.db.execute('insert or replace into cases values (?,?)',(row['id'],json.dumps(row,allow_nan=True))); self.db.commit()
    def put_many(self,rows):
        with self.db:
            self.db.executemany('insert or replace into cases values (?,?)',((r['id'],json.dumps(r,allow_nan=True)) for r in rows))
    def plan(self,rows):
        with self.db:
            self.db.executemany('insert or ignore into planned values (?,?,?,?,?)',rows)
    def snapshot(self):
        p=self.out/'checkpoints'; p.mkdir(exist_ok=True); tmp=p/'cases.tmp.sqlite'
        tmp.unlink(missing_ok=True)
        with closing(sqlite3.connect(tmp)) as dest: self.db.backup(dest)
        tmp.replace(p/'cases.sqlite')
    def frame(self): return pd.DataFrame([json.loads(r[0]) for r in self.db.execute('select row from cases')])
    def embedding(self,key,make):
        # Local trusted cache only; do not import caches from external sources.
        p=self.out/'embeddings'/(key+'.pkl')
        if p.exists():
            with p.open('rb') as f: return pickle.load(f)
        result=make(); tmp=p.with_suffix('.tmp')
        with tmp.open('wb') as f: pickle.dump(result,f)
        os.replace(tmp,p); return result

def apply(engine,image,track,c,seed,callback=None):
    if track=='clean': return image,[]
    if track=='normal': return apply_normal(image,c,seed),[]
    return engine.apply(image,c,callback)

def conditions(track):
    out=[('clean',Condition('clean','clean',{}))]
    if track in {'normal','all','ablation'}: out += [('normal',c) for c in normal60()]
    if track in {'operational','all','ablation'}: out += [('operational',c) for c in operational24()]
    if track=='diagnostics':
        for i,(a,b) in enumerate([(('resize',{'side':360}),('jpeg',{'quality':75})),(('crop_area',{'keep':.8}),('resize',{'side':360})),(('jpeg',{'quality':75}),('webp',{'quality':75}))]):
            out.extend([('diagnostics',Workflow(f'D{i+1}a','order',(a,b))),('diagnostics',Workflow(f'D{i+1}b','order',(b,a))),('diagnostics',Workflow(f'D{i+1}s1','isolated',(a,))),('diagnostics',Workflow(f'D{i+1}s2','isolated',(b,)))])
    return out

def embedding_cache(out,key,make):
    p=Path(out)/'embeddings'/(key+'.pkl')
    if p.exists():
        with p.open('rb') as f: return pickle.load(f)
    result=make(); tmp=p.with_suffix(f'.{os.getpid()}.tmp')
    with tmp.open('wb') as f: pickle.dump(result,f)
    os.replace(tmp,p); return result

_WORKER={}
def _init_worker(profile,ids,variants):
    from multiprocessing.util import Finalize
    try:
        import cv2
        cv2.setNumThreads(1)
    except ImportError: pass
    _WORKER.update(profile=profile,methods=variants or methods(ids,profile),engine=Engine())
    Finalize(_WORKER['engine'],_WORKER['engine'].__exit__,args=(None,None,None),exitpriority=10)

def _evaluate_task(task):
    h,wid,wm,mid,method_profile,ek,pending,out,config_id,seed=task
    profile=_WORKER['profile']; method=_WORKER['methods'][mid]; engine=_WORKER['engine']; host=host_image(h['path'])
    def embed():
        start=time.perf_counter(); target=syn=None; clipped=None
        if isinstance(method,Proposal): marked,target,syn,clipped=method.embed_details(host,wm); key=None
        else: marked,key=method.embed(host,wm)
        return marked,key,target,syn,clipped,(time.perf_counter()-start)*1000
    try: marked,key,target,syn,clipped,embms=embedding_cache(out,ek,embed); err=None
    except Exception as e: err=f'{type(e).__name__}: {e}'
    if err is None:
        clean_psnr=psnr(host,marked); spectral_sse=None
        if target is not None:
            from .proposal import coordinates
            spectral_sse=float(2*np.sum((target-coordinates(host,method.profile.indices))**2))
        key_bytes=len(pickle.dumps(key)) if key is not None else 0
    truth=to_bits(wm); truth_hex=np.packbits(truth).tobytes().hex()
    rows=[]
    for t,c,cid in pending:
        row={'id':cid,'config_id':config_id,'method':mid,'access':access(mid),'dataset':h['dataset'],'host':h['id'],'payload':wid,'track':t,'case':c.id,'family':c.family,'condition':repr(c),'seed':seed,'profile_id':method_profile,'outcome':getattr(c,'outcome','recover'),'calibration_seen':c.id in profile.metadata.get('calibration_conditions',profile.metadata.get('calibration_workflows',[])),'status':'failed'}
        try:
            if err: raise RuntimeError(err)
            def extract(img): return method.extract(img,key,host_rgb=host if access(mid).startswith('non_blind') else None)
            def measured(y):
                start=time.perf_counter()
                if isinstance(method,Proposal):
                    z=method.observe(y); pred=method.decode_coordinates(z); extms=(time.perf_counter()-start)*1000
                    return pred,method.diagnostic_coordinates(z,target,syn),extms
                pred=extract(y); return pred,{},(time.perf_counter()-start)*1000
            last_stage=[]
            def stage(img):
                y=normalize(img); pred,diag,extms=measured(y); last_stage[:]=[pred,diag,extms]
                return {'ber':ber(wm,pred),'psnr_to_host':psnr(host,y),**diag}
            y,trace=apply(engine,marked,t,c,int(stable([h['id'],wid,c.id,seed])[:8],16),stage if t in {'operational','diagnostics'} else None)
            yn=normalize(y)
            # Engine's final stage callback receives the exact returned pixels.
            pred,diag,extms=last_stage if last_stage else measured(yn)
            b=ber(wm,pred); distortion=mse(host,yn); case_psnr=float("inf") if distortion==0 else float(10*math.log10(255.0**2/distortion)); row.update(status='complete',ber=b,nc=nc(wm,pred),ncc=ncc(wm,pred),bit_accuracy=1-b,exact_recovery=int(b==0),recovery=int(b<=.1),psnr=case_psnr,ssim=ssim(host,yn),mse=distortion,clean_psnr=clean_psnr,detector_key_pickle_bytes=key_bytes,embed_ms=embms,extract_ms=extms,trace=trace,prediction=np.packbits(to_bits(pred)).tobytes().hex(),truth=truth_hex,native_height=y.shape[0],native_width=y.shape[1])
            if target is not None:
                centres=np.rint(target/method.profile.delta)*method.profile.delta
                row.update(diag,synthesis_clipped=clipped,clean_feasible=int(np.all((syn>centres-method.profile.delta/2-target)&(syn<centres+method.profile.delta/2-target))),target_psnr=method.profile.metadata.get('target_psnr'),distortion_feasible=int(clean_psnr>=method.profile.metadata.get('target_psnr',0)),ideal_spectral_sse=spectral_sse,actual_clean_rgb_sse=float(mse(host,marked)*host.size),synthesis_coordinate_sse=float(2*np.sum(syn**2)))
                if b>row['ber_bound']+1e-12: raise AssertionError('Theoretical bound violated')
        except Exception as e: row.update(status='failed',error=f'{type(e).__name__}: {e}')
        rows.append(row)
    return rows

def run(root,manifest,profile,out,ids,track='all',seed=42,max_hosts=None,case_limit=None,variants=None,workers=1,condition_ids=None):
    store=Store(out); code=code_hash(); env_id=stable(environment()); profile_id=stable(profile_identity(profile)); config_id=stable([code,profile_id,seed,stable(manifest),environment()]); scope=store.out/'run_identity.json'; run_identity={'config_id':config_id,'code_sha256':code,'public_profile_sha256':profile_id,'seed':seed,'manifest_sha256':stable(manifest),'dataset_mode':manifest['mode'],'environment':environment()}
    if scope.exists() and json.loads(scope.read_text())!=run_identity: raise RuntimeError('Run identity changed; use a new output directory to prevent mixing results')
    atomic_json(scope,run_identity); allmethods=variants or methods(ids,profile); cond=conditions(track)
    if condition_ids is not None: cond=[(t,c) for t,c in cond if c.id in condition_ids]
    if case_limit is not None: cond=cond[:case_limit]
    hosts=stratified_hosts([h for h in manifest['hosts'] if h['split']=='test'],max_hosts) if condition_ids is not None or os.getenv('MSSCP_FAST') else [h for h in manifest['hosts'] if h['split']=='test'][:max_hosts]
    tasks=[]; planned=[]; done=0
    profiles={mid:stable(profile_identity(m.profile)) if isinstance(m,Proposal) else stable([mid,getattr(m,'delta',None)]) for mid,m in allmethods.items()}
    for h in hosts:
        if sha(h['path'])!=h['sha256']: raise RuntimeError('Host changed: '+h['id'])
        for wid,wm in payloads(root,h['id'],seed):
            wm_hash=stable(wm.tolist())
            for mid,mp in profiles.items():
                ek=stable([code,env_id,mp,h['id'],h['sha256'],wid,wm_hash,mid,seed]); pending=[]
                for t,c in cond:
                    cid=stable([ek,t,c.id,repr(c)]); planned.append((cid,config_id,mid,access(mid),t))
                    if store.has(cid): done+=1
                    else: pending.append((t,c,cid))
                if pending: tasks.append((h,wid,wm,mid,mp,ek,pending,str(out),config_id,seed))
    store.plan(planned); total=len(planned); start=time.monotonic(); initial=done; failed=0; last_export=start; last_snapshot=start
    progress(store.out,track,total,done,failed,start,initial)
    try:
        for rows in parallel_results(_evaluate_task,tasks,workers,_init_worker,(profile,ids,variants)):
            store.put_many(rows); ok=sum(r['status']=='complete' for r in rows); done+=ok; failed+=len(rows)-ok
            print(f"[{track}] {done}/{total} complete, {failed} failed; {rows[0]['host']} {rows[0]['method']}",flush=True)
            progress(store.out,track,total,done,failed,start,initial)
            now=time.monotonic()
            if now-last_export>=600: report(store,config_id); last_export=now
            if now-last_snapshot>=1800: store.snapshot(); last_snapshot=now
    finally:
        report(store,config_id); store.snapshot(); progress(store.out,track,total,done,failed,start,initial,final=True)
    return store

def report(store,config_id=None):
    frame=store.frame(); out=store.out
    query='select method,access,track,count(*) expected from planned'; params=()
    if config_id is not None: query+=' where config_id=?'; params=(config_id,)
    keys=['method','access','track']; coverage=pd.read_sql_query(query+' group by method,access,track',store.db,params=params)
    if not frame.empty and config_id is not None: frame=frame[frame.config_id==config_id]
    if not coverage.empty:
        counts=frame.groupby(keys).status.agg(complete=lambda x:(x=='complete').sum(),failed=lambda x:(x=='failed').sum()).reset_index() if not frame.empty else pd.DataFrame(columns=keys+['complete','failed'])
        coverage=coverage.merge(counts,on=keys,how='left'); coverage[['complete','failed']]=coverage[['complete','failed']].fillna(0).astype(int); coverage['pending']=coverage.expected-coverage.complete-coverage.failed; coverage.to_csv(out/'coverage.csv',index=False)
    if frame.empty: return
    # The local SQLite store retains exact prediction bits and traces. CSVs
    # contain scalar evidence only; avoid serializing the same bitstrings again.
    frame.drop(columns=['prediction','truth','trace'],errors='ignore').to_csv(out/'all_cases.csv',index=False)
    frame[frame.status!='complete'].drop(columns=['prediction','truth','trace'],errors='ignore').to_csv(out/'failures.csv',index=False)
    good=frame[frame.status=='complete'].copy()
    keys=['method','access','track'];
    if coverage.empty: coverage=frame.groupby(keys).status.agg(expected='size',complete=lambda x:(x=='complete').sum()).reset_index(); coverage.to_csv(out/'coverage.csv',index=False)
    if good.empty: return
    metrics=[c for c in ['ber','nc','ncc','psnr','ssim','mse','clean_psnr','embed_ms','extract_ms','recovery','exact_recovery','ber_bound','uniform_ber_bound','clean_feasible','distortion_feasible'] if c in good]
    summary=good.groupby(keys)[metrics].mean().reset_index().merge(coverage,on=keys); summary.to_csv(out/'summary.csv',index=False)
    # Match full host/payload/condition intersection across methods per access group.
    ranks=[]
    for cls,g in good.groupby('access'):
        m=sorted(g.method.unique()); averages={}
        for t in ['normal','operational']:
            pivot=g[g.track==t].pivot_table(index=['host','payload','case'],columns='method',values='ber').reindex(columns=m).dropna()
            if len(pivot): averages[t]=pivot.mean()
        if len(m)>=2 and len(averages)==2:
            r=kendalltau(averages['normal'],averages['operational'],variant='b'); ranks.append({'access':cls,'methods':len(m),'tau_b':r.statistic,'pvalue':r.pvalue})
    pd.DataFrame(ranks).to_csv(out/'rank_agreement.csv',index=False)
    stage=[]
    for row in good.to_dict('records'):
        if isinstance(row.get('trace'),list):
            for s in row['trace']: stage.append({'id':row['id'],'method':row['method'],'host':row['host'],'payload':row['payload'],'case':row['case'],**s})
    pd.DataFrame(stage).to_csv(out/'journey_stages.csv',index=False)
    if 'ber' in good:
        # Host-level bootstrap of the mean; host clusters retain all payload/condition dependence.
        rng=np.random.default_rng(42); ci=[]
        for k,g in good.groupby(keys):
            vals=g.groupby('host').ber.mean().to_numpy(); boot=rng.choice(vals,(1000,len(vals)),replace=True).mean(axis=1)
            ci.append(dict(zip(keys,k),hosts=len(vals),ber_low=np.quantile(boot,.025),ber_high=np.quantile(boot,.975)))
        pd.DataFrame(ci).to_csv(out/'ber_host_bootstrap.csv',index=False)
    diag=good[good.track=='diagnostics']; interactions=[]
    for (mid,h,wid),g in diag.groupby(['method','host','payload']):
        s=dict(zip(g.case,g.ber))
        for i in range(1,4):
            a,b,s1,s2=[s.get(f'D{i}{x}') for x in ['a','b','s1','s2']]
            if None not in (a,b,s1,s2): interactions.append({'method':mid,'host':h,'payload':wid,'pair':i,'order_gap':abs(a-b),'interaction_a':a-max(s1,s2),'interaction_b':b-max(s1,s2)})
    pd.DataFrame(interactions).to_csv(out/'order_interaction.csv',index=False)

def _negative_task(task):
    h,cond,out,seed,code,env_id,profile_id,refs=task
    host=host_image(h['path']); engine=_WORKER['engine']; m=_WORKER['methods']; rows=[]
    if sha(h['path'])!=h['sha256']: raise RuntimeError('Negative host changed')
    labels=list(refs); matrix=np.stack([to_bits(refs[k]) for k in labels])
    for t,c in cond:
        image=None
        for mid,method in m.items():
            kid=stable([code,env_id,profile_id,seed,h['sha256'],mid,t,repr(c),'null']); p=Path(out)/'negative_cache'/f'{kid}.json'
            cached=json.loads(p.read_text()) if p.exists() else None
            if cached is not None and cached['status']=='complete': row=cached
            else:
                row={'method':mid,'split':h['split'],'host':h['id'],'track':t,'case':c.id,'status':'failed'}
                try:
                    if image is None:
                        y,_=apply(engine,host,t,c,int(stable([h['id'],c.id,seed])[:8],16)); image=normalize(y)
                    pred=method.extract(image); row.update(status='complete',prediction=np.packbits(to_bits(pred)).tobytes().hex())
                except Exception as e: row['error']=f'{type(e).__name__}: {e}'
                atomic_json(p,row)
            if row['status']=='complete':
                pred=np.unpackbits(np.frombuffer(bytes.fromhex(row['prediction']),dtype=np.uint8)); scores=np.mean(matrix==pred[None,:],axis=1)
                rows.extend({**row,'reference':label,'score':float(score)} for label,score in zip(labels,scores))
            else: rows.extend({**row,'reference':label} for label in labels)
    return rows

def run_detection(root,manifest,profile,out,ids,seed=42,case_limit=None,workers=1,condition_ids=None):
    """Held-out negatives; parallel extraction and vectorized reference scoring."""
    from .proposal import balanced
    store=Store(out); positives=store.frame(); rows=[]; results=[]
    scope=store.out/'run_identity.json'
    if scope.exists():
        expected=stable([code_hash(),stable(profile_identity(profile)),seed,stable(manifest),environment()])
        if json.loads(scope.read_text())['config_id']!=expected: raise RuntimeError('Detection scope differs from main benchmark; use matching run')
    public=[x for x in ids if x in NULL_COMPATIBLE]; excluded=[x for x in ids if x not in NULL_COMPATIBLE]
    cond=[(t,c) for t,c in conditions('all') if condition_ids is None or c.id in condition_ids][:case_limit]
    atomic_json(store.out/'detection_scope.json',{'included':public,'excluded':excluded,'conditions':[c.id for _,c in cond],'camd_qim2024':'Embedding-derived label map required; null protocol not implemented'})
    code=code_hash(); profile_id=stable(profile_identity(profile)); env_id=stable(environment())
    refs=dict(payloads(root,'bundled_reference',seed)); refs.update(random1=balanced(seed),random2=balanced(seed+1))
    (store.out/'negative_cache').mkdir(exist_ok=True)
    tasks=[(h,cond,str(out),seed,code,env_id,profile_id,refs) for h in manifest['hosts'] if h['split'] in {'negative_calibration','negative_test'}]
    total=len(tasks)*len(cond)*len(public); done=failed=0; start=time.monotonic(); last=start
    progress(store.out,'detection',total,done,failed,start)
    try:
        for batch in parallel_results(_negative_task,tasks,workers,_init_worker,(profile,public,None)):
            rows.extend(batch); ok=sum(r['status']=='complete' for r in batch)//len(refs); done+=ok; failed+=len(batch)//len(refs)-ok
            if (done+failed)%(len(cond)*len(public)*10 or 1)==0: print(f'[detection] {done}/{total} complete; {failed} failed',flush=True)
            progress(store.out,'detection',total,done,failed,start)
            if time.monotonic()-last>=600:
                pd.DataFrame(rows).drop(columns=['prediction'],errors='ignore').to_csv(store.out/'negative_scores.csv',index=False); last=time.monotonic()
    finally:
        progress(store.out,'detection',total,done,failed,start,final=True)
        pd.DataFrame(rows).drop(columns=['prediction'],errors='ignore').to_csv(store.out/'negative_scores.csv',index=False)
    neg=pd.DataFrame(rows)
    store.db.close()
    if positives.empty or neg.empty or 'score' not in neg: return
    positives=positives[(positives.status=='complete') & (positives.seed==seed)]; wrong=[]
    selected=positives[positives.method.isin(public)&positives.case.isin([c.id for _,c in cond])] if condition_ids is not None else positives
    for row in selected.to_dict('records'):
        pred=np.unpackbits(np.frombuffer(bytes.fromhex(row['prediction']),dtype=np.uint8)); truth=np.unpackbits(np.frombuffer(bytes.fromhex(row['truth']),dtype=np.uint8))
        for label,ref in refs.items():
            other=to_bits(ref)
            if not np.array_equal(other,truth): wrong.append({'method':row['method'],'host':row['host'],'payload':row['payload'],'track':row['track'],'case':row['case'],'reference':label,'score':float(np.mean(pred==other))})
    wrong=pd.DataFrame(wrong); wrong.to_csv(store.out/'wrong_message_scores.csv',index=False)
    pos_groups={k:g.groupby('host').bit_accuracy.mean() for k,g in selected.groupby(['method','track','case','payload'])}
    wrong_groups={k:g.groupby('host').score.max() for k,g in wrong.groupby(['method','track','case','reference'])} if not wrong.empty else {}
    # Do not estimate detection rates from an incomplete (unordered) negative subset.
    if done!=total:
        for name in ('detection_results.csv','outcome_results.csv'):
            (store.out/name).unlink(missing_ok=True)
        return
    for (mid,t,c,ref),g in neg[neg.status=='complete'].groupby(['method','track','case','reference']):
        a=g[g.split=='negative_calibration'].score; b=g[g.split=='negative_test'].score
        pos=pos_groups.get((mid,t,c,ref),pd.Series(dtype=float))
        if not len(a) or not len(b) or not len(pos): continue
        for alpha in [.01,.001]:
            result=evaluate(a,b,pos,alpha)
            if not wrong.empty:
                w=wrong_groups.get((mid,t,c,ref),pd.Series(dtype=float))
                result.update(wrong_message_hosts=len(w),wrong_message_host_fpr=float(np.mean(w>result['threshold'])) if len(w) else None)
            results.append({'method':mid,'track':t,'case':c,'payload':ref,**result})
    pd.DataFrame(results).to_csv(store.out/'detection_results.csv',index=False)
    if results:
        det=pd.DataFrame(results); dt=det[det.target_fpr==.01][['method','track','case','payload','threshold','target_resolvable']]
        merged=positives.merge(dt,on=['method','track','case','payload'],how='left'); merged['outcome_satisfied']=np.where(merged.outcome=='recover',merged.recovery,np.where(merged.target_resolvable==True,(merged.bit_accuracy>merged.threshold).astype(float),np.nan)); merged[['id','method','track','case','payload','outcome','outcome_satisfied']].to_csv(store.out/'outcome_results.csv',index=False)

def ablations_v26(profile):
    p=profile; d=p.delta; orig=legacy_profile(); same=legacy_profile(d,.085)
    # Fixed geometry with selected bank, symmetry with same total guard width;
    # synthesis reserve removal needs explicit per-carrier reserve from calibration.
    g=np.full(4096,d*.415); sym=(p.down+p.up)/2
    reserve=np.asarray(p.metadata.get('synthesis_reserve',np.zeros(4096))); no_reserve=Profile(p.indices,d,np.maximum(.05,p.down-reserve),np.maximum(.05,p.up-reserve),{})
    return {'A01_legacy':Proposal(orig),'A02_point':Proposal(legacy_profile(d,0.0)),'A03_fixed':Proposal(same),'A04_symmetric':Proposal(Profile(p.indices,d,sym,sym,{})),'A06_selected_fixed':Proposal(Profile(p.indices,d,g,g,{})),'A07_no_reserve':Proposal(no_reserve),'proposal_msscp':Proposal(p)}


def ablations(profile):
    p=profile; d=p.delta; g=np.full(4096,d*p.metadata.get('guard_fraction',.415))
    md={k:v for k,v in p.metadata.items() if k not in ('matched_50','calibration_candidates','additive_transport','v26_reference')}
    # Same fixed bank/period for direct isolation of preimage and box projection.
    variants={'A01_legacy':Proposal(legacy_profile()),
            'A02_point':Proposal(Profile(p.indices,d,np.full(4096,d/2),np.full(4096,d/2),{})),
            'A03_static_selected':Proposal(Profile(p.indices,d,p.down,p.up,{})),
            'A04_preimage_no_box':Proposal(Profile(p.indices,d,p.down,p.up,{**md,'box_projection':False})),
            'A05_no_reserve':Proposal(Profile(p.indices,d,g,g,md)),
            'proposal_msscp':Proposal(p)}
    if not p.metadata.get('transport'): return ablations_v26(p)
    if 'additive_transport' in p.metadata:
        variants['A06_additive_preimage']=Proposal(Profile(p.indices,d,p.down,p.up,{**md,'transport':p.metadata['additive_transport']}))
    if 'v26_reference' in p.metadata: variants['A07_v26']=Proposal(Profile(**p.metadata['v26_reference']))
    return variants
