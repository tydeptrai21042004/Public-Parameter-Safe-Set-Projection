"""Resumable independent suites. SQLite stores one terminal row per full identity."""
from pathlib import Path
import hashlib,json,sqlite3,time,pickle,os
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

def stable(x): return hashlib.sha256(json.dumps(x,sort_keys=True,default=str).encode()).hexdigest()

def code_hash():
    root=Path(__file__).resolve().parents[1]; return stable([(str(p.relative_to(root)),sha(p)) for p in sorted(root.rglob('*.py'))])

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
        self.out=Path(out); self.out.mkdir(parents=True,exist_ok=True); self.db=sqlite3.connect(self.out/'cases.sqlite'); self.db.execute('create table if not exists cases (id text primary key, row text not null)'); self.db.commit(); (self.out/'embeddings').mkdir(exist_ok=True)
    def has(self,key):
        r=self.db.execute('select row from cases where id=?',(key,)).fetchone(); return r is not None and json.loads(r[0])['status']=='complete'
    def put(self,row):
        self.db.execute('insert or replace into cases values (?,?)',(row['id'],json.dumps(row,allow_nan=True))); self.db.commit()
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

def run(root,manifest,profile,out,ids,track='all',seed=42,max_hosts=None,case_limit=None,variants=None):
    store=Store(out); code=code_hash(); env_id=stable(environment()); profile_id=stable({'indices':profile.indices.tolist(),'delta':profile.delta,'down':profile.down.tolist(),'up':profile.up.tolist()}); config_id=stable([code,profile_id,seed,stable(manifest),environment()]); scope=store.out/'run_identity.json'; run_identity={'config_id':config_id,'code_sha256':code,'public_profile_sha256':profile_id,'seed':seed,'manifest_sha256':stable(manifest),'dataset_mode':manifest['mode'],'environment':environment()}
    if scope.exists() and json.loads(scope.read_text())!=run_identity: raise RuntimeError('Run identity changed; use a new output directory to prevent mixing results')
    scope.write_text(json.dumps(run_identity,indent=2)); allmethods=variants or methods(ids,profile); cond=conditions(track)
    if case_limit is not None: cond=cond[:case_limit]
    hosts=[h for h in manifest['hosts'] if h['split']=='test'][:max_hosts]
    with Engine() as engine:
        for h in hosts:
            host=host_image(h['path']);
            if sha(h['path'])!=h['sha256']: raise RuntimeError('Host changed: '+h['id'])
            for wid,wm in payloads(root,h['id'],seed):
                for mid,method in allmethods.items():
                    method_profile=stable([method.profile.indices.tolist(),method.profile.delta,method.profile.down.tolist(),method.profile.up.tolist()]) if isinstance(method,Proposal) else stable([mid,getattr(method,'delta',None)])
                    identity=[code,env_id,method_profile,h['id'],h['sha256'],wid,stable(wm.tolist()),mid,seed]; ek=stable(identity)
                    pending=[(t,c,stable([ek,t,c.id,repr(c)])) for t,c in cond if not store.has(stable([ek,t,c.id,repr(c)]))]
                    if not pending: continue
                    def embed():
                        start=time.perf_counter(); target=syn=None; clipped=None
                        if isinstance(method,Proposal): marked,target,syn,clipped=method.embed_details(host,wm); key=None
                        else: marked,key=method.embed(host,wm)
                        return marked,key,target,syn,clipped,(time.perf_counter()-start)*1000
                    try: marked,key,target,syn,clipped,embms=store.embedding(ek,embed); err=None
                    except Exception as e: err=f'{type(e).__name__}: {e}'
                    for t,c,cid in pending:
                        row={'id':cid,'config_id':config_id,'method':mid,'access':access(mid),'dataset':h['dataset'],'host':h['id'],'payload':wid,'track':t,'case':c.id,'family':c.family,'condition':repr(c),'seed':seed,'profile_id':method_profile,'outcome':getattr(c,'outcome','recover'),'calibration_seen':c.id in profile.metadata.get('calibration_workflows',[]),'status':'failed'}
                        try:
                            if err: raise RuntimeError(err)
                            def extract(img): return method.extract(normalize(img),key,host_rgb=host if access(mid).startswith('non_blind') else None)
                            def stage(img):
                                y=normalize(img); d={'ber':ber(wm,extract(y)),'psnr_to_host':psnr(host,y)}
                                if target is not None: d.update(method.diagnostic(y,target,syn,to_bits(wm)))
                                return d
                            y,trace=apply(engine,marked,t,c,int(stable([h['id'],wid,c.id,seed])[:8],16),stage if t in {'operational','diagnostics'} else None)
                            yn=normalize(y); start=time.perf_counter(); pred=extract(yn); extms=(time.perf_counter()-start)*1000
                            b=ber(wm,pred); row.update(status='complete',ber=b,nc=nc(wm,pred),ncc=ncc(wm,pred),bit_accuracy=1-b,exact_recovery=int(b==0),recovery=int(b<=.1),psnr=psnr(host,yn),ssim=ssim(host,yn),mse=mse(host,yn),clean_psnr=psnr(host,marked),detector_key_pickle_bytes=len(pickle.dumps(key)) if key is not None else 0,embed_ms=embms,extract_ms=extms,trace=trace,prediction=np.packbits(to_bits(pred)).tobytes().hex(),truth=np.packbits(to_bits(wm)).tobytes().hex(),native_height=y.shape[0],native_width=y.shape[1])
                            if target is not None:
                                row.update(method.diagnostic(yn,target,syn,to_bits(wm)),synthesis_clipped=clipped)
                                if b>row['ber_bound']+1e-12: raise AssertionError('Theoretical bound violated')
                        except Exception as e: row.update(status='failed',error=f'{type(e).__name__}: {e}')
                        store.put(row)
                    print(h['id'],wid,mid,'completed cases',len(pending),flush=True)
    report(store,config_id)
    return store

def report(store,config_id=None):
    frame=store.frame(); out=store.out
    if frame.empty: return
    if config_id is not None: frame=frame[frame.config_id==config_id]
    frame.to_csv(out/'all_cases.csv',index=False)
    frame[frame.status!='complete'].to_csv(out/'failures.csv',index=False)
    for t in frame.track.unique(): frame[frame.track==t].to_csv(out/f'{t}_results.csv',index=False)
    good=frame[frame.status=='complete'].copy()
    keys=['method','access','track']; coverage=frame.groupby(keys).status.agg(expected='size',complete=lambda x:(x=='complete').sum()).reset_index(); coverage.to_csv(out/'coverage.csv',index=False)
    if good.empty: return
    metrics=[c for c in ['ber','nc','ncc','psnr','ssim','mse','clean_psnr','embed_ms','extract_ms','recovery','exact_recovery','ber_bound'] if c in good]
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

def run_detection(root,manifest,profile,out,ids,seed=42,case_limit=None):
    """Separate held-out negative hosts, fixed reference per test, per-condition thresholds."""
    from .proposal import balanced
    store=Store(out); positives=store.frame(); rows=[]; results=[]
    scope=store.out/'run_identity.json'
    if scope.exists():
        expected=stable([code_hash(),stable({'indices':profile.indices.tolist(),'delta':profile.delta,'down':profile.down.tolist(),'up':profile.up.tolist()}),seed,stable(manifest),environment()])
        if json.loads(scope.read_text())['config_id']!=expected: raise RuntimeError('Detection scope differs from main benchmark; use matching run')
    public=[x for x in ids if x in NULL_COMPATIBLE]
    excluded=[x for x in ids if x not in NULL_COMPATIBLE]
    (store.out/'detection_scope.json').write_text(json.dumps({'included':public,'excluded':excluded,'camd_qim2024':'Embedding-derived label map required; null protocol not implemented'},indent=2))
    cond=conditions('all')[:case_limit]; code=code_hash(); profile_id=stable([profile.indices.tolist(),profile.delta,profile.down.tolist(),profile.up.tolist()]); m=methods(public,profile); env_id=stable(environment())
    refs=dict(payloads(root,'bundled_reference',seed)); refs.update(random1=balanced(seed),random2=balanced(seed+1))
    with Engine() as engine:
        for h in manifest['hosts']:
            if h['split'] not in {'negative_calibration','negative_test'}: continue
            host=host_image(h['path'])
            if sha(h['path'])!=h['sha256']: raise RuntimeError('Negative host changed')
            for t,c in cond:
                image=None
                for mid,method in m.items():
                    kid=stable([code,env_id,profile_id,seed,h['sha256'],mid,t,repr(c),'null']); p=store.out/'negative_cache'/f'{kid}.json'; p.parent.mkdir(exist_ok=True)
                    cached=json.loads(p.read_text()) if p.exists() else None
                    if cached is not None and cached['status']=='complete': row=cached
                    else:
                        row={'method':mid,'split':h['split'],'host':h['id'],'track':t,'case':c.id,'status':'failed'}
                        try:
                            if image is None: image,_=apply(engine,host,t,c,int(stable([h['id'],c.id,seed])[:8],16))
                            pred=method.extract(normalize(image)); row.update(status='complete',prediction=np.packbits(to_bits(pred)).tobytes().hex())
                        except Exception as e: row['error']=f'{type(e).__name__}: {e}'
                        tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(row)); tmp.replace(p)
                    for label,ref in refs.items():
                        r={**row,'reference':label}
                        if row['status']=='complete': r['score']=float(np.mean(np.unpackbits(np.frombuffer(bytes.fromhex(row['prediction']),dtype=np.uint8))==to_bits(ref)))
                        rows.append(r)
    neg=pd.DataFrame(rows); neg.to_csv(store.out/'negative_scores.csv',index=False)
    if positives.empty or neg.empty or 'score' not in neg: return
    positives=positives[(positives.status=='complete') & (positives.seed==seed)]; wrong=[]
    for row in positives.to_dict('records'):
        pred=np.unpackbits(np.frombuffer(bytes.fromhex(row['prediction']),dtype=np.uint8)); truth=np.unpackbits(np.frombuffer(bytes.fromhex(row['truth']),dtype=np.uint8))
        for label,ref in refs.items():
            other=to_bits(ref)
            if not np.array_equal(other,truth): wrong.append({'method':row['method'],'host':row['host'],'payload':row['payload'],'track':row['track'],'case':row['case'],'reference':label,'score':float(np.mean(pred==other))})
    wrong=pd.DataFrame(wrong); wrong.to_csv(store.out/'wrong_message_scores.csv',index=False)
    for (mid,t,c,ref),g in neg[neg.status=='complete'].groupby(['method','track','case','reference']):
        a=g[g.split=='negative_calibration'].score; b=g[g.split=='negative_test'].score
        pos=positives[(positives.method==mid)&(positives.track==t)&(positives.case==c)&(positives.payload==ref)].groupby('host').bit_accuracy.mean()
        if not len(a) or not len(b) or not len(pos): continue
        for alpha in [.01,.001]:
            result=evaluate(a,b,pos,alpha)
            if not wrong.empty:
                w=wrong[(wrong.method==mid)&(wrong.track==t)&(wrong.case==c)&(wrong.reference==ref)].groupby('host').score.max()
                result.update(wrong_message_hosts=len(w),wrong_message_host_fpr=float(np.mean(w>result['threshold'])) if len(w) else None)
            results.append({'method':mid,'track':t,'case':c,'payload':ref,**result})
    pd.DataFrame(results).to_csv(store.out/'detection_results.csv',index=False)
    if results:
        det=pd.DataFrame(results); dt=det[det.target_fpr==.01][['method','track','case','payload','threshold','target_resolvable']]
        merged=positives.merge(dt,on=['method','track','case','payload'],how='left'); merged['outcome_satisfied']=np.where(merged.outcome=='recover',merged.recovery,np.where(merged.target_resolvable==True,(merged.bit_accuracy>merged.threshold).astype(float),np.nan)); merged[['id','method','track','case','payload','outcome','outcome_satisfied']].to_csv(store.out/'outcome_results.csv',index=False)

def ablations(profile):
    p=profile; d=p.delta; orig=legacy_profile(); same=legacy_profile(d,.085)
    # Fixed geometry with selected bank, symmetry with same total guard width;
    # synthesis reserve removal needs explicit per-carrier reserve from calibration.
    g=np.full(4096,d*.415); sym=(p.down+p.up)/2
    reserve=np.asarray(p.metadata.get('synthesis_reserve',np.zeros(4096))); no_reserve=Profile(p.indices,d,np.maximum(.05,p.down-reserve),np.maximum(.05,p.up-reserve),{})
    return {'A01_legacy':Proposal(orig),'A02_point':Proposal(legacy_profile(d,0.0)),'A03_fixed':Proposal(same),'A04_symmetric':Proposal(Profile(p.indices,d,sym,sym,{})),'A06_selected_fixed':Proposal(Profile(p.indices,d,g,g,{})),'A07_no_reserve':Proposal(no_reserve),'proposal_msscp':Proposal(p)}
