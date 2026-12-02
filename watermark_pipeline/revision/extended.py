"""Matched distortion experiments: matched distortion, public-message security, and certificates."""
from pathlib import Path
import json,time
import numpy as np
import pandas as pd
from .proposal import Proposal, Profile, balanced, coordinates
from .qim import QIM
from .runner import Store, run, stable, methods
from .data import host_image,payloads
from .fast_runtime import stratified_hosts, atomic_json, progress, deadline_reached, SENSITIVITY_IDS
from .detection import calibrate_threshold
from watermark_pipeline.shared.metrics import psnr, to_bits


def matched(root,manifest,profile,out,seed,workers,max_hosts=None,case_limit=None):
    """Development-only tuning; native PSNR and actual matched quality reported.
    Scope: the directly comparable public QIM mechanisms and the proposal.
    Recent side-information baselines remain in the main benchmark only.
    """
    out=Path(out); dev=stratified_hosts([r for r in manifest['hosts'] if r['split']=='development'],6)
    ims=[(host_image(r['path']),balanced(seed+i)) for i,r in enumerate(dev)]
    if not ims: raise ValueError('No development images for matched calibration')
    configs=[]; completed=[]; start=time.monotonic()
    for db in (48,50):
        p=Profile(**profile.metadata[f'matched_{db}'])
        variants={'proposal_msscp':Proposal(p)}
        # Tune QIM with the same dev hosts; record all
        # tested operating points rather than selecting from the test set.
        options={}
        for mid,spread,alpha in [('dm_qim',False,1.),('stdm_qim',True,1.),('dc_dm',False,.75),('dc_stdm',True,.75)]:
            options[mid]=[(d,QIM(spread,d,alpha)) for d in (6.,8.,10.,12.,14.,16.,18.,20.,24.)]
        for mid, opts in options.items():
            vals=[]
            for delta,m in opts:
                if deadline_reached(): raise TimeoutError('Matched calibration deadline')
                fidelity=float(np.mean([psnr(x,m.embed(x,w)[0]) for x,w in ims]))
                vals.append((abs(fidelity-db),delta,m,fidelity))
                configs.append(dict(target_psnr=db,method=mid,delta=delta,dev_psnr=fidelity,selected=False))
            _,delta,m,fidelity=min(vals,key=lambda x:(x[0],x[1])); variants[mid]=m
            configs[-len(opts)+[v[1] for v in vals].index(delta)]['selected']=True
        configs.append(dict(target_psnr=db,method='proposal_msscp',delta=float(np.median(p.delta)),period_min=float(p.delta.min()),period_max=float(p.delta.max()),dev_psnr=p.metadata.get('validation',{}).get('psnr'),selected=True))
        pd.DataFrame(configs).to_csv(out/'matched_calibration.csv',index=False)
        sub=out/f'matched_{db}'
        store=run(root,manifest,p,sub,list(variants),'all',seed,max_hosts,case_limit,variants,workers,SENSITIVITY_IDS)
        store.db.close(); cov=json.loads((sub/'progress_all.json').read_text()); completed.append(cov)
    tables=[]
    for db in (48,50):
        f=out/f'matched_{db}'/'summary.csv'; t=pd.read_csv(f); t['target_psnr']=db; t['psnr_offset']=t.clean_psnr-db; tables.append(t)
    pd.concat(tables,ignore_index=True).to_csv(out/'distortion_matched.csv',index=False)
    progress(out,'matched',sum(x['planned'] for x in completed),sum(x['complete'] for x in completed),sum(x['failed'] for x in completed),start,final=True)


def security(root,manifest,profile,out,seed,max_hosts=None):
    """Local threat tests only; public embedding is not authentication.
    Max-reference threshold calibrated on independent negative hosts. Scores are
    grouped by host, and identification uses only the declared reference bank.
    """
    out=Path(out); start=time.monotonic(); store=Store(out); frame=store.frame(); store.db.close()
    required={'status','method','track','case','payload','prediction'}
    if frame.empty or not required.issubset(frame.columns) or not (frame['status']=='complete').any():
        raise RuntimeError('Security requires completed main benchmark cases; run normal and operational first')
    det_progress=json.loads((out/'progress_detection.json').read_text())
    if det_progress['status']!='complete': raise RuntimeError('Security thresholds require completed negative calibration/test')
    neg=pd.read_csv(out/'negative_scores.csv',usecols=['method','split','host','track','case','reference','score','status'])
    ref=dict(payloads(root,'bundled_reference',seed)); ref.update(random1=balanced(seed),random2=balanced(seed+1))
    names=list(ref); bank=np.stack([to_bits(ref[k]) for k in names]); scores=[]; attacks=[]
    public=neg.method.unique()
    thresholds={}
    for (mid,t,c),g in neg[neg.status=='complete'].groupby(['method','track','case']):
        cal=g[g.split=='negative_calibration'].groupby('host').score.max(); test=g[g.split=='negative_test'].groupby('host').score.max()
        if not len(cal) or not len(test): continue
        threshold=calibrate_threshold(cal,.01); thresholds[(mid,t,c)]=threshold
        scores.append(dict(method=mid,track=t,case=c,task='negative_max_reference',threshold=threshold,n=len(test),accept_rate=float(np.mean(test>threshold))))
        selected=frame[(frame.status=='complete')&(frame.method==mid)&(frame.track==t)&(frame.case==c)]
        for row in selected.to_dict('records'):
            pred=np.unpackbits(np.frombuffer(bytes.fromhex(row['prediction']),dtype=np.uint8)); sc=np.mean(bank==pred,axis=1); k=int(np.argmax(sc)); true=names.index(row['payload']); others=np.delete(sc,true)
            attacks.append(dict(method=mid,host=row['host'],payload=row['payload'],track=t,case=c,task='identification',threshold=threshold,score=float(sc[true]),wrong_score=float(others.max()),accepted=int(sc[true]>threshold),wrong_accepted=int(others.max()>threshold),identified=int(k==true and sc[k]>threshold and np.sum(sc==sc[k])==1)))
    pd.DataFrame(scores).to_csv(out/'security_negative_max.csv',index=False)
    hosts=stratified_hosts([r for r in manifest['hosts'] if r['split']=='test'],max_hosts or 8)
    m=Proposal(profile)
    # Independent public assignment of the SAME method, no historical detector.
    perm=np.random.default_rng(seed+97531).permutation(len(profile.indices))
    alternate=Proposal(Profile(profile.indices[perm],profile.delta[perm],profile.down[perm],profile.up[perm],{})); planned=len(hosts)*5
    completed=0
    for h in hosts:
        if deadline_reached(): break
        x=host_image(h['path']); w1,w2=ref['random1'],ref['random2']; b1,b2=to_bits(w1),to_bits(w2)
        y1,_=m.embed(x,w1); y2,_=m.embed(x,w2); overwrite,_=m.embed(y1,w2); repeated,_=m.embed(y1,w1)
        collusion=np.rint((y1.astype(float)+y2)/2).astype(np.uint8)
        threshold=thresholds.get(('proposal_msscp','clean','clean'),float('inf'))
        # Re-embedding by an independent party is a direct forgery construction
        # for a public embedder, not a cryptographic authentication guarantee.
        cases=[('public_unauthorized_embedding',y2,m),('overwrite',overwrite,m),('repeat_same',repeated,m),('two_copy_collusion',collusion,m),('wrong_public_profile',y1,alternate)]
        for label,img,detector in cases:
            pred=to_bits(detector.extract(img)); s1=float(np.mean(pred==b1)); s2=float(np.mean(pred==b2)); attacks.append(dict(method='proposal_msscp',host=h['id'],payload='random1/random2',track='security',case=label,task=label,threshold=threshold,score=s1,wrong_score=s2,accepted=int(s1>threshold),wrong_accepted=int(s2>threshold),identified=None,psnr_host=psnr(x,img),psnr_marked=psnr(y1,img),threshold_resolvable=bool(np.isfinite(threshold)),threshold_scope='original_public_profile; descriptive only for mismatched profile'))
            completed+=1
    a=pd.DataFrame(attacks); a.to_csv(out/'security_cases.csv',index=False)
    if not a.empty: a.groupby(['method','track','case','task'])[['score','wrong_score','accepted','wrong_accepted','identified']].mean().reset_index().to_csv(out/'security_summary.csv',index=False)
    progress(out,'security',planned,completed,0,start,final=True)


def math_validation(root,manifest,profile,out,seed):
    """Measured certificate audit; no synthetic claims of experimental success."""
    out=Path(out); store=Store(out); df=store.frame(); store.db.close()
    if df.empty or not {'method','status'}.issubset(df.columns):
        raise RuntimeError('Mathematical validation requires completed main benchmark cases; run normal and operational first')
    p=df[(df.method=='proposal_msscp')&(df.status=='complete')].copy()
    if p.empty: raise ValueError('No completed proposal cases')
    p['bound_violation']=(p.ber>p.ber_bound+1e-12).astype(int)
    p['bound_slack']=p.ber_bound-p.ber
    p.groupby('track')[['ber','ber_bound','uniform_ber_bound','bound_slack','bound_violation','clean_feasible','distortion_feasible','ideal_spectral_sse','actual_clean_rgb_sse','synthesis_coordinate_sse']].agg(['mean','max','sum']).to_csv(out/'mathematical_validation.csv')
    pd.DataFrame(profile.metadata.get('calibration_candidates',[])).to_json(out/'calibration_candidates.json',orient='records',indent=2)
    # Allocation certificate and held-out calibration measurements are retained
    # in the public profile; verify certificate consistency without asserting
    # optimality of the nonlinear image-domain problem.
    cert=profile.metadata.get('allocation'); valid=None if cert is None else bool(cert.get('feasible') and cert['lower']<=cert['upper']+1e-9 and cert['cost']<=cert['budget']+1e-8)
    atomic_json(out/'math_certificate.json',{'allocation_certificate_valid':valid,'allocation':cert,'bound_violations':int(p.bound_violation.sum()),'scope':'finite additive pilot surrogate (when allocated); measured RGB energy and BER; no global integer optimality'})
    progress(out,'mathematics',len(p),len(p),0,time.monotonic(),final=True)
