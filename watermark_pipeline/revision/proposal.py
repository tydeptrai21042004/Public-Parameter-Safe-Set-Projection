"""Frozen, workflow-calibrated public carrier bank and robust interval projection.
The original implementation is retained solely as a historical/ablation core.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from watermark_pipeline.proposal import msscp_lpfc as core
from watermark_pipeline.canonical.coset import extract_bits
from .attacks import normalize, normal60, apply_normal
from .optimization import optimize, fit_transport, subset, json_transport, allocate, continuous_budget, feasible_maps
from .workflows import operational24

L=4096

def spectrum(image):
    return np.fft.rfft2(core._analyze(image if image.shape==(512,512,3) and image.dtype==np.uint8 else normalize(image)),axes=(-2,-1),norm='ortho')

def coordinates(image, indices):
    return np.abs(spectrum(image)[tuple(np.asarray(indices).T)])

def project(z,bits,delta,down,up):
    """Exact nearest nonnegative feasible interval in two adjacent parity cells."""
    z=np.asarray(z,dtype=float); b=np.asarray(bits,dtype=int); down=np.asarray(down); up=np.asarray(up)
    lo=-.5+down/delta; hi=.5-up/delta
    if delta<=0 or np.any(lo>hi) or np.any(down<=0) or np.any(up<=0): raise ValueError('Infeasible robust interval')
    x=z/delta
    qmin=np.ceil((-b-hi)/2).astype(int)
    q0=np.maximum(np.floor((x-b-lo)/2).astype(int),qmin); q1=np.maximum(q0+1,qmin)
    def cand(q):
        k=b+2*q
        return np.clip(x,np.maximum(0,k+lo),k+hi)
    p0,p1=cand(q0),cand(q1)
    return np.where(abs(p0-x)<=abs(p1-x),p0,p1)*delta

@dataclass
class Profile:
    indices: np.ndarray
    delta: float
    down: np.ndarray
    up: np.ndarray
    metadata: dict
    def __post_init__(self):
        self.indices=np.asarray(self.indices,dtype=int); self.down=np.asarray(self.down,dtype=float); self.up=np.asarray(self.up,dtype=float)
        if self.indices.shape!=(L,3) or self.down.shape!=(L,) or self.up.shape!=(L,): raise ValueError('4096 distinct carriers required')
        if len(np.unique(self.indices,axis=0))!=L or np.any(self.indices<0) or np.any(self.indices[:,0]>=3) or np.any(self.indices[:,1]>=35) or np.any(self.indices[:,2]<1) or np.any(self.indices[:,2]>=90): raise ValueError('invalid rFFT carrier bank')
        if not np.isfinite(self.delta) or self.delta<=0 or not np.all(np.isfinite(self.down+self.up)) or np.any(self.down<=0) or np.any(self.up<=0) or np.any(self.down+self.up>self.delta): raise ValueError('invalid guards')
    def save(self,path):
        Path(path).parent.mkdir(parents=True,exist_ok=True)
        Path(path).write_text(json.dumps({'indices':self.indices.tolist(),'delta':self.delta,'down':self.down.tolist(),'up':self.up.tolist(),'metadata':self.metadata},sort_keys=True))
    @classmethod
    def load(cls,path): return cls(**json.loads(Path(path).read_text()))

def legacy_profile(delta=14.5, half=.085):
    idx=np.concatenate([np.column_stack((np.full(len(a),i),a)) for i,a in enumerate(core._carrier_indices())])
    g=np.full(L,delta*(.5-half)); return Profile(idx,delta,g,g.copy(),{'variant':'legacy'})

class Proposal:
    name='Proposal method'; method_id='proposal_msscp'; is_blind=True
    def __init__(self,profile):
        self.profile=profile
        self.transport=profile.metadata.get('transport')
    def targets(self,z,bits):
        p=self.profile
        # Historical ablations use the original projection; the active profile
        # always uses the same robust preimage operator regardless of host/attack.
        return project(z,bits,p.delta,p.down,p.up) if self.transport is None else optimize(z,bits,p.delta,p.down,p.up,self.transport)[0]
    def embed_details(self,host,watermark):
        p=self.profile; host=normalize(host); bits=(np.asarray(watermark).reshape(-1)>0).astype(np.uint8)
        if bits.size!=L: raise ValueError('4096 bits required')
        maps=core._analyze(host); s=np.fft.rfft2(maps,axes=(-2,-1),norm='ortho'); ix=tuple(p.indices.T); values=s[ix]; z=np.abs(values)
        target=self.targets(z,bits)
        modified=s.copy(); modified[ix]=target*np.divide(values,z,out=np.ones_like(values),where=z>1e-12)
        delta_maps=np.fft.irfft2(modified-s,s=maps.shape[-2:],axes=(-2,-1),norm='ortho')
        # The new mathematical operator includes fixed alternating projections
        # onto the spectral equality and attainable RGB cell-sum constraints.
        if self.transport is not None and p.metadata.get('box_projection',True):
            delta_maps=feasible_maps(maps,p.indices,modified[ix])-maps
        marked,clipped=core._integer_synthesis(host,delta_maps,use_acceleration=True)
        return marked,target,coordinates(marked,p.indices)-target,int(clipped)
    def embed(self,host,watermark): return self.embed_details(host,watermark)[0],None
    def observe(self,marked): return coordinates(marked,self.profile.indices)
    def decode_coordinates(self,z):
        return (extract_bits(z,delta=self.profile.delta).reshape(64,64)*255).astype(np.uint8)
    def extract(self,marked,key=None,*,host_rgb=None): return self.decode_coordinates(self.observe(marked))
    def diagnostic_coordinates(self,z,target,syn):
        p=self.profile; total=z-target
        centres=np.floor(target/p.delta+0.5)*p.delta
        left=target-centres+p.delta/2; right=centres+p.delta/2-target
        violation=float(np.mean((total<=-left)|(total>=right)))
        conservative=float(np.mean((total<=-p.down)|(total>=p.up)))
        return {'ber_bound':violation,'uniform_ber_bound':conservative,'synthesis_abs_mean':float(np.mean(abs(syn))), 'journey_abs_mean':float(np.mean(abs(total-syn))), 'guard_violation':conservative}
    def diagnostic(self,observed,target,syn,bits): return self.diagnostic_coordinates(self.observe(observed),target,syn)
    def extract_diagnostic(self,observed,target,syn):
        z=self.observe(observed); return self.decode_coordinates(z),self.diagnostic_coordinates(z,target,syn)

def balanced(seed):
    b=np.repeat(np.arange(2,dtype=np.uint8),2048); np.random.default_rng(seed).shuffle(b); return b.reshape(64,64)*255

def calibrate_v26(hosts,engine,seed=42,quantile=.8,weight=.1,delta_values=(14.5,20,28,40,56,80),workflow_ids=None):
    """Estimate carrier-wise disturbances on actually embedded pilots, including RGB synthesis.
    Candidate banks are partitioned into two pilot groups; final profile validated separately.
    Guards never shrink to force feasibility; fail if no 4096 feasible candidates.
    """
    if not hosts: raise ValueError('development hosts required')
    pool=np.concatenate([np.column_stack((np.full(2200,i),core._carrier_indices_for_count(2200))) for i in range(3)])
    groups=[np.arange(4096),np.arange(4096,6600)]
    workflows=[w for w in operational24() if w.id in (workflow_ids or ['R01','R04','R07','R10','R13','R16','R19','R22'])]
    if not workflows: raise ValueError('no development workflows')
    # Each pool carrier is explicitly marked once per development image.
    all_down=np.zeros(6600); all_up=np.zeros(6600); reserves=np.zeros(6600); risk=np.zeros(6600); cost=np.zeros(6600)
    step=14.5
    for gi, group in enumerate(groups):
        padded=np.concatenate([group,np.setdiff1d(np.arange(6600),group)[:L-len(group)]])
        g=np.full(L,step*.415); pilot=Proposal(Profile(pool[padded],step,g,g.copy(),{})); disturbances=[]; synth=[]; costs=[]; errors=[]
        for j,host in enumerate(hosts):
            wm=balanced(seed+j); b=(wm.ravel()>0).astype(np.uint8)
            marked,target,syn,_=pilot.embed_details(host,wm)
            synth.append(abs(syn[:len(group)])); costs.append((target[:len(group)]-coordinates(host,pool[group]))**2)
            for w in workflows:
                y,_=engine.apply(marked,w); final=coordinates(y,pool[group]); e=final-target[:len(group)]-syn[:len(group)]
                disturbances.append(e); errors.append(extract_bits(final,delta=step)!=b[:len(group)])
        d=np.asarray(disturbances); reserve=np.quantile(synth,quantile,axis=0)+.05
        reserves[group]=reserve
        all_down[group]=np.maximum(.05,np.quantile(np.maximum(-d,0),quantile,axis=0)+reserve)
        all_up[group]=np.maximum(.05,np.quantile(np.maximum(d,0),quantile,axis=0)+reserve)
        risk[group]=np.mean(errors,axis=0); cost[group]=np.mean(costs,axis=0)
    score=risk+weight*cost/max(float(np.median(cost)),1e-9)
    # Candidate selection is an additive surrogate. Guard estimates are from pilot bank,
    # not universal guarantees; independent development and test measurements are required.
    for delta in delta_values:
        feasible=np.flatnonzero(all_down+all_up+.1<=delta)
        if len(feasible)<L: continue
        chosen=feasible[np.argsort(score[feasible],kind='stable')[:L]]
        chosen=np.sort(chosen)
        return Profile(pool[chosen],float(delta),all_down[chosen]+.05,all_up[chosen]+.05,{'quantile':quantile,'weight':weight,'pilot_delta':step,'development_hosts':len(hosts),'calibration_workflows':[w.id for w in workflows],'feasible_count':len(feasible),'field_counts':np.bincount(pool[chosen,0],minlength=3).tolist(),'risk_mean':float(risk[chosen].mean()),'synthesis_reserve':reserves[chosen].tolist()})
    raise RuntimeError('No period provides 4096 feasible carriers. Expand predeclared grid or revise capacity; no guard clipping.')


def _calibration_conditions(workflow_ids=None):
    # One moderate condition per selected mechanism; keep all remaining cases
    # out of the fitting distribution. Each track receives half of the mass.
    normal_ids={'N02','N05','N08','N14','N23','N32','N38','N44','N50','N53','N56','N59'}
    normal=[c for c in normal60() if c.id in normal_ids]
    workflows=[w for w in operational24() if w.id in (workflow_ids or ['R01','R04','R07','R10','R13','R16','R19','R22'])]
    if not workflows: raise ValueError('no calibration workflows')
    conditions=[('normal',c) for c in normal]+[('operational',w) for w in workflows]
    weights=np.r_[np.full(len(normal),.5/len(normal)),np.full(len(workflows),.5/len(workflows))]
    return conditions,weights


def _observations(engine,marked,indices,conditions,seed):
    out=[]
    for t,c in conditions:
        y=apply_normal(marked,c,seed) if t=='normal' else engine.apply(marked,c)[0]
        out.append(coordinates(y,indices))
    return np.asarray(out)


def calibrate(hosts,engine,seed=42,quantile=.8,weight=.1,delta_values=(14.5,20.,26.),workflow_ids=None):
    """Fit robust preimages on dev hosts; freeze one profile before test.

    A disjoint dev holdout selects the public period and measures actual RGB
    fidelity and BER. Two target profiles are recorded for matched experiments.
    All model costs are surrogate costs; observed PSNR remains authoritative.
    """
    if len(hosts)<2: raise ValueError('At least two development hosts required')
    if not 0<quantile<=1 or weight<=0: raise ValueError('Invalid calibration settings')
    from watermark_pipeline.shared.metrics import psnr
    pool=np.concatenate([np.column_stack((np.full(2200,i),core._carrier_indices_for_count(2200))) for i in range(3)])
    groups=[np.arange(L),np.arange(L,len(pool))]
    # Interleave sources in the input order by using a seeded split; never test.
    order=np.random.default_rng(seed).permutation(len(hosts)); nval=max(1,len(hosts)//5)
    fit=[hosts[i] for i in order[nval:]]; val=[hosts[i] for i in order[:nval]]
    conditions,weights=_calibration_conditions(workflow_ids)
    ids=[c.id for _,c in conditions]; summaries=[]; candidates={48:None,50:None}
    for delta in delta_values:
        delta=float(delta); g=delta*.415
        models=[]; additive_models=[]; zs=[]; bits=[]; syns=[]; fit_errors=[]
        for gi,group in enumerate(groups):
            padded=np.concatenate([group,np.setdiff1d(np.arange(len(pool)),group)[:L-len(group)]])
            pilot=Proposal(Profile(pool[padded],delta,np.full(L,g),np.full(L,g),{}))
            targets=[]; observed=[]; source=[]; payload=[]; syn=[]
            for i,host in enumerate(fit):
                wm=balanced(seed+gi*1000+i); b=(wm.ravel()>0).astype(np.uint8)
                marked,t,e,_=pilot.embed_details(host,wm)
                n=len(group); targets.append(t[:n]); syn.append(abs(e[:n])); source.append(coordinates(host,pool[group])); payload.append(b[:n])
                observed.append(_observations(engine,marked,pool[group],conditions,seed+i))
            tr,metrics=fit_transport(np.asarray(targets),np.asarray(observed),weights,delta,bins=3)
            models.append(tr); additive_models.append(fit_transport(np.asarray(targets),np.asarray(observed),weights,delta,bins=3,additive=True)[0]); fit_errors.append(metrics); zs.append(np.asarray(source)); bits.append(np.asarray(payload)); syns.append(np.asarray(syn))
        tr={**models[0],**{k:np.concatenate([m[k] for m in models],axis=0) for k in ('a','c','r')}}
        tr['penalty']=float(weight)
        additive={**additive_models[0],**{k:np.concatenate([m[k] for m in additive_models],axis=0) for k in ('a','c','r')}}
        additive['penalty']=float(weight)
        z=np.concatenate(zs,axis=1); b=np.concatenate(bits,axis=1); syn=np.concatenate(syns,axis=1)
        reserve=np.quantile(syn,quantile,axis=0)
        # Reserve is part of the fixed clean margin; carriers whose residual
        # reserve exceeds half a period are infeasible for this profile.
        for guard_fraction in (.25,.415):
            guard=np.maximum(delta*guard_fraction,reserve+.05); feasible=np.flatnonzero(guard<=delta/2)
            if len(feasible)<L:
                summaries.append({'delta':delta,'guard_fraction':guard_fraction,'status':'insufficient_clean_feasible_carriers','feasible_count':len(feasible)}); continue
            tf=subset(tr,feasible); gf=guard[feasible]; costs=[]; risks=[]
            for zi,bi in zip(z[:,feasible],b[:,feasible]):
                u,r,_=optimize(zi,bi,delta,gf,gf,tf)
                costs.append(2*(u-zi)**2); risks.append(r)
            cost=np.mean(costs,axis=0); risk=np.mean(risks,axis=0)
            for db in candidates:
                # Reserve 10% continuous energy for integer realization; measure
                # actual integer PSNR on holdout. This is an expected, not hard,
                # per-host distortion budget.
                chosen,cert=allocate(risk,cost,.9*continuous_budget(db),L)
                selected=feasible[np.sort(chosen)]
                md={'variant':'robust_preimage','transport':json_transport(subset(tr,selected)),
                    'quantile':quantile,'weight':weight,'guard_fraction':guard_fraction,'development_hosts':len(hosts),'fit_hosts':len(fit),'validation_hosts':len(val),
                    'calibration_workflows':ids,'calibration_conditions':ids,'feasible_count':len(feasible),'target_psnr':db,
                    'field_counts':np.bincount(pool[selected,0],minlength=3).tolist(),'allocation':cert,
                    'synthesis_reserve':reserve[selected].tolist(),'transport_fit':fit_errors}
                p=Profile(pool[selected],delta,guard[selected],guard[selected],md); method=Proposal(p)
                checks=[]
                for i,host in enumerate(val):
                    wm=balanced(seed+10000+i); bit=(wm.ravel()>0).astype(np.uint8)
                    marked,t,e,clip=method.embed_details(host,wm)
                    obs=_observations(engine,marked,p.indices,conditions,seed+10000+i)
                    errs=np.mean(extract_bits(obs,delta=delta).reshape(obs.shape)!=bit[None,:],axis=1)
                    predicted=optimize(coordinates(host,p.indices),bit,delta,p.down,p.up,p.metadata['transport'])[1].mean()
                    atr=subset(additive,selected)
                    # Residual-bin center predictions, averaged within each condition.
                    def predict(model):
                        return (np.asarray(model['a'])*t[:,None]+np.asarray(model['c'])).reshape(L,len(conditions),3).mean(axis=2).T
                    affine_rmse=float(np.sqrt(np.mean((obs-predict(p.metadata['transport']))**2)))
                    additive_rmse=float(np.sqrt(np.mean((obs-predict(atr))**2)))
                    checks.append([psnr(host,marked),np.mean(extract_bits(t+e,delta=delta)!=bit),float(errs@weights),predicted,clip,affine_rmse,additive_rmse])
                q=np.mean(checks,axis=0)
                validation={'psnr':float(q[0]),'clean_ber':float(q[1]),'balanced_ber':float(q[2]),'surrogate_risk':float(q[3]),'clipping_mean':float(q[4]),'heldout_affine_bin_center_rmse':float(q[5]),'heldout_additive_bin_center_rmse':float(q[6]),'exact_clean_fraction':float(np.mean(np.asarray(checks)[:,1]==0))}
                md['validation']=validation; summaries.append({'delta':delta,'guard_fraction':guard_fraction,'target_psnr':db,'allocation':cert,'validation':validation})
                # Explicit development-only ordering: fidelity violation, clean
                # errors, then attack risk. No per-test parameter switching.
                score=(not cert['feasible'],max(0.,db-q[0]),q[1],q[2],-q[0])
                if candidates[db] is None or score<candidates[db][0]:
                    if db==48: md['additive_transport']=json_transport(subset(additive,selected))
                    candidates[db]=(score,p)
        print('V27 calibration period',delta,'complete',flush=True)
    if not all(candidates.values()): raise RuntimeError('No feasible calibration candidates; inspect development reserve')
    selected={db:entry[1] for db,entry in candidates.items()}
    # Primary operating point is 48 dB; 50 dB remains a separate matched
    # comparison, both frozen before evaluating test images.
    p=selected[48]; other=selected[50]
    p.metadata['calibration_candidates']=summaries
    p.metadata['dev_fit_indices']=order[nval:].tolist(); p.metadata['dev_validation_indices']=order[:nval].tolist()
    # Historical V26 profile is calibrated on the identical development hosts
    # and used only as a comparator. Its failure does not select a different
    # active proposal.
    try:
        old=calibrate_v26(hosts,engine,seed,quantile,weight,workflow_ids=workflow_ids)
        p.metadata['v26_reference']={'indices':old.indices.tolist(),'delta':old.delta,'down':old.down.tolist(),'up':old.up.tolist(),'metadata':old.metadata}
    except RuntimeError as exc:
        p.metadata['v26_reference_error']=str(exc)
    p.metadata['matched_50']={'indices':other.indices.tolist(),'delta':other.delta,'down':other.down.tolist(),'up':other.up.tolist(),'metadata':other.metadata}
    return p
