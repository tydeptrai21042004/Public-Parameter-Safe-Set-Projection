"""Frozen, workflow-calibrated public carrier bank and robust interval projection.
The original implementation is retained solely as a historical/ablation core.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from watermark_pipeline.proposal import msscp_lpfc as core
from watermark_pipeline.canonical.coset import extract_bits
from .attacks import normalize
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
    def __init__(self,profile): self.profile=profile
    def embed_details(self,host,watermark):
        p=self.profile; host=normalize(host); bits=(np.asarray(watermark).reshape(-1)>0).astype(np.uint8)
        if bits.size!=L: raise ValueError('4096 bits required')
        maps=core._analyze(host); s=np.fft.rfft2(maps,axes=(-2,-1),norm='ortho'); ix=tuple(p.indices.T); values=s[ix]; z=np.abs(values)
        target=project(z,bits,p.delta,p.down,p.up)
        modified=s.copy(); modified[ix]=target*np.divide(values,z,out=np.ones_like(values),where=z>1e-12)
        delta_maps=np.fft.irfft2(modified-s,s=maps.shape[-2:],axes=(-2,-1),norm='ortho')
        marked,clipped=core._integer_synthesis(host,delta_maps,use_acceleration=True)
        return marked,target,coordinates(marked,p.indices)-target,int(clipped)
    def embed(self,host,watermark): return self.embed_details(host,watermark)[0],None
    def observe(self,marked): return coordinates(marked,self.profile.indices)
    def decode_coordinates(self,z):
        return (extract_bits(z,delta=self.profile.delta).reshape(64,64)*255).astype(np.uint8)
    def extract(self,marked,key=None,*,host_rgb=None): return self.decode_coordinates(self.observe(marked))
    def diagnostic_coordinates(self,z,target,syn):
        p=self.profile; total=z-target
        violation=float(np.mean((total<=-p.down)|(total>=p.up)))
        return {'ber_bound':violation,'synthesis_abs_mean':float(np.mean(abs(syn))), 'journey_abs_mean':float(np.mean(abs(total-syn))), 'guard_violation':violation}
    def diagnostic(self,observed,target,syn,bits): return self.diagnostic_coordinates(self.observe(observed),target,syn)
    def extract_diagnostic(self,observed,target,syn):
        z=self.observe(observed); return self.decode_coordinates(z),self.diagnostic_coordinates(z,target,syn)

def balanced(seed):
    b=np.repeat(np.arange(2,dtype=np.uint8),2048); np.random.default_rng(seed).shuffle(b); return b.reshape(64,64)*255

def calibrate(hosts,engine,seed=42,quantile=.8,weight=.1,delta_values=(14.5,20,28,40,56,80),workflow_ids=None):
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
