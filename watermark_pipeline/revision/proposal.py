"""Bandwise budget-optimal safe-set projection (BBSP)."""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from scipy.fft import rfft2, irfft2
from .attacks import normalize, normal60, apply_normal
from .workflows import operational24
from .optimization import energy_budget, optimal_margin
from numba import njit
from .fast_runtime import deadline_reached

L=4096
ROOT3=np.sqrt(3.)
# Fixed disjoint low-frequency reference; 1800 is a coordinate unit, not a
# learned threshold. Rescaling it and all periods/margins equally changes nothing.
REFERENCE_UNIT=1800.
REFERENCE_RADIUS=8
_ry,_rx=np.meshgrid(np.arange(512),np.arange(257),indexing='ij')
_REFERENCE=(_rx>0)&(np.minimum(_ry,512-_ry)**2+_rx**2<=REFERENCE_RADIUS**2)

def reference_scale(s):
    """RMS of untouched Fourier magnitudes in the public reference bank."""
    a=float(np.sqrt(np.mean(np.abs(s[_REFERENCE])**2))/REFERENCE_UNIT)
    # A zero reference has no projective chart; define a finite extension for
    # degenerate negative inputs. Invariance is asserted only for a>0.
    return a if a>0 else 1.

def normalized_coordinates(s,indices):
    return np.abs(s[tuple(np.asarray(indices).T)])/reference_scale(s)

def spectral_energy(s,indices,target):
    """Exact continuous Parseval cost before integer RGB realization."""
    return float(2*reference_scale(s)**2*np.sum((target-normalized_coordinates(s,indices))**2))

def spectrum(image):
    x=np.asarray(image)
    if x.shape!=(512,512,3) or x.dtype!=np.uint8: x=normalize(x)
    return rfft2(x.sum(axis=2,dtype=np.float64)/ROOT3,norm='ortho',workers=1)

def coordinates(image,indices):
    return normalized_coordinates(spectrum(image),indices)

def candidate_bank(count=6600):
    """Exclude DC, Nyquist and self-conjugate columns; one member of each pair."""
    y,x=np.meshgrid(np.arange(512),np.arange(1,256),indexing='ij')
    yy=np.minimum(y,512-y); radius=(yy**2+x**2).ravel()
    eligible=np.flatnonzero(radius>REFERENCE_RADIUS**2)
    order=eligible[np.argsort(radius[eligible],kind='stable')[:count]]
    return np.column_stack((y.ravel()[order],x.ravel()[order]))

# Fixed disjoint layout, identical to the successful bandwise pilot.
_POOL=candidate_bank(6600)
_IS_REF=(_POOL[:,0]+2*_POOL[:,1])%4==0
_CARRIERS=_POOL[~_IS_REF][:L]
_REFS=_POOL[_IS_REF]
def _radius(idx):
    return np.hypot(np.minimum(idx[:,0],512-idx[:,0]),idx[:,1])
_EDGES=np.quantile(_radius(_CARRIERS),np.arange(1,8)/8)
_REF_GROUP=np.searchsorted(_EDGES,_radius(_REFS))
_BAND_REFS=tuple(tuple(_REFS[_REF_GROUP==g].T) for g in range(8))
_BAND_MASK=np.zeros((512,257),bool)
_BAND_MASK[tuple(_REFS.T)]=True

def raw_bands(s):
    return np.array([np.mean(np.abs(s[ix])) for ix in _BAND_REFS])

def scales(s,p):
    if p.metadata.get('chart','global')=='global':
        return np.full(L,reference_scale(s))
    units=np.asarray(p.metadata['band_units'],float)
    # Finite extension for degenerate reference bands; invariance applies only
    # where the chart is nondegenerate. A tiny positive floor avoids overflow.
    return np.maximum(raw_bands(s)/units,1e-10)[np.searchsorted(_EDGES,_radius(p.indices))]

def fit_units(hosts):
    ss=[spectrum(x) for x in hosts]
    units=np.median([raw_bands(s)/reference_scale(s) for s in ss],axis=0)
    if not np.all(np.isfinite(units)) or np.any(units<=0):
        raise ValueError('Degenerate development band units')
    return units.tolist()

def project(z,bits,delta,down,up):
    """Nearest nonnegative parity interval; exact for symmetric or asymmetric guards."""
    z=np.asarray(z,float); b=np.asarray(bits,int); d=np.asarray(delta,float)
    lo=-.5+np.asarray(down)/d; hi=.5-np.asarray(up)/d
    if np.any(d<=0) or np.any(lo>hi+1e-14) or np.any(lo<=-.5) or np.any(hi>=.5): raise ValueError('Invalid safe interval')
    x=z/d; qmin=np.ceil((-b-hi)/2).astype(int)
    q0=np.maximum(np.floor((x-b-lo)/2).astype(int),qmin); q1=q0+1
    def cand(q):
        k=b+2*q
        return np.clip(x,np.maximum(0,k+lo),k+hi)
    a,c=cand(q0),cand(q1)
    return np.where(abs(a-x)<=abs(c-x),a,c)*d

def parity(z,delta): return np.floor(np.asarray(z)/delta+.5).astype(np.int64)%2

@dataclass
class Profile:
    indices: np.ndarray
    delta: np.ndarray
    down: np.ndarray
    up: np.ndarray
    metadata: dict
    def __post_init__(self):
        self.indices=np.asarray(self.indices,dtype=int)
        self.delta=np.broadcast_to(np.asarray(self.delta,float),(L,)).copy()
        self.down=np.broadcast_to(np.asarray(self.down,float),(L,)).copy()
        self.up=np.broadcast_to(np.asarray(self.up,float),(L,)).copy()
        if self.indices.shape!=(L,2) or len(np.unique(self.indices,axis=0))!=L or np.any(self.indices<0) or np.any(self.indices[:,0]>=512) or np.any(self.indices[:,1]<1) or np.any(self.indices[:,1]>=256): raise ValueError('Invalid independent Fourier bank')
        if np.any(_REFERENCE[tuple(self.indices.T)]): raise ValueError('Carrier bank overlaps public reference')
        if self.metadata.get('chart','global')=='bandwise':
            units=np.asarray(self.metadata.get('band_units',[]),float)
            if units.shape!=(8,) or not np.all(np.isfinite(units)) or np.any(units<=0): raise ValueError('Invalid public band units')
            if np.any(_BAND_MASK[tuple(self.indices.T)]): raise ValueError('Carrier bank overlaps band reference')
        if self.metadata.get('budget_optimal',False):
            if not np.all(self.delta==self.delta[0]): raise ValueError('Budget solver requires common period')
            if not 0<float(self.metadata.get('budget_fraction',0))<=1 or not np.isfinite(float(self.metadata.get('target_psnr',np.nan))): raise ValueError('Invalid budget parameters')
        if not np.all(np.isfinite(self.delta+self.down+self.up)) or np.any(self.delta<=0) or np.any(self.down<=0) or np.any(self.up<=0) or np.any(self.down+self.up>self.delta+1e-12): raise ValueError('Invalid periods or margins')
    def as_dict(self):
        return dict(indices=self.indices.tolist(),delta=self.delta.tolist(),down=self.down.tolist(),up=self.up.tolist(),metadata=self.metadata)
    def save(self,path):
        p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(self.as_dict(),sort_keys=True,allow_nan=False))
    @classmethod
    def load(cls,path): return cls(**json.loads(Path(path).read_text()))

def uniform_profile(delta=22.,fraction=.25):
    """Uniform configuration of the same method, used for tests and ablations only."""
    return Profile(candidate_bank(L),delta,delta*fraction,delta*fraction,{})

def _integer_realization_reference(host,v):
    """Exact min-SSE integer RGB increments for each nearest attainable sum.

    For a signed sum s, all optimal increments have its sign. Water filling
    distributes |s| among the three channels subject to their headroom.
    This is not a global integer optimum for Fourier magnitude constraints.
    """
    x=host.astype(np.int16); desired=np.rint(ROOT3*v).astype(np.int32)
    sign=np.where(desired<0,-1,1).astype(np.int16)
    cap=np.where(sign[...,None]>0,255-x,x).astype(np.int32)
    s=np.minimum(abs(desired),cap.sum(axis=2)); a=np.sort(cap,axis=2)
    q=np.maximum.reduce([s//3,(s-a[...,0])//2,s-a[...,0]-a[...,1]])
    q=np.maximum(q,0); d=np.minimum(cap,q[...,None]); rem=s-d.sum(axis=2)
    eligible=d<cap; d=d+(eligible & (np.cumsum(eligible,axis=2)<=rem[...,None]))
    return (x+sign[...,None]*d).astype(np.uint8),int(np.count_nonzero(abs(desired)>s))

@njit(cache=True)
def integer_realization(host,v):
 h,w,_=host.shape;out=np.empty_like(host); clipped=0
 for i in range(h):
  for j in range(w):
   desired=int(np.rint(np.sqrt(3.)*v[i,j]));sign=-1 if desired<0 else 1
   c0=255-int(host[i,j,0]) if sign>0 else int(host[i,j,0]);c1=255-int(host[i,j,1]) if sign>0 else int(host[i,j,1]);c2=255-int(host[i,j,2]) if sign>0 else int(host[i,j,2]);s=min(abs(desired),c0+c1+c2)
   if abs(desired)>s:clipped+=1
   a=min(c0,c1,c2);b=c0+c1+c2-max(c0,c1,c2)-a
   q=max(0,s//3,(s-a)//2,s-a-b)
   d0=min(q,c0);d1=min(q,c1);d2=min(q,c2);rem=s-d0-d1-d2
   if rem>0 and d0<c0:d0+=1;rem-=1
   if rem>0 and d1<c1:d1+=1;rem-=1
   if rem>0 and d2<c2:d2+=1
   out[i,j,0]=int(host[i,j,0])+sign*d0;out[i,j,1]=int(host[i,j,1])+sign*d1;out[i,j,2]=int(host[i,j,2])+sign*d2
 return out,clipped
class Proposal:
    name='Proposal method'; method_id='proposal_msscp'; is_blind=True
    def __init__(self,profile): self.profile=profile
    def targets(self,z,bits,a=None):
        p=self.profile
        if p.metadata.get('budget_optimal',False):
            if a is None: raise ValueError('Physical scale required for budget projection')
            d=float(p.delta[0]); b=np.asarray(bits,int)
            k=b+2*np.maximum(0,np.floor((z/d-b)/2+.5).astype(np.int64))
            t=d/2-np.abs(z-k*d)
            budget=energy_budget(p.metadata['target_psnr'])*p.metadata['budget_fraction']
            # Explicitly return the smallest positive guard if even clean parity
            # cannot fit the continuous budget. RGB and continuous violations
            # are recorded, not excluded from attack comparisons.
            gamma,_=optimal_margin(t,2*a*a,budget,d/2)
            return project(z,b,d,gamma,gamma)
        return project(z,bits,p.delta,p.down,p.up)
    def _embed(self,host,watermark):
        p=self.profile; host=normalize(host); bits=(np.asarray(watermark).reshape(-1)>0).astype(np.uint8)
        if bits.size!=L: raise ValueError('4096 bits required')
        s=spectrum(host); ix=tuple(p.indices.T); val=s[ix]; mag=np.abs(val); a=scales(s,p); z=mag/a; target=self.targets(z,bits,a)
        ds=np.zeros_like(s); ds[ix]=(a*target-mag)*np.divide(val,mag,out=np.ones_like(val),where=mag>0)
        v=irfft2(ds,s=(512,512),norm='ortho',workers=1)
        marked,clipped=integer_realization(host,v)
        energy=float(np.dot(2*a*a,(target-z)**2))
        return marked,target,clipped,energy
    def embed_details(self,host,watermark):
        marked,target,clipped,_=self._embed(host,watermark)
        return marked,target,self.observe(marked)-target,clipped
    def embed(self,host,watermark): return self._embed(host,watermark)[0],None
    def observe(self,marked):
        s=spectrum(marked); return np.abs(s[tuple(self.profile.indices.T)])/scales(s,self.profile)
    def decode_coordinates(self,z): return (parity(z,self.profile.delta).reshape(64,64)*255).astype(np.uint8)
    def extract(self,marked,key=None,*,host_rgb=None): return self.decode_coordinates(self.observe(marked))
    def diagnostic_coordinates(self,z,target,syn):
        p=self.profile; total=z-target; centres=np.floor(target/p.delta+.5)*p.delta
        left=target-centres+p.delta/2; right=centres+p.delta/2-target
        bound=float(np.mean((total<=-left)|(total>=right)))
        # Actual per-embedding minimum margin, not the placeholder profile guard.
        guard=float(np.min(np.minimum(left,right)))
        conservative=float(np.mean(abs(total)>=guard))
        return dict(ber_bound=bound,uniform_ber_bound=conservative,realized_min_margin=guard,synthesis_abs_mean=float(np.mean(abs(syn))),journey_abs_mean=float(np.mean(abs(total-syn))),guard_violation=conservative)
    def diagnostic(self,observed,target,syn,bits): return self.diagnostic_coordinates(self.observe(observed),target,syn)
    def extract_diagnostic(self,observed,target,syn):
        z=self.observe(observed); return self.decode_coordinates(z),self.diagnostic_coordinates(z,target,syn)

def balanced(seed):
    b=np.repeat(np.arange(2,dtype=np.uint8),2048); np.random.default_rng(seed).shuffle(b); return b.reshape(64,64)*255

def _calibration_conditions(workflow_ids=None):
    ids={'N02','N05','N08','N14','N23','N32','N38','N44','N50','N53','N56','N59'}
    normal=[c for c in normal60() if c.id in ids]
    workflows=[w for w in operational24() if w.id in (workflow_ids or ['R01','R04','R07','R10','R13','R16','R19','R22'])]
    if not workflows: raise ValueError('No calibration workflows')
    return normal,workflows

def calibrate(hosts,engine,seed=42,delta_values=(14.,16.,17.55078125,19.),workflow_ids=None):
    """Freeze band units on development fit hosts; select period on disjoint
    development validation hosts. No test image participates in calibration.
    The continuous reserve is the tested pilot value, not an RGB theorem.
    """
    if len(hosts)<2: raise ValueError('At least two development hosts required')
    hosts=[normalize(x) for x in hosts]; order=np.random.default_rng(seed).permutation(len(hosts)); nv=max(1,len(hosts)//5)
    fit=[hosts[i] for i in order[nv:]]; val=[hosts[i] for i in order[:nv]]
    units=fit_units(fit); normal,workflows=_calibration_conditions(workflow_ids)
    summaries=[]
    def make(d,db,chart='bandwise',optimal=True):
        return Profile(_CARRIERS,d,d/4,d/4,dict(chart=chart,band_units=units,budget_optimal=optimal,budget_fraction=.7,target_psnr=db,coordinate_chart='bandwise_budget_optimal_safe_set'))
    def evaluate(p):
        m=Proposal(p); records=[]; budget=energy_budget(p.metadata['target_psnr'])
        for j,x in enumerate(val):
            if deadline_reached(): raise TimeoutError('Calibration deadline')
            wm=balanced(seed+10000+j); bits=wm.ravel()>0; y,t,clip,e=m._embed(x,wm)
            sse=float(np.sum((x.astype(float)-y)**2)); clean=float(np.mean(m.extract(y)!=wm))
            n=float(np.mean([np.mean(m.extract(apply_normal(y,c,seed+j))!=wm) for c in normal])); o=float(np.mean([np.mean(m.extract(engine.apply(y,c)[0])!=wm) for c in workflows]))
            records.append((sse,clean,n,o,clip,e))
        a=np.array(records); ps=10*np.log10(255**2*val[0].size/np.maximum(a[:,0],1e-12))
        return dict(psnr=float(ps.mean()),min_psnr=float(ps.min()),mean_integer_sse=float(a[:,0].mean()),clean_ber=float(a[:,1].mean()),exact_clean_fraction=float(np.mean(a[:,1]==0)),normal_ber=float(a[:,2].mean()),operational_ber=float(a[:,3].mean()),balanced_ber=float(a[:,2:4].mean()),clipping_mean=float(a[:,4].mean()),distortion_feasible_fraction=float(np.mean(a[:,0]<=budget)),continuous_feasible_fraction=float(np.mean(a[:,5]<=budget*p.metadata['budget_fraction']+1e-6)))
    def select(db):
        candidates=[]
        for d in delta_values:
            p=make(d,db); v=evaluate(p); p.metadata['validation']=v
            summaries.append(dict(target_psnr=db,period=float(d),validation=v))
            score=(v['clean_ber']>0,1-v['distortion_feasible_fraction'],1-v['continuous_feasible_fraction'],v['clean_ber'],v['balanced_ber'],-v['psnr'])
            candidates.append((score,p))
        return min(candidates,key=lambda x:x[0])[1]
    main=select(50.2); p48=select(48); p50=select(50)
    d=float(main.delta[0]); variants={}
    # Same carriers, period, and public units: isolate the two mathematical changes.
    for name,chart,optimal in [('global_fixed','global',False),('band_fixed','bandwise',False),('global_budget','global',True)]:
        p=make(d,50.2,chart,optimal); p.metadata['validation']=evaluate(p); variants[name]=p.as_dict()
    main.metadata.update(matched_48=p48.as_dict(),matched_50=p50.as_dict(),ablation_profiles=variants,calibration_candidates=summaries,calibration_conditions=[c.id for c in normal+workflows],dev_fit_indices=order[nv:].tolist(),dev_validation_indices=order[:nv].tolist(),development_hosts=len(hosts),fit_hosts=len(fit),validation_hosts=len(val),parameter_grid=list(delta_values),energy_scope='exact weighted continuous frontier; actual RGB feasibility audited separately')
    return main
