"""Reference-normalized Fourier safe-set projection with public parameters."""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from scipy.fft import rfft2, irfft2
from .attacks import normalize, normal60, apply_normal
from .workflows import operational24
from .optimization import allocate, energy_budget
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

def integer_realization(host,v):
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

class Proposal:
    name='Proposal method'; method_id='proposal_msscp'; is_blind=True
    def __init__(self,profile): self.profile=profile
    def targets(self,z,bits):
        p=self.profile; return project(z,bits,p.delta,p.down,p.up)
    def embed_details(self,host,watermark):
        p=self.profile; host=normalize(host); bits=(np.asarray(watermark).reshape(-1)>0).astype(np.uint8)
        if bits.size!=L: raise ValueError('4096 bits required')
        s=spectrum(host); ix=tuple(p.indices.T); val=s[ix]; z=np.abs(val); a=reference_scale(s); target=self.targets(z/a,bits)
        ds=np.zeros_like(s); ds[ix]=(a*target-z)*np.divide(val,z,out=np.ones_like(val),where=z>0)
        v=irfft2(ds,s=(512,512),norm='ortho',workers=1)
        marked,clipped=integer_realization(host,v)
        return marked,target,coordinates(marked,p.indices)-target,clipped
    def embed(self,host,watermark): return self.embed_details(host,watermark)[0],None
    def observe(self,marked): return coordinates(marked,self.profile.indices)
    def decode_coordinates(self,z): return (parity(z,self.profile.delta).reshape(64,64)*255).astype(np.uint8)
    def extract(self,marked,key=None,*,host_rgb=None): return self.decode_coordinates(self.observe(marked))
    def diagnostic_coordinates(self,z,target,syn):
        p=self.profile; total=z-target; centres=np.floor(target/p.delta+.5)*p.delta
        left=target-centres+p.delta/2; right=centres+p.delta/2-target
        bound=float(np.mean((total<=-left)|(total>=right)))
        conservative=float(np.mean((total<=-p.down)|(total>=p.up)))
        return dict(ber_bound=bound,uniform_ber_bound=conservative,synthesis_abs_mean=float(np.mean(abs(syn))),journey_abs_mean=float(np.mean(abs(total-syn))),guard_violation=conservative)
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

def _observe(engine,y,idx,normal,workflows,seed):
    if deadline_reached(): raise TimeoutError('Calibration deadline')
    n=np.array([coordinates(apply_normal(y,c,seed),idx) for c in normal]); o=np.array([coordinates(engine.apply(y,w)[0],idx) for w in workflows]); return n,o

def _energy(x,y): return float(np.sum((x.astype(np.float64)-y)**2))

def _profile(pool,i,q,grid,md):
    d=grid[q,0]; g=d*grid[q,1]; return Profile(pool[i],d,g,g,md)

def calibrate(hosts,engine,seed=42,delta_values=(16.,19.,22.,26.),workflow_ids=None):
    """Fit pilot parity risks, allocate a joint bank, then validate actual RGB energy.

    The pilot energy allocation uses a measured integer/spectral energy ratio,
    not a separable exact integer cost. Whole-profile holdout energy is authoritative.
    No evaluation/test host is used for selecting the frozen public profile.
    """
    if len(hosts)<2: raise ValueError('At least two development hosts required')
    hosts=[normalize(x) for x in hosts]; order=np.random.default_rng(seed).permutation(len(hosts)); nv=max(1,len(hosts)//5)
    fit=[hosts[i] for i in order[nv:]]; val=[hosts[i] for i in order[:nv]]
    pool=candidate_bank(); grid=np.array([(d,g) for d in delta_values for g in (.25,.415)],float)
    normal,workflows=_calibration_conditions(workflow_ids); shape=(len(pool),len(grid)); rn=np.zeros(shape); ro=np.zeros(shape); ec=np.zeros(shape); cc=np.zeros(shape); clean=np.zeros(shape)
    for q,(d,f) in enumerate(grid):
        for gi,group in enumerate((np.arange(L),np.arange(L,len(pool)))):
            padded=np.r_[group,np.setdiff1d(np.arange(len(pool)),group)[:L-len(group)]]; k=len(group)
            m=Proposal(Profile(pool[padded],d,d*f,d*f,{}))
            for j,x in enumerate(fit):
                wm=balanced(seed+gi*1000+j); b=(wm.ravel()>0)[:k]; y,t,syn,_=m.embed_details(x,wm)
                sx=spectrum(x); ideal=2*reference_scale(sx)**2*(t-normalized_coordinates(sx,pool[padded]))**2; actual=_energy(x,y); factor=actual/max(float(ideal.sum()),1e-12)
                ec[group,q]+=ideal[:k]*factor; cc[group,q]+=ideal[:k]; clean[group,q]+=(parity(t[:k]+syn[:k],d)!=b)
                a,c=_observe(engine,y,pool[group],normal,workflows,seed+j)
                rn[group,q]+=np.mean(parity(a,d)!=b,axis=0); ro[group,q]+=np.mean(parity(c,d)!=b,axis=0)
        print(f'Calibration pilot period={d:g} guard={f:g} complete',flush=True)
    rn/=len(fit); ro/=len(fit); ec/=len(fit); cc/=len(fit); clean/=len(fit)
    # Clean errors penalized in the finite surrogate; full-profile clean BER is measured.
    rn+=2*clean; ro+=2*clean
    summaries=[]
    def validate(p):
        m=Proposal(p); checks=[]
        for j,x in enumerate(val):
            wm=balanced(seed+10000+j); bits=wm.ravel()>0; y,t,syn,clip=m.embed_details(x,wm)
            a,c=_observe(engine,y,p.indices,normal,workflows,seed+10000+j)
            en=_energy(x,y); checks.append([en,np.mean(parity(t+syn,p.delta)!=bits),np.mean(parity(a,p.delta)!=bits),np.mean(parity(c,p.delta)!=bits),clip])
        a=np.array(checks); en=float(a[:,0].mean()); ps=float(np.mean(10*np.log10(255**2*val[0].size/np.maximum(a[:,0],1e-12))))
        return dict(psnr=ps,mean_integer_sse=en,clean_ber=float(a[:,1].mean()),exact_clean_fraction=float(np.mean(a[:,1]==0)),normal_ber=float(a[:,2].mean()),operational_ber=float(a[:,3].mean()),balanced_ber=float(a[:,2:4].mean()),clipping_mean=float(a[:,4].mean()))
    def select(db,mode='full'):
        # Same selection rule for all mathematical variants; whole-bank validation
        # prevents treating the additive surrogate as exact integer energy.
        best=None; budget=energy_budget(db)
        specs=[]
        if mode=='uniform_bank':
            for qi in range(len(grid)): specs.append((np.arange(L),np.full(L,qi),None,1.))
        elif mode in ('uniform_period','uniform_margin'):
            values=np.unique(grid[:,0 if mode=='uniform_period' else 1])
            for value in values:
                qq=np.flatnonzero(grid[:,0 if mode=='uniform_period' else 1]==value)
                i,j,cert=allocate(rn[:,qq],ro[:,qq],ec[:,qq],budget,L); specs.append((i,qq[j],cert,1.))
        else:
            for scale in (.72,.88,1.0):
                i,q,cert=allocate(rn,ro,cc if mode=='continuous_energy' else ec,budget*scale,L,minimax=mode!='mean_risk'); specs.append((i,q,cert,scale))
            if mode=='full':
                for qi in range(len(grid)):
                    # Include the measured low-frequency uniform bank as a candidate,
                    # not an online fallback. It remains one mathematical operator.
                    specs.append((np.arange(L),np.full(L,qi),None,1.))
        seen=set()
        for i,q,cert,scale in specs:
            key=(i.tobytes(),q.tobytes())
            if key in seen: continue
            seen.add(key); md=dict(target_psnr=db,allocation=cert,allocation_mode=mode,energy_scale=scale)
            p=_profile(pool,i,q,grid,md); v=validate(p); md['validation']=v
            summaries.append(dict(target_psnr=db,mode=mode,energy_scale=scale,allocation=cert,validation=v,periods=np.unique(p.delta).tolist()))
            # Clean fidelity first; enforce measured mean RGB energy on development.
            score=(v['clean_ber']>0,v['mean_integer_sse']>budget,max(0.,v['mean_integer_sse']/budget-1),v['clean_ber'],max(v['normal_ber'],v['operational_ber']),v['balanced_ber'],-v['psnr'])
            if best is None or score<best[0]: best=(score,p)
        return best[1]
    main=select(50.2); p48=select(48); p50=select(50)
    variants={k:select(50.2,k).as_dict() for k in ('uniform_bank','uniform_period','uniform_margin','mean_risk','continuous_energy')}
    main.metadata.update(matched_48=p48.as_dict(),matched_50=p50.as_dict(),ablation_profiles=variants,calibration_candidates=summaries,calibration_conditions=[c.id for c in normal+workflows],dev_fit_indices=order[nv:].tolist(),dev_validation_indices=order[:nv].tolist(),development_hosts=len(hosts),fit_hosts=len(fit),validation_hosts=len(val),parameter_grid=grid.tolist(),energy_scope='reference-scaled continuous Fourier cost; measured integer pilot cost proxy; actual full-profile holdout budget audited',coordinate_chart='reference_normalized_fourier_rms',reference_radius=REFERENCE_RADIUS,reference_unit=REFERENCE_UNIT)
    return main
