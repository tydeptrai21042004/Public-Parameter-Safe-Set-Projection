"""Journey-conditioned robust preimages and finite risk/distortion optimization.

Each scenario is an affine transport with a closed residual interval. The
optimized risk is the weighted mass not certified by these intervals, NOT a
universal attack probability. Empirical residual bins are estimated on dev hosts.
"""
from __future__ import annotations
import numpy as np
from numba import njit


@njit(cache=True)
def _risk(u, b, delta, a, c, r, weights, guard):
    risk = 0.0
    for j in range(len(weights)):
        v = a[j]*u+c[j]
        k = b+2.0*np.floor((v/delta-b)/2.0+0.5)
        # Closed preimage; small tolerance compensates endpoint arithmetic.
        if abs(v-k*delta)+r[j] > delta/2-guard+1e-10:
            risk += weights[j]
    return risk


@njit(cache=True)
def _minimize_scalar(z, b, delta, down, up, a, c, r, weights, penalty, guard):
    # The physical magnitude is nonnegative. Every clean parity has a point
    # within delta when the clean interval is symmetric; the bound is widened
    # by down/up only for historical asymmetric configurations.
    low = max(0.0, z-delta)
    high = z+delta
    best = z
    best_risk = 1.0
    best_val = np.inf
    kmin = int(np.ceil((low+up)/delta-0.5-1e-12))
    kmax = int(np.floor((high-down)/delta+0.5+1e-12))
    for k in range(kmin,kmax+1):
        if k%2 != b:
            continue
        left = max(low, (k-0.5)*delta+down)
        right = min(high, (k+0.5)*delta-up)
        if left > right:
            continue
        # Include the quadratic minimizer and both domain boundaries.
        for u in (left, right, min(right,max(left,z))):
            risk = _risk(u,b,delta,a,c,r,weights,guard)
            value = penalty*2*((u-z)/delta)**2+risk
            if value < best_val or (value==best_val and abs(u-z)<abs(best-z)):
                best,best_risk,best_val=u,risk,value
        # Include every endpoint of every nonempty robust preimage intersected
        # with the clean interval. Constant transports have no breakpoints.
        for j in range(len(weights)):
            half=delta/2-guard-r[j]
            if half < 0 or a[j]<=0 or weights[j]<=0:
                continue
            mmin=int(np.ceil((a[j]*left+c[j]-half)/delta-1e-12))
            mmax=int(np.floor((a[j]*right+c[j]+half)/delta+1e-12))
            for m in range(mmin,mmax+1):
                if m%2!=b:
                    continue
                l=max(left,(m*delta-half-c[j])/a[j])
                h=min(right,(m*delta+half-c[j])/a[j])
                if l>h:
                    continue
                for u in (l,h):
                    risk=_risk(u,b,delta,a,c,r,weights,guard)
                    value=penalty*2*((u-z)/delta)**2+risk
                    if value<best_val or (value==best_val and abs(u-z)<abs(best-z)):
                        best,best_risk,best_val=u,risk,value
    return best,best_risk,best_val


@njit(cache=True)
def _batch(z,bits,delta,down,up,a,c,r,weights,penalty,guard):
    target=np.empty(len(z)); risk=np.empty(len(z)); objective=np.empty(len(z))
    for j in range(len(z)):
        target[j],risk[j],objective[j]=_minimize_scalar(z[j],bits[j],delta,down[j],up[j],a[j],c[j],r[j],weights,penalty,guard)
    return target,risk,objective


def optimize(z,bits,delta,down,up,transport,penalty=None):
    z=np.asarray(z,float); bits=np.asarray(bits,np.int64)
    a,c,r=(np.asarray(transport[k],float) for k in ('a','c','r'))
    weights=np.asarray(transport['weights'],float)
    if a.shape!=c.shape or a.shape!=r.shape or a.shape!=(len(z),len(weights)):
        raise ValueError('Transport dimensions do not match carrier profile')
    if not np.isfinite(a+c+r).all() or np.any(a<0) or np.any(r<0) or np.any(weights<0) or not np.isclose(weights.sum(),1):
        raise ValueError('Invalid transport distribution')
    penalty=float(transport['penalty'] if penalty is None else penalty)
    if penalty<=0: raise ValueError('Positive distortion penalty required')
    result=_batch(z,bits,float(delta),np.broadcast_to(np.asarray(down,float),z.shape).copy(),np.broadcast_to(np.asarray(up,float),z.shape).copy(),a,c,r,weights,penalty,float(transport['guard']))
    if not np.isfinite(result[2]).all(): raise ValueError('Empty clean admissible set')
    return result


def fit_transport(target, observed, weights, delta, bins=3, additive=False):
    """Fit nonnegative scalar affine models using actual embedded pilots.

    target: (host, carrier); observed: (host, condition, carrier). Empirical
    residual quantile bins cover the fitted sample, not unseen distributions.
    Ridge shrinkage toward identity avoids ill-conditioned constant predictors.
    """
    x=np.asarray(target,float)[:,None,:]; y=np.asarray(observed,float)
    xm=x.mean(0); ym=y.mean(0); xc=x-xm
    var=np.mean(xc**2,axis=0); cov=np.mean(xc*(y-ym),axis=0)
    ridge=(0.1*delta)**2
    a=np.ones_like(ym) if additive else np.clip((cov+ridge)/(var+ridge),0,2)
    c=ym-a*xm; residual=y-(a*x+c)
    q=np.quantile(residual,np.linspace(0,1,bins+1),axis=0)
    centers=(q[:-1]+q[1:])/2; radii=(q[1:]-q[:-1])/2
    # Flatten condition then bin; array shape carrier x scenarios.
    n=y.shape[-1]
    aa=np.repeat(a[:,:,None],bins,axis=2).transpose(1,0,2).reshape(n,-1)
    cc=(c[None]+centers).transpose(2,1,0).reshape(n,-1)
    rr=radii.transpose(2,1,0).reshape(n,-1)
    w=np.repeat(np.asarray(weights,float)/bins,bins)
    return dict(a=aa,c=cc,r=rr,weights=w,guard=0.05,penalty=0.1), dict(
        affine_rmse=float(np.sqrt(np.mean(residual**2))),
        additive_rmse=float(np.sqrt(np.mean((y-x-np.mean(y-x,axis=0))**2))))


def subset(transport, indices):
    return {**transport,**{k:np.asarray(transport[k])[indices] for k in ('a','c','r')}}


def json_transport(transport):
    return {k:(v.tolist() if k=='weights' else np.round(v,6).tolist()) if isinstance(v,np.ndarray) else v for k,v in transport.items()}


def allocate(risk,cost,budget,count):
    """Feasible Lagrangian allocation and rigorous lower bound (finite surrogate).

    If the cheapest bank itself exceeds the budget, report infeasibility instead
    of calling a nonfeasible solution optimal. No global RGB optimality claim.
    """
    risk=np.asarray(risk,float); cost=np.asarray(cost,float)
    cheapest=np.argsort(cost,kind='stable')[:count]
    if cost[cheapest].sum()>budget+1e-8:
        return cheapest,dict(feasible=False,cost=float(cost[cheapest].sum()),budget=float(budget),upper=None,lower=None,gap=None)
    best=cheapest; lower=-np.inf
    scale=max(float(np.median(cost)),1e-9)
    for mu in np.r_[0.,np.geomspace(1e-5,1e3,36)/scale]:
        s=risk+mu*cost; idx=np.argsort(s,kind='stable')[:count]
        lower=max(lower,float(s[idx].sum()-mu*budget))
        if cost[idx].sum()<=budget+1e-8 and risk[idx].sum()<risk[best].sum(): best=idx
    upper=float(risk[best].sum()); lower=min(lower,upper)
    return best,dict(feasible=True,cost=float(cost[best].sum()),budget=float(budget),upper=upper,lower=lower,gap=upper-lower)


def continuous_budget(psnr_db):
    return 3*512*512*255**2*10**(-float(psnr_db)/10)


def feasible_maps(maps, indices, target_complex, iterations=20):
    """Alternating orthogonal projections onto a spectral affine subspace and
    the RGB cell-sum box. Each iteration is deterministic and attack agnostic.
    The final box projection is continuously feasible; convergence to exact
    selected targets requires a nonempty intersection. Integer synthesis and
    actual residuals still have to be checked.
    """
    from watermark_pipeline.proposal import msscp_lpfc as core
    _,_,counts=core._geometry(512,512)
    upper=255*np.sqrt(counts)[:,None]
    ix=tuple(np.asarray(indices).T); v=maps.copy()
    for _ in range(iterations):
        s=np.fft.rfft2(v,axes=(-2,-1),norm='ortho'); s[ix]=target_complex
        v=np.fft.irfft2(s,s=maps.shape[-2:],axes=(-2,-1),norm='ortho')
        rgb=v.reshape(3,-1).T@core.COLOR_BASIS
        v=(np.clip(rgb,0,upper)@core.COLOR_BASIS.T).T.reshape(maps.shape)
    return v
