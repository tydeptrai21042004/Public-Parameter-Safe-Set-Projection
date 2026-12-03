"""Exact continuous margin allocation; max-min retained only for ablation."""
import numpy as np

def energy_budget(db):
    return 3*512**2*255**2*10**(-float(db)/10)

def optimal_margin(t,w,budget,cap):
    """Largest positive guard under sum w*(gamma-t)_+^2 <= budget.

    Returns (margin, feasible). If the minimum positive guard is infeasible,
    returns that guard with False; caller must audit the violation. The tiny
    guard is a numerical boundary convention, not a hard-RGB guarantee.
    """
    t=np.asarray(t,float); w=np.asarray(w,float); floor=min(1e-8,cap)
    if t.ndim!=1 or w.shape!=t.shape or np.any(w<=0) or not np.isfinite(t+w).all() or not np.isfinite(budget) or budget<0 or not np.isfinite(cap) or cap<=0: raise ValueError('Invalid frontier inputs')
    def en(g): return float(np.dot(w,np.maximum(g-t,0)**2))
    if en(floor)>budget: return floor,False
    if en(cap)<=budget: return float(cap),True
    j=np.argsort(t); ts=t[j]; ws=w[j]; W=np.cumsum(ws); S=np.cumsum(ws*ts); Q=np.cumsum(ws*ts*ts)
    # Evaluate each active interval at its upper endpoint (including cap).
    upper=np.minimum(np.r_[ts[1:],cap],cap)
    cost=W*upper**2-2*S*upper+Q
    valid=(upper>=floor)&(ts<cap)&(cost>=budget)
    ii=np.flatnonzero(valid)
    i=int(ii[0]) if len(ii) else int(np.searchsorted(ts,cap,side='left')-1)
    g=(S[i]+np.sqrt(max(0.,S[i]**2+W[i]*(budget-Q[i]))))/W[i]
    g=float(np.clip(g,max(floor,ts[i]),upper[i]))
    return g,True


def optimal_log_margins(t,w,budget,cap,floor=1e-8):
    """Unique geometric-mean optimum, using monotone dual bisection.

    Return (margins, feasible). The floor is a numerical guard, not an
    attack-specific parameter. Infeasible requests return the minimum-cost
    margin vector and False; the embedder must not accept that result.
    """
    t=np.asarray(t,dtype=float); w=np.asarray(w,dtype=float)
    if (t.ndim!=1 or not t.size or w.shape!=t.shape or
        not np.isfinite(t).all() or not np.isfinite(w).all() or np.any(w<=0) or
        not np.isfinite(budget) or budget<0 or not np.isfinite(cap) or
        not np.isfinite(floor) or not 0<floor<=cap or np.any(t>cap)):
        raise ValueError('Invalid geometric-mean frontier inputs')
    lower=np.maximum(t,floor)
    def cost(m): return float(np.dot(w,(m-t)**2))
    if cost(lower)>budget: return lower,False
    upper=np.full_like(t,cap)
    if cost(upper)<=budget: return upper,True
    if cost(lower)==budget: return lower,True
    # At eta >= max_i w_i*cap*(cap-t_i), every coordinate saturates.
    lo=0.; hi=float(np.max(w*cap*(cap-t)))
    def allocate(eta):
        q=eta/w
        disc=np.hypot(t,2*np.sqrt(q))
        # Rationalized positive root avoids cancellation for negative t.
        root=(t+disc)/2
        neg=t<0
        root[neg]=2*q[neg]/(disc[neg]-t[neg])
        return np.clip(root,lower,cap)
    best=lower
    for _ in range(60):
        mid=lo+(hi-lo)/2
        if mid==lo or mid==hi: break
        m=allocate(mid)
        if cost(m)<=budget: lo=mid; best=m
        else: hi=mid
    return best,True


def integrated_vulnerability(margins,cap):
    """Integral of the margin CDF against dr/r, for positive margins <= cap."""
    m=np.asarray(margins,float)
    if not m.size or not np.isfinite(m).all() or np.any(m<=0) or np.any(m>cap+1e-10):
        raise ValueError('Invalid decoding margins')
    return float(np.mean(np.log(cap/np.minimum(m,cap))))
