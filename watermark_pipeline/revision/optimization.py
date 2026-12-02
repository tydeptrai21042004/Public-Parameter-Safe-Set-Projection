"""Exact weighted, piecewise-quadratic continuous margin frontier."""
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
