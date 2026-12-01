"""Finite journey-risk allocation. Certificates apply only to the additive pilot surrogate."""
import numpy as np

def energy_budget(db):
    return 3*512**2*255**2*10**(-float(db)/10)

def allocate(normal, operational, cost, budget, count, minimax=True):
    """One configuration per carrier; exact dual subproblems, feasible primal bounds."""
    n,o,c=map(lambda a:np.asarray(a,dtype=float),(normal,operational,cost))
    if n.shape!=o.shape or n.shape!=c.shape or n.ndim!=2 or count>len(n):
        raise ValueError('Invalid allocation arrays')
    rows=np.arange(len(n)); cheapest=c.argmin(axis=1)
    idx=np.argsort(c[rows,cheapest],kind='stable')[:count]; q=cheapest[idx]
    def obj(i,j):
        a,b=n[i,j].mean(),o[i,j].mean()
        return float(max(a,b) if minimax else (a+b)/2)
    best=(idx,q); upper=obj(idx,q); feasible=float(c[idx,q].sum())<=budget
    lower=-np.inf; scale=max(float(np.median(c)),1e-9)
    for alpha in (np.linspace(0,1,9) if minimax else [.5]):
        r=(alpha*n+(1-alpha)*o)/count
        for lam in np.r_[0.,np.geomspace(1e-5,100,30)/(scale*count)]:
            s=r+lam*c; q0=s.argmin(axis=1); i=np.argsort(s[rows,q0],kind='stable')[:count]; j=q0[i]
            lower=max(lower,float(s[i,j].sum()-lam*budget))
            value=obj(i,j)
            if c[i,j].sum()<=budget+1e-8 and (not feasible or value<upper):
                best=(i,j); upper=value; feasible=True
    i,j=best; order=np.argsort(i); i,j=i[order],j[order]
    return i,j,dict(feasible=bool(feasible),cost=float(c[i,j].sum()),budget=float(budget),upper=upper if feasible else None,lower=min(lower,upper) if feasible else None,gap=max(0.,upper-lower) if feasible else None,scope='additive pilot surrogate; not global RGB optimality')
