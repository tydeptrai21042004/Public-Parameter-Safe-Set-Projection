"""Mathematical and integration regression tests for the single proposal."""
import unittest
import numpy as np
from scipy.optimize import minimize
from watermark_pipeline.revision.optimization import optimal_log_margins, integrated_vulnerability, optimal_margin
from watermark_pipeline.revision.proposal import Profile, Proposal, uniform_profile, InfeasibleEmbedding, parity, project
from watermark_pipeline.revision.runner import profile_identity, ablations, methods
from watermark_pipeline.revision.fast_runtime import FAST_METHODS

class GOSPTests(unittest.TestCase):
    def test_boundary_cases(self):
        t=np.array([-2.,1.,4.]); w=np.array([2.,1.,3.]); cap=4.
        floor=1e-8; base=np.maximum(t,floor)
        m,ok=optimal_log_margins(t,w,0,cap); self.assertFalse(ok)
        np.testing.assert_array_equal(m,base)
        m,ok=optimal_log_margins(t,w,float(np.dot(w,(base-t)**2)),cap)
        self.assertTrue(ok); np.testing.assert_array_equal(m,base)
        m,ok=optimal_log_margins(t,w,1000,cap); self.assertTrue(ok); np.testing.assert_array_equal(m,[4,4,4])
        with self.assertRaises(ValueError): optimal_log_margins(t,[0,1,1],10,cap)
    def test_independent_optimizer_and_kkt(self):
        rng=np.random.default_rng(341); successes=0
        for _ in range(40):
            cap=8.; t=rng.uniform(-cap,cap,12); w=rng.uniform(.2,4,len(t)); lower=np.maximum(t,1e-8)
            def E(m): return float(np.dot(w,(m-t)**2))
            budget=E(lower)+rng.uniform(.1,.9)*(E(np.full_like(t,cap))-E(lower))
            m,ok=optimal_log_margins(t,w,budget,cap); self.assertTrue(ok)
            self.assertLessEqual(E(m),budget+1e-9); self.assertAlmostEqual(E(m),budget,places=8)
            inner=(m>lower+1e-7)&(m<cap-1e-7); eta=w*m*(m-t)
            if inner.any():
                dual=float(np.mean(eta[inner])); np.testing.assert_allclose(eta[inner],dual,rtol=1e-9,atol=1e-9)
                self.assertTrue(np.all(eta[m>=cap-1e-7]<=dual+1e-7))
            g,ok=optimal_margin(t,w,budget,cap); self.assertTrue(ok)
            control=np.maximum(t,g)
            self.assertLessEqual(integrated_vulnerability(m,cap),integrated_vulnerability(control,cap)+1e-9)
            # Start independently at a strictly feasible point (not analytical optimum).
            start=lower+.1*(cap-lower)
            while E(start)>budget: start=(start+lower)/2
            res=minimize(lambda x:-np.log(x/cap).sum(),start,jac=lambda x:-1/x,bounds=list(zip(lower,np.full_like(t,cap))),constraints=[{'type':'ineq','fun':lambda x:budget-E(x),'jac':lambda x:-2*w*(x-t)}],method='SLSQP',options={'ftol':1e-10,'maxiter':400})
            if res.success:
                successes+=1; self.assertAlmostEqual(integrated_vulnerability(res.x,cap),integrated_vulnerability(m,cap),places=7)
        self.assertGreaterEqual(successes,30)
        print(f'Independent SLSQP successes: {successes}/40')
    def test_integral_and_bound(self):
        rng=np.random.default_rng(14); cap=9.; m=rng.uniform(.01,cap,4096)
        knots=np.r_[.001,np.sort(m),cap]
        integral=np.dot(np.arange(len(m)+1)/len(m),np.diff(np.log(knots)))
        self.assertAlmostEqual(integral,integrated_vulnerability(m,cap),places=13)
        for _ in range(20):
            e=rng.normal(0,rng.uniform(.1,12),len(m)); r=cap/2
            bound=np.mean(abs(e)>=r)+integral/np.log(cap/r)
            self.assertLessEqual(np.mean(abs(e)>=m),bound+1e-12)
    def test_profile_identity_and_registry(self):
        p=uniform_profile(18); md={'objective':'geometric_mean','budget_fraction':.7,'target_psnr':50.2}
        g=Profile(p.indices,p.delta,p.down,p.up,md)
        a=Profile(p.indices,p.delta,p.down,p.up,{**md,'objective':'max_min'})
        self.assertNotEqual(profile_identity(g),profile_identity(a))
        with self.assertRaisesRegex(ValueError,'Legacy profile'): Profile(p.indices,p.delta,p.down,p.up,{'budget_optimal':True})
        self.assertEqual(len(FAST_METHODS),9)
        self.assertEqual(sum(isinstance(x,Proposal) for x in methods(FAST_METHODS,g).values()),1)
        g.metadata['ablation_profiles']={'global_geometric':g.as_dict() | {'metadata':dict(md)},'band_fixed':p.as_dict(),'band_max_min':a.as_dict()}
        self.assertEqual(set(ablations(g)),{'proposal_msscp','A01_global_geometric','A02_band_fixed','A03_band_max_min'})
    def test_nonnegative_projection_frontier(self):
        rng=np.random.default_rng(4); z=rng.uniform(0,100,4096); z[:4]=[0.,.01,9.,18.]; b=rng.integers(0,2,len(z)); d=18.; k=b+2*np.maximum(0,np.floor((z/d-b)/2+.5).astype(int)); t=d/2-abs(z-k*d); w=rng.uniform(.3,4,len(z)); lo=np.maximum(t,1e-8); budget=float(np.dot(w,(lo-t)**2)+20000)
        m,ok=optimal_log_margins(t,w,budget,d/2); self.assertTrue(ok)
        y=project(z,b,d,m,m); np.testing.assert_array_equal(parity(y,d),b)
        np.testing.assert_allclose(w*(y-z)**2,w*(m-t)**2,atol=1e-10,rtol=1e-10)
        p=uniform_profile(d); p=Profile(p.indices,d,d/4,d/4,{'objective':'geometric_mean','target_psnr':150,'budget_fraction':.7})
        with self.assertRaises(InfeasibleEmbedding): Proposal(p).targets(z,b,np.ones_like(z))
