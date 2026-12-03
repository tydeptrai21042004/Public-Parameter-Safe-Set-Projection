import itertools, unittest, tempfile
from pathlib import Path
import numpy as np
from scipy.fft import irfft2
from PIL import Image
from watermark_pipeline.revision.proposal import (Proposal, Profile, balanced, uniform_profile, project, parity, spectrum, integer_realization, ROOT3, calibrate, reference_scale, normalized_coordinates, spectral_energy, _REFERENCE)
from watermark_pipeline.revision.optimization import optimal_margin, energy_budget
from watermark_pipeline.revision.proposal import _CARRIERS, _REFS, _REF_GROUP, _EDGES, _radius, fit_units, scales, _integer_realization_reference
from watermark_pipeline.revision.attacks import normal60, apply_normal
from watermark_pipeline.revision.workflows import Engine
ROOT=Path(__file__).resolve().parents[1]

class FourierTests(unittest.TestCase):
    def test_heterogeneous_projection(self):
        rng=np.random.default_rng(42); z=rng.uniform(0,500,10000); b=rng.integers(0,2,len(z)); d=rng.uniform(8,26,len(z)); g=d*rng.uniform(.05,.5,len(z))
        u=project(z,b,d,g,g); np.testing.assert_array_equal(parity(u,d),b)
        k=b[:,None]+2*np.arange(40)[None,:]; lo=np.maximum(0,(k-.5)*d[:,None]+g[:,None]); hi=(k+.5)*d[:,None]-g[:,None]
        cand=np.clip(z[:,None],lo,hi); dist=np.where(hi>=lo,abs(cand-z[:,None]),np.inf)
        np.testing.assert_allclose(abs(u-z),dist.min(axis=1),atol=1e-10)
        np.testing.assert_array_equal(parity(u+.999*g*rng.uniform(-1,1,len(z)),d),b)
    def test_integer_realization(self):
        # Exhaustively verify bounded per-pixel sum allocation, including clipping.
        rng=np.random.default_rng(6)
        for sign in [-1,1]:
            for caps in itertools.product(range(4),repeat=3):
                x=np.array(caps if sign<0 else [255-c for c in caps],dtype=np.uint8).reshape(1,1,3)
                for s in range(12):
                    y,_=integer_realization(x,np.array([[sign*s/ROOT3]])); diff=y.astype(int)-x.astype(int)
                    feasible=[sum(t*t for t in a) for a in itertools.product(*(range(c+1) for c in caps)) if sum(a)==min(s,sum(caps))]
                    self.assertEqual(int(diff.sum()),sign*min(s,sum(caps))); self.assertEqual(int((diff**2).sum()),min(feasible))
    def test_energy_and_clean_roundtrip(self):
        x=np.array(Image.open(ROOT/'data/host/pepper.bmp').convert('RGB')); p=uniform_profile(); m=Proposal(p); w=balanced(42)
        s=spectrum(x); ix=tuple(p.indices.T); z=abs(s[ix]); a=reference_scale(s); t=m.targets(z/a,w.ravel()>0); ds=np.zeros_like(s); ds[ix]=(a*t-z)*np.divide(s[ix],z,out=np.ones_like(s[ix]),where=z>0)
        v=irfft2(ds,s=(512,512),norm='ortho'); self.assertAlmostEqual(float((v*v).sum()),spectral_energy(s,p.indices,t),places=7)
        y,t,e,_=m.embed_details(x,w); np.testing.assert_array_equal(m.extract(y),w)
        for c in normal60()[:3]:
            a=apply_normal(y,c); pred,diag=m.extract_diagnostic(a,t,e); self.assertLessEqual(np.mean(pred!=w),diag['ber_bound']+1e-12)
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/'p.json'; p.save(f); np.testing.assert_array_equal(Proposal(Profile.load(f)).extract(y),w)
    def test_reference_chart_invariance(self):
        rng=np.random.default_rng(8); x=rng.integers(5,110,(512,512,3),dtype=np.uint8)
        p=uniform_profile(); s=spectrum(x); t=spectrum((2*x+10).astype(np.uint8))
        self.assertFalse(np.any(_REFERENCE[tuple(p.indices.T)]))
        np.testing.assert_allclose(normalized_coordinates(s,p.indices),normalized_coordinates(t,p.indices),rtol=1e-11,atol=1e-10)
        self.assertAlmostEqual(reference_scale(t),2*reference_scale(s),places=12)
        bad=p.indices.copy(); bad[0]=np.argwhere(_REFERENCE)[0]
        with self.assertRaisesRegex(ValueError,'overlaps public reference'):
            Profile(bad,p.delta,p.down,p.up,{})
    def test_weighted_frontier(self):
        rng=np.random.default_rng(1)
        for _ in range(1000):
            t=rng.uniform(-12,12,25); w=rng.uniform(.001,20,25); cap=8.
            def en(g): return np.dot(w,np.maximum(g-t,0)**2)
            budget=rng.uniform(0,en(cap)*1.2)
            g,feasible=optimal_margin(t,w,budget,cap)
            if not feasible:
                self.assertGreater(en(1e-8),budget); continue
            self.assertLessEqual(en(g),budget+1e-7)
            lo,hi=1e-8,cap
            for i in range(55):
                mid=(lo+hi)/2
                if en(mid)<=budget: lo=mid
                else: hi=mid
            self.assertAlmostEqual(g,lo,places=8)
    def test_bandwise_invariance_and_budget(self):
        fit=[np.array(Image.open(ROOT/f'data/host/{n}.bmp').convert('RGB')) for n in ['airplane','house','pepper']]
        p=Profile(_CARRIERS,17.55078125,17.55078125/4,17.55078125/4,dict(chart='bandwise',band_units=fit_units(fit),objective='geometric_mean',budget_fraction=.7,target_psnr=50.2))
        m=Proposal(p); x=fit[2]; s=spectrum(x); v=s.copy(); gain=np.linspace(.2,2.,8); ix=tuple(p.indices.T)
        v[ix]*=gain[np.searchsorted(_EDGES,_radius(p.indices))]; v[tuple(_REFS.T)]*=gain[_REF_GROUP]
        np.testing.assert_allclose(abs(s[ix])/scales(s,p),abs(v[ix])/scales(v,p),rtol=1e-12,atol=1e-10)
        wm=balanced(44); y,t,clipped,e=m._embed(x,wm)
        self.assertLessEqual(e,.7*energy_budget(50.2)+1e-6)
        self.assertLessEqual(np.sum((x.astype(float)-y)**2),energy_budget(50.2))
        np.testing.assert_array_equal(m.extract(y),wm)
        marked,target,syn,_=m.embed_details(x,wm); np.testing.assert_array_equal(y,marked)
        for c in normal60()[:3]:
            pred,diag=m.extract_diagnostic(apply_normal(y,c),target,syn)
            self.assertLessEqual(np.mean(pred!=wm),diag['ber_bound']+1e-12)
    def test_fused_synthesis_equality(self):
        rng=np.random.default_rng(42); x=rng.integers(0,256,(128,128,3),dtype=np.uint8); v=rng.normal(0,150,(128,128))
        a,b=_integer_realization_reference(x,v); c,d=integer_realization(x,v)
        np.testing.assert_array_equal(a,c); self.assertEqual(b,d)

if __name__=='__main__': unittest.main()
