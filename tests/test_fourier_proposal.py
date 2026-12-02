import itertools, unittest, tempfile
from pathlib import Path
import numpy as np
from scipy.fft import irfft2
from PIL import Image
from watermark_pipeline.revision.proposal import (Proposal, Profile, balanced, uniform_profile, project, parity, spectrum, integer_realization, ROOT3, calibrate, reference_scale, normalized_coordinates, spectral_energy, _REFERENCE)
from watermark_pipeline.revision.optimization import allocate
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
    def test_allocation_bounds(self):
        rng=np.random.default_rng(1); n=rng.random((5,3)); o=rng.random((5,3)); c=rng.random((5,3)); budget=1.0
        i,q,cert=allocate(n,o,c,budget,2); opt=min(max(n[list(a),list(b)].mean(),o[list(a),list(b)].mean()) for a in itertools.combinations(range(5),2) for b in itertools.product(range(3),repeat=2) if c[list(a),list(b)].sum()<=budget)
        self.assertTrue(cert['feasible']); self.assertLessEqual(cert['lower'],opt+1e-12); self.assertGreaterEqual(cert['upper']+1e-12,opt); self.assertLessEqual(c[i,q].sum(),budget+1e-12)

if __name__=='__main__': unittest.main()
