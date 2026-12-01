import itertools, json, tempfile, unittest, zipfile
from pathlib import Path
import numpy as np
from watermark_pipeline.revision.optimization import optimize, allocate, feasible_maps, fit_transport, _risk
from watermark_pipeline.revision.proposal import Proposal, Profile, legacy_profile, balanced, spectrum
from watermark_pipeline.proposal import msscp_lpfc as core
from watermark_pipeline.revision.data import host_image
from watermark_pipeline.revision.compact import package_results
from watermark_pipeline.canonical.coset import extract_bits

ROOT=Path(__file__).resolve().parents[1]
class V27Tests(unittest.TestCase):
    def test_exact_against_dense_reference(self):
        rng=np.random.default_rng(27)
        for _ in range(30):
            z=rng.uniform(0,100,1); b=rng.integers(0,2,1); d=14.5; g=4.
            a=rng.uniform(0,2,(1,5)); c=rng.uniform(-5,5,(1,5)); r=rng.uniform(0,6,(1,5)); w=np.ones(5)/5
            tr=dict(a=a,c=c,r=r,weights=w,penalty=.1,guard=.05)
            u,_,obj=optimize(z,b,d,g,g,tr)
            self.assertEqual(extract_bits(u,delta=d)[0],b[0])
            grid=np.linspace(max(0,z[0]-d),z[0]+d,20001)
            k=b[0]+2*np.rint((grid/d-b[0])/2); grid=grid[np.abs(grid-k*d)<=d/2-g]
            v=grid[:,None]*a+c; k=b[0]+2*np.rint((v/d-b[0])/2)
            vals=.2*((grid-z[0])/d)**2+((np.abs(v-k*d)+r>d/2-.05)@w)
            self.assertLessEqual(obj[0],vals.min()+1e-8)
    def test_interval_certificate(self):
        tr=dict(a=np.array([[1.2,.8]]),c=np.array([[.5,-.4]]),r=np.array([[.2,.3]]),weights=np.array([.5,.5]),penalty=.01,guard=.05)
        u,risk,_=optimize([11.],[1],10.,3.,3.,tr)
        certified=0
        for a,c,r,w in zip(tr['a'][0],tr['c'][0],tr['r'][0],tr['weights']):
            v=a*u[0]+c; k=1+2*np.rint((v/10-1)/2)
            if abs(v-k*10)+r<=4.95+1e-10:
                self.assertTrue(np.all(extract_bits(v+np.linspace(-r,r,200),delta=10)==1)); certified+=w
        self.assertAlmostEqual(risk[0],1-certified)
    def test_allocation_certificate(self):
        r=np.array([.1,.2,.3,.7,.6]); c=np.array([5.,3.,2.,1.,1.]); idx,cert=allocate(r,c,5,2)
        exact=min(sum(r[list(i)]) for i in itertools.combinations(range(5),2) if sum(c[list(i)])<=5)
        self.assertTrue(cert['feasible']); self.assertLessEqual(cert['lower'],exact+1e-10); self.assertGreaterEqual(cert['upper']+1e-10,exact)
        self.assertFalse(allocate(r,c,.5,2)[1]['feasible'])
    def test_fit_transport_and_box_projection(self):
        rng=np.random.default_rng(4); x=rng.uniform(0,50,(20,3)); y=np.stack([x*.8+2,x*1.1+1],axis=1)
        tr,metrics=fit_transport(x,y,[.5,.5],14.5)
        self.assertLess(metrics['affine_rmse'],metrics['additive_rmse']); self.assertEqual(tr['a'].shape,(3,6))
        host=host_image(ROOT/'data/host/tiffany.bmp'); p=legacy_profile(); sp=spectrum(host); maps=core._analyze(host); ix=tuple(p.indices.T)
        v=feasible_maps(maps,p.indices,sp[ix]*1.1,iterations=8)
        rgb=v.reshape(3,-1).T@core.COLOR_BASIS; counts=core._geometry(512,512)[2]
        self.assertGreaterEqual(rgb.min(),-1e-9); self.assertLessEqual((rgb-255*np.sqrt(counts)[:,None]).max(),1e-9)
    def test_active_embed_and_reload(self):
        p=legacy_profile(); n=len(p.indices); p.metadata['transport']=dict(a=np.ones((n,1)).tolist(),c=np.zeros((n,1)).tolist(),r=np.zeros((n,1)).tolist(),weights=[1.],penalty=.1,guard=.05)
        host=host_image(ROOT/'data/host/pepper.bmp'); wm=balanced(42); m=Proposal(p); y,t,s,_=m.embed_details(host,wm)
        self.assertLessEqual(np.mean(m.extract(y)!=wm),m.diagnostic(y,t,s,wm)['ber_bound']+1e-12)
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'p.json'; p.save(path); q=Proposal(Profile.load(path)); np.testing.assert_array_equal(q.extract(y),m.extract(y))
    def test_compact_archive(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'r';p.mkdir(); (p/'cases.sqlite').write_bytes(b'private cache'); (p/'all_cases.csv').write_text('id,ber,prediction,trace\na,0,abcd,abc\n'); (p/'summary.csv').write_text('ber\n0\n'); (p/'normal_results.csv').write_text('duplicate')
            f,omitted=package_results(p); self.assertFalse(omitted)
            with zipfile.ZipFile(f) as z:
                self.assertNotIn('r/cases.sqlite',z.namelist());self.assertNotIn('r/normal_results.csv',z.namelist()); self.assertEqual(z.read('r/all_cases.csv').decode().splitlines()[0],'id,ber')
if __name__=='__main__': unittest.main()
