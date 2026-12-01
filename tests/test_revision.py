import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image
from watermark_pipeline.revision.attacks import normal60,apply_normal
from watermark_pipeline.revision.workflows import operational24,Engine
from watermark_pipeline.revision.proposal import project,Profile,Proposal,uniform_profile,balanced,calibrate
from watermark_pipeline.revision.qim import QIM
from watermark_pipeline.revision.detection import calibrate_threshold,evaluate
from watermark_pipeline.revision.runner import Store

ROOT=Path(__file__).resolve().parents[1]
class RevisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.img=np.array(Image.open(ROOT/'data/host/pepper.bmp').convert('RGB'))
    def test_normal60(self):
        cs=normal60(); self.assertEqual(len(cs),len({c.id for c in cs})); self.assertEqual(len(cs),60)
        for c in cs:
            y=apply_normal(self.img,c); self.assertEqual(y.shape,self.img.shape,c.id)
    def test_operational24(self):
        ws=operational24(); self.assertEqual(len(ws),24)
        with Engine() as e:
            for w in ws:
                y,tr=e.apply(self.img,w); self.assertEqual(len(tr),len(w.steps)); self.assertEqual(tr[-1]['output_resolution'],[y.shape[1],y.shape[0]])
                for a,b in zip(tr,tr[1:]): self.assertEqual(a['output_resolution'],b['input_resolution'])
                for a in tr:
                    if a['operation']=='jpeg_budget': self.assertLessEqual(a['encoded_bytes'],a['byte_budget'])
    def test_projection(self):
        rng=np.random.default_rng(123); z=rng.uniform(0,500,2000); b=rng.integers(0,2,len(z)); d=14.5
        for lo,hi in [(1.,7.),(7.,1.),(6.,6.),(7.25,7.25)]:
            actual=project(z,b,d,lo,hi)
            k=b[:,None]+2*np.arange(25)[None,:]; lower=np.maximum(0,k*d-d/2+lo); upper=k*d+d/2-hi
            candidates=np.clip(z[:,None],lower,upper); distances=np.where(upper>=lower,abs(candidates-z[:,None]),np.inf)
            expected=candidates[np.arange(len(z)),distances.argmin(axis=1)]
            np.testing.assert_allclose(actual,expected)
    def test_embed_bound_and_reload(self):
        wm=balanced(42); p=uniform_profile(); m=Proposal(p); y,target,syn,_=m.embed_details(self.img,wm)
        with TemporaryDirectory() as td:
            file=Path(td)/'p.json';p.save(file);m=Proposal(Profile.load(file)); np.testing.assert_array_equal(m.extract(y),wm)
        for c in normal60()[:3]:
            attacked=apply_normal(y,c); observed=np.mean(m.extract(attacked)!=wm); self.assertLessEqual(observed,m.diagnostic(attacked,target,syn,wm)['ber_bound']+1e-12)
    def test_qim(self):
        for spread in [False,True]:
            m=QIM(spread);wm=balanced(42); marked,k=m.embed(self.img,wm); self.assertLess(np.mean(m.extract(marked)!=wm),.01)
    def test_detection(self):
        self.assertEqual(calibrate_threshold([.4,.5],.01),float('inf')); r=evaluate(np.linspace(.4,.5,200),np.linspace(.4,.5,100),[.7,.8],.01);self.assertTrue(r['target_resolvable']);self.assertEqual(r['tpr'],1)
    def test_resume(self):
        with TemporaryDirectory() as td:
            s=Store(td);s.put({'id':'a','status':'failed'});self.assertFalse(s.has('a'));s.put({'id':'a','status':'complete'});self.assertTrue(s.has('a'));self.assertEqual(len(s.frame()),1)
if __name__=='__main__':unittest.main()
