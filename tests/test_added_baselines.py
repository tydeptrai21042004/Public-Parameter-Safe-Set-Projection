import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image
from watermark_pipeline.revision.recent_baselines import CAMDQIM,HahnDM,hahn_basis,hahn_bits,hahn_targets,canonical_label
from watermark_pipeline.revision.qim import QIM
from watermark_pipeline.revision.runner import methods,access,NEW_BASELINES,BLIND,SIDE,run
from watermark_pipeline.revision.proposal import balanced,uniform_profile
from watermark_pipeline.revision.attacks import normal60,apply_normal
from watermark_pipeline.revision.workflows import operational24,Engine
from watermark_pipeline.revision.data import prepare
ROOT=Path(__file__).resolve().parents[1]
class AddedBaselines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.host=np.array(Image.open(ROOT/'data/host/pepper.bmp').convert('RGB'));cls.wm=balanced(42)
    def test_registry(self):
        self.assertEqual(len(NEW_BASELINES),4); self.assertEqual(len(set(BLIND+SIDE)),len(BLIND+SIDE)); self.assertIn('camd_qim2024',SIDE)
        self.assertTrue(access('camd_qim2024').startswith('semi_blind'))
        self.assertTrue(access('hahn_dm2026').startswith('blind'))
    def test_dc(self):
        for spread in [False,True]:
            m=QIM(spread,24,.75);self.assertAlmostEqual(m.alpha*m.delta,18.)
            y,k=m.embed(self.host,self.wm);self.assertIsNone(k);self.assertLess(np.mean(m.extract(y)!=self.wm),.02)
    def test_hahn(self):
        q=hahn_basis();np.testing.assert_allclose(q@q.T,np.eye(8),atol=1e-8)
        z=np.linspace(-200,200,4001);b=np.arange(len(z))%2;np.testing.assert_array_equal(hahn_bits(hahn_targets(z,b,45),45),b)
        m=HahnDM();y,k=m.embed(self.host,self.wm);self.assertIsNone(k);self.assertLess(np.mean(m.extract(y)!=self.wm),.02)
        np.testing.assert_array_equal(y[...,1:],self.host[...,1:])
    def test_camd(self):
        np.testing.assert_array_equal(canonical_label(np.array([2,0,1,3]*5),np.array([0,1,2,3]*5)),[2,0,1,3])
        m=CAMDQIM();y,k=m.embed(self.host,self.wm);self.assertLess(np.mean(m.extract(y,k)!=self.wm),.02)
        with self.assertRaises(ValueError): m.extract(y)
    def test_attack_suites(self):
        with Engine() as e:
            for mid,m in methods(NEW_BASELINES,None).items():
                y,k=m.embed(self.host,self.wm)
                for c in normal60(): self.assertEqual(m.extract(apply_normal(y,c),k).shape,(64,64),mid+':'+c.id)
                for c in operational24(): self.assertEqual(m.extract(e.apply(y,c)[0],k).shape,(64,64),mid+':'+c.id)
    def test_runner(self):
        with TemporaryDirectory() as d:
            p=Path(d);manifest=prepare(ROOT,p/'data');st=run(ROOT,manifest,uniform_profile(),p/'out',NEW_BASELINES,'normal',max_hosts=1,case_limit=2)
            frame=st.frame();self.assertEqual(len(frame),16);self.assertTrue((frame.status=='complete').all(),frame.to_string());st.db.close()
if __name__=='__main__': unittest.main()
