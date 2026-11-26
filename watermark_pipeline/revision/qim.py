"""Chen & Wornell (2001) DM, STDM and distortion-compensated mechanism-matched DCT adaptations.
One raw bit per 8x8 luminance block; fixed public dither and spreading vector.
Not a reproduction of a particular published image benchmark.
"""
import numpy as np
from scipy.fft import dctn,idctn
from .attacks import normalize

class QIM:
    is_blind=True
    def __init__(self,spread=False,delta=18.,alpha=1.):
        self.spread=spread; self.delta=float(delta); self.method_id='stdm_qim' if spread else 'dm_qim'; self.name='STDM-QIM' if spread else 'DM-QIM'
        self.alpha=float(alpha)
        if not (0.5 < self.alpha <= 1) or not np.isfinite(self.delta) or self.delta <= 0: raise ValueError("Require delta > 0 and 0.5 < alpha <= 1")
        if self.alpha != 1:
            self.method_id="dc_stdm" if spread else "dc_dm"; self.name="DC-STDM" if spread else "DC-DM"
        rng=np.random.default_rng(1701); self.dither=rng.uniform(-self.delta,self.delta,4096)
        self.positions=[(1,2),(2,1),(2,2),(1,3),(3,1),(2,3)] if spread else [(2,2)]
        self.v=np.ones(len(self.positions))/np.sqrt(len(self.positions))
    def _analysis(self,image):
        x=normalize(image).astype(float); y=x@np.array([.299,.587,.114]); block=y.reshape(64,8,64,8).transpose(0,2,1,3).reshape(-1,8,8)
        s=dctn(block,axes=(-2,-1),norm='ortho'); coeff=np.stack([s[:,i,j] for i,j in self.positions],axis=1)
        return x,y,s,coeff@self.v
    def embed(self,host,wm):
        x,y,s,z=self._analysis(host); b=(wm.ravel()>0).astype(float)
        target=self.dither+self.delta*(b+2*np.rint(((z-self.dither)/self.delta-b)/2)); change=self.alpha*(target-z)[:,None]*self.v
        for k,(i,j) in enumerate(self.positions): s[:,i,j]+=change[:,k]
        out=idctn(s,axes=(-2,-1),norm='ortho').reshape(64,64,8,8).transpose(0,2,1,3).reshape(512,512)
        return np.clip(np.rint(x+(out-y)[...,None]),0,255).astype(np.uint8),None
    def extract(self,image,key=None,*,host_rgb=None):
        _,_,_,z=self._analysis(image); return ((np.rint((z-self.dither)/self.delta).astype(int)&1).reshape(64,64)*255).astype(np.uint8)
