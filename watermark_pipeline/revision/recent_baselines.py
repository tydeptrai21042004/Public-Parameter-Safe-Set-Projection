"""Independent paper-guided implementations; see BASELINE_ADDITIONS.md.
CAMD-QIM: Mao et al., IEEE TIFS (2024), doi:10.1109/TIFS.2023.3342612.
Hahn-DM: Elbatawy et al., Sci Rep (2026), doi:10.1038/s41598-026-42088-9.
"""
import numpy as np
from scipy.fft import idctn
from scipy.optimize import linear_sum_assignment
from scipy.special import poch, gammaln
from math import factorial
from .qim import QIM
from .attacks import normalize


def canonical_label(neighbor, message, alphabet=4):
    """Paper equations (14)-(16), maximum-weight coset assignment."""
    weights = np.zeros((alphabet, alphabet), dtype=np.int64)
    np.add.at(weights, (neighbor, message), 1)
    coset, label = linear_sum_assignment(-weights)
    mapping = np.empty(alphabet, dtype=np.uint8)
    mapping[label] = coset
    return mapping


class CAMDQIM(QIM):
    """D2 / 2D2 lattice CAMD-QIM; two bits per selected DCT block.
    Global content-dependent label map is necessary at the receiver.
    """
    is_blind = False
    method_id = 'camd_qim2024'
    def __init__(self, delta=18., epsilon=4.):
        super().__init__(spread=False, delta=delta)
        self.method_id = 'camd_qim2024'; self.name = 'CAMD-QIM (D2 adaptation)'
        self.epsilon = float(epsilon)
        if not 0 < self.epsilon < self.delta / 2:
            raise ValueError('epsilon must be inside half a fine lattice cell')
        # D2 has an orthogonal basis (1,1), (1,-1); use the scaled
        # orthonormal coordinates for exact nearest-lattice quantization.
        self.rotation=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2.)
        i,j=np.indices((64,64)); self.blocks=np.flatnonzero(((i+j)%2).ravel()==0)
        self.positions=[(1,2),(2,1)]
        self.v=np.ones(2)/np.sqrt(2.)

    def _vectors(self,image):
        x,y,s,_=self._analysis(image)
        z=np.stack([s[self.blocks,i,j] for i,j in self.positions],axis=1)@self.rotation
        return x,y,s,z

    def _cosets(self,z):
        p=np.rint(z/self.delta).astype(int)&1
        return 2*p[:,0]+p[:,1]

    def embed(self, host, wm):
        x,y,s,z = self._vectors(host)
        b = (np.asarray(wm).ravel()>0).astype(np.uint8)
        if b.size != 4096: raise ValueError('Expected 4096 bits')
        symbols=2*b[::2]+b[1::2]
        neighbor=self._cosets(z)
        mapping=canonical_label(neighbor,symbols)
        target_symbol=mapping[symbols]
        parity=np.stack([target_symbol//2,target_symbol%2],axis=1).astype(float)
        center=self.delta*(parity+2*np.rint((z/self.delta-parity)/2))
        # Eq. (22): unchanged if in the desired Voronoi region;
        # otherwise radial motion to packing radius minus epsilon.
        p=z-center; norm=np.linalg.norm(p,axis=1,keepdims=True)
        radial=center+p/np.maximum(norm,1e-12)*(self.delta/2-self.epsilon)
        target=np.where((neighbor==target_symbol)[:,None],z,radial)
        change=(target-z)@self.rotation.T
        for k,(i,j) in enumerate(self.positions): s[self.blocks,i,j]+=change[:,k]
        out=idctn(s,axes=(-2,-1),norm='ortho').reshape(64,64,8,8).transpose(0,2,1,3).reshape(512,512)
        return np.clip(np.rint(x+(out-y)[...,None]),0,255).astype(np.uint8), {'coset_for_symbol':mapping.tolist()}

    def extract(self,image,key=None,*,host_rgb=None):
        if key is None: raise ValueError('CAMD-QIM requires the embedding-derived coset map')
        mapping=np.asarray(key['coset_for_symbol'],dtype=int)
        if mapping.shape!=(4,) or sorted(mapping.tolist())!=list(range(4)): raise ValueError('Invalid coset map')
        _,_,_,z=self._vectors(image)
        symbols=np.argsort(mapping)[self._cosets(z)]
        return (np.stack([symbols//2,symbols%2],axis=1).reshape(64,64)*255).astype(np.uint8)


def hahn_basis(n=8, alpha=2., beta=2.):
    """Normalized Hahn polynomials from the terminating 3F2 (paper Eq. 5-9).
    Zero-based degree and nodes 0..n-1. Weight is the standard discrete
    Hahn weight (including the (x+1) factor in its ratio). Small n only.
    """
    if n < 2 or alpha <= -1 or beta <= -1: raise ValueError('Invalid Hahn parameters')
    x = np.arange(n,dtype=float)
    logw = gammaln(beta+x+1)-gammaln(x+1)+gammaln(alpha+n-x)-gammaln(n-x)
    w = np.exp(logw-logw.max())
    rows=[]
    for degree in range(n):
        poly=np.ones(n)
        for k in range(1,degree+1):
            poly += poch(-degree,k)*poch(-x,k)*poch(degree+1+alpha+beta,k)/(poch(beta+1,k)*poch(1-n,k)*factorial(k))
        v=poly*np.sqrt(w)
        rows.append(v/np.linalg.norm(v))
    basis=np.asarray(rows)
    if not np.allclose(basis@basis.T,np.eye(n),atol=1e-8): raise ArithmeticError('Hahn orthogonality check failed')
    return basis


def hahn_bits(coordinate, delta):
    # Signed residual: the absolute value printed in Eq. (25) is
    # inconsistent with negative Eq. (24) targets. See disclosure.
    z=np.asarray(coordinate)
    return (z-2*delta*np.rint(z/(2*delta))>0).astype(np.uint8)


def hahn_targets(coordinate, bits, delta):
    """Paper Eq. (24) on signed Hahn coordinates."""
    z=np.asarray(coordinate); b=np.asarray(bits,dtype=np.uint8)
    r=np.floor(np.ceil(z/delta)/2)
    c1=2*r*delta+np.where(b==1,.1,-.1)*delta
    c2=2*r*delta+np.where(b==1,-1.1,1.1)*delta
    target=np.where(np.abs(c2-z)<np.abs(c1-z),c2,c1)
    if not np.array_equal(hahn_bits(target,delta),b): raise ArithmeticError('Hahn target not in requested decision region')
    return target


class HahnDM:
    """8x8 red-channel Hahn (8,8) coefficient and Arnold permutation."""
    method_id='hahn_dm2026'; name='Hahn-DM (paper-guided)'; is_blind=True
    def __init__(self,delta=45.,alpha=2.,beta=2.,arnold_k=1,rounds=1):
        self.delta=float(delta); self.alpha=float(alpha); self.beta=float(beta)
        self.arnold_k=int(arnold_k); self.rounds=int(rounds)
        if self.delta<=0 or self.rounds<1: raise ValueError('Invalid Hahn configuration')
        self.basis=hahn_basis(8,self.alpha,self.beta)
        self.kernel=np.outer(self.basis[-1],self.basis[-1])
        i,j=np.indices((64,64)); a,b=i.copy(),j.copy()
        for _ in range(self.rounds): a,b=(a+b)%64,(self.arnold_k*a+(self.arnold_k+1)*b)%64
        self.perm=(a*64+b).ravel()
        if len(np.unique(self.perm))!=4096: raise ValueError('Invalid Arnold permutation')

    def _analysis(self,image):
        x=normalize(image).copy()
        blocks=x[...,0].astype(float).reshape(64,8,64,8).transpose(0,2,1,3).reshape(-1,8,8)
        z=np.einsum('bij,ij->b',blocks,self.kernel)
        return x,blocks,z

    def embed(self,host,wm):
        x,blocks,z=self._analysis(host)
        b=(np.asarray(wm).ravel()>0).astype(np.uint8)
        if b.size!=4096: raise ValueError('Expected 4096 bits')
        scrambled=np.empty_like(b); scrambled[self.perm]=b
        target=hahn_targets(z,scrambled,self.delta)
        blocks += (target-z)[:,None,None]*self.kernel
        red=blocks.reshape(64,64,8,8).transpose(0,2,1,3).reshape(512,512)
        x[...,0]=np.clip(np.rint(red),0,255).astype(np.uint8)
        return x,None

    def extract(self,image,key=None,*,host_rgb=None):
        _,_,z=self._analysis(image)
        return (hahn_bits(z,self.delta)[self.perm].reshape(64,64)*255).astype(np.uint8)
