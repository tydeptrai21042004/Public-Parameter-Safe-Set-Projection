"""Exact 60 single-operation conditions, followed by common receiver normalization."""
from dataclasses import dataclass
from io import BytesIO
import math
import numpy as np
from PIL import Image, features
from watermark_pipeline.shared import attacks as a

@dataclass(frozen=True)
class Condition:
    id: str
    family: str
    params: dict

def normal60():
    spec = [
        ('jpeg','quality',[90,70,50]),('jpeg2000','ratio',[3,7,10]),
        ('webp_compression','quality',[90,70,50]),('bit_depth_reduction','bits',[7,6,5]),
        ('gaussian_noise_var','variance',[.001,.003,.005]),('salt_pepper','amount',[.001,.005,.01]),
        ('speckle_noise','variance',[.001,.005,.01]),('poisson_noise','peak',[255,128,64]),
        ('median_filter','size',[3,5,7]),('motion_blur','size',[3,5,7]),
        ('gaussian_blur','radius',[.5,1,1.5]),('rotate_keep_size','degrees',[-1,1,-2,2,-3,3]),
        ('resize_attack','factor',[.9,.8,.7]),('crop_resize','removed_area',[.1,.2,.3]),
        ('shear_affine','shear_x',[.01,.02,.03]),('translate','pixels',[2,5,10]),
        ('brightness','factor',[.8,1.1,1.2]),('contrast','factor',[.8,1.1,1.2]),
        ('gamma_correction','gamma',[.8,1.2,1.5])]
    out=[Condition(f'N{j:02d}',f,{k:v}) for j,(f,k,v) in enumerate(((f,k,v) for f,k,vs in spec for v in vs),1)]
    assert len(out)==60
    return out

def normalize(image, size=(512,512)):
    return np.array(Image.fromarray(image).convert('RGB').resize(size,Image.Resampling.BICUBIC)) if image.shape[:2] != size[::-1] else np.asarray(image,dtype=np.uint8).copy()

def apply_normal(image, condition, seed=42):
    f,p=condition.family,dict(condition.params)
    if f=='jpeg2000':
        if not features.check('jpg_2000'): raise RuntimeError('OpenJPEG support required; no fallback')
        buf=BytesIO(); Image.fromarray(image).save(buf,format='JPEG2000',quality_mode='rates',quality_layers=[float(p['ratio'])])
        with Image.open(BytesIO(buf.getvalue())) as im: return np.array(im.convert('RGB'))
    if f=='crop_resize': p={'keep': math.sqrt(1-p['removed_area'])}
    if f=='translate': p={'shift_x':p['pixels'],'shift_y':p['pixels']}
    if f in {'gaussian_noise_var','salt_pepper','speckle_noise','poisson_noise'}: p['seed']=seed
    return getattr(a,f)(image,**p)
