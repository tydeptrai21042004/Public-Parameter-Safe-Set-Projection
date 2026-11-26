"""Deterministic host-disjoint splits from bundled hosts and official archives."""
from pathlib import Path
from urllib.request import urlretrieve
import hashlib,json,zipfile
import numpy as np
from PIL import Image, ImageOps
from watermark_pipeline.shared.io import load_watermark_binary
from .proposal import balanced

SOURCES={'div2k':'https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip','coco':'https://images.cocodataset.org/zips/val2017.zip'}

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def host_image(path):
    with Image.open(path) as im:
        im=ImageOps.exif_transpose(im).convert('RGB')
        return np.array(ImageOps.fit(im,(512,512),method=Image.Resampling.LANCZOS))

def prepare(root,output,download=False,negatives=1000,seed=42):
    root=Path(root); out=Path(output); out.mkdir(parents=True,exist_ok=True)
    records=[]; seen=set(); rng=np.random.default_rng(seed)
    def add(dataset,path,split):
        digest=sha(path); pixel=hashlib.sha256(host_image(path).tobytes()).hexdigest()
        if pixel in seen: return False
        seen.add(pixel); records.append({'id':dataset+'_'+Path(path).stem,'dataset':dataset,'path':str(Path(path).resolve()),'split':split,'sha256':digest,'pixel_sha256':pixel}); return True
    for p in sorted((root/'data/host').glob('*')):
        if p.suffix.lower() in {'.bmp','.png','.jpg','.jpeg'} and p.stem.lower()!='lenna': add('bundled',p,'test')
    if download:
        for name,url in SOURCES.items():
            archive=out/(name+'.zip'); d=out/name; d.mkdir(exist_ok=True)
            if not archive.exists():
                temp=archive.with_suffix('.part'); urlretrieve(url,temp); temp.replace(archive)
            counts={'development':20,'test':50}
            if name=='coco': counts.update(negative_calibration=negatives//2,negative_test=negatives-negatives//2)
            with zipfile.ZipFile(archive) as z:
                members=sorted(n for n in z.namelist() if Path(n).suffix.lower() in {'.png','.jpg','.jpeg'} and not n.startswith('__MACOSX'))
                order=iter(rng.permutation(members))
                for split,count in counts.items():
                    n=0
                    while n<count:
                        try: member=next(order)
                        except StopIteration: raise RuntimeError(f'Insufficient {name} images for {split}')
                        p=d/Path(member).name
                        if not p.exists(): p.write_bytes(z.read(member))
                        n+=int(add(name,p,split))
    else:
        # Explicit local pilot: disjoint but not publication-sized; never pretend full data.
        originals=records[:]; records=[]; seen.clear()
        for i,r in enumerate(originals): add('bundled',r['path'], 'development' if i<3 else 'negative_calibration' if i==3 else 'negative_test' if i==4 else 'test')
    manifest={'seed':seed,'mode':'expanded' if download else 'local_pilot','hosts':records,'source_urls':SOURCES if download else {}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)); return manifest

def payloads(root,host_id,seed):
    paths=sorted((Path(root)/'data/watermark').glob('*.png'))
    if len(paths)<2: raise RuntimeError('Two bundled logos required')
    pool=[('logo1',load_watermark_binary(paths[0])),('logo2',load_watermark_binary(paths[1])),('random1',balanced(seed)),('random2',balanced(seed+1))]
    if host_id.startswith('bundled_'): return pool[:2]
    k=int(hashlib.sha256(host_id.encode()).hexdigest(),16)%4
    return [pool[k],pool[(k+1)%4]]
