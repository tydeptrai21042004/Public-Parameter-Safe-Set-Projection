"""Library-only, constraint-driven workflows. Not commercial platform emulators."""
from dataclasses import dataclass
from io import BytesIO
import base64, hashlib, os, shutil
import numpy as np
from PIL import Image, ImageEnhance

@dataclass(frozen=True)
class Workflow:
    id: str
    family: str
    steps: tuple
    outcome: str='detect'

def operational24():
    out=[]
    def add(f, steps, outcome='detect'):
        out.append(Workflow(f'R{len(out)+1:02d}',f,tuple(steps),outcome))
    for size,budget in [(512,150),(480,80),(360,40)]:
        add('messaging',[('resize',{'side':size}),('jpeg_budget',{'kib':budget})],'recover')
    for ratio,size,q in [(1,480,90),(.8,400,80),(16/9,400,75)]:
        add('publishing',[('crop_ratio',{'ratio':ratio}),('resize',{'side':size}),('jpeg',{'quality':q})])
    for size,q in [(480,85),(320,75),(240,60)]:
        add('web_preview',[('resize',{'side':size}),('webp',{'quality':q})])
    for dpr in [1,1.5,2]:
        add('screenshot',[('browser',{'width':320,'dpr':dpr}),('jpeg',{'quality':82})])
    for dpi in [300,150,96]:
        add('document',[('pdf',{'dpi':dpi,'width_pt':144}),('jpeg',{'quality':85})])
    for keep,b,c,q in [(.95,1.03,1.03,95),(.90,1.08,1.10,82),(.75,1.15,1.20,65)]:
        add('editing',[('crop_area',{'keep':keep}),('enhance',{'brightness':b,'contrast':c}),('jpeg',{'quality':q})])
    for count in [2,3,5]:
        # Each forwarding generation re-encodes independently; not server-side forward.
        add('forwarding',[s for i in range(count) for s in [('resize',{'side':max(320,512-32*(i+1))}),('jpeg_budget',{'kib':max(40,100-10*i)})]])
    for codecs in [('jpeg','webp'),('webp','jpeg'),('jpeg','webp','jpeg')]:
        add('cross_format',[(c,{'quality':80}) for c in codecs])
    assert len(out)==24
    return out

def bytes_hash(b): return hashlib.sha256(b).hexdigest()
def pixel_hash(im): return bytes_hash(np.ascontiguousarray(im).tobytes())

def encode(im, codec, quality=None):
    buf=BytesIO(); kw={}
    if codec=='JPEG': kw={'quality':quality,'subsampling':2,'optimize':True}
    if codec=='WEBP': kw={'quality':quality,'method':4}
    im.save(buf,format=codec,**kw)
    return buf.getvalue()

def decode(data):
    with Image.open(BytesIO(data)) as im: return im.convert('RGB').copy()

class Engine:
    def __init__(self): self.p=self.browser=None
    def __enter__(self): return self
    def __exit__(self,*args):
        if self.browser: self.browser.close()
        if self.p: self.p.stop()
    def screenshot(self,im,width,dpr):
        from playwright.sync_api import sync_playwright
        if self.browser is None:
            self.p=sync_playwright().start()
            executable=os.environ.get('CHROMIUM_PATH') or shutil.which('chromium')
            kw={'executable_path':executable} if executable else {}
            self.browser=self.p.chromium.launch(headless=True,args=['--no-sandbox'],**kw)
        page=self.browser.new_page(viewport={'width':width,'height':max(800,round(width*im.height/im.width)+10)},device_scale_factor=dpr)
        try:
            src=base64.b64encode(encode(im,'PNG')).decode()
            page.set_content(f'<html><body style="margin:0"><img id="x" style="display:block;width:{width}px;height:auto" src="data:image/png;base64,{src}"></body></html>')
            page.locator('#x').evaluate('(el) => el.decode()')
            data=page.locator('#x').screenshot(scale='device',animations='disabled')
            return data,self.browser.version
        finally: page.close()
    def apply(self,image,workflow,stage_callback=None):
        im=Image.fromarray(image).convert('RGB'); trace=[]
        for index,(op,params) in enumerate(workflow.steps,1):
            p=dict(params); before=im.size; before_hash=pixel_hash(np.array(im)); extra={}; data=None
            if op=='resize': im.thumbnail((p['side'],p['side']),Image.Resampling.LANCZOS)
            elif op in {'crop_ratio','crop_area'}:
                w,h=im.size
                if op=='crop_ratio': nw,nh=(min(w,round(h*p['ratio'])),min(h,round(w/p['ratio'])))
                else: nw,nh=round(w*np.sqrt(p['keep'])),round(h*np.sqrt(p['keep']))
                x,y=(w-nw)//2,(h-nh)//2; im=im.crop((x,y,x+nw,y+nh))
            elif op in {'jpeg','webp'}:
                data=encode(im,op.upper(),p['quality']); im=decode(data)
                if op=='jpeg': extra['subsampling']='4:2:0'
            elif op=='jpeg_budget':
                for q in range(95,19,-1):
                    data=encode(im,'JPEG',q)
                    if len(data)<=p['kib']*1024: break
                else: raise RuntimeError('JPEG byte budget infeasible')
                im=decode(data); extra.update(quality=q,subsampling='4:2:0',byte_budget=p['kib']*1024)
            elif op=='enhance':
                im=ImageEnhance.Brightness(im).enhance(p['brightness']); im=ImageEnhance.Contrast(im).enhance(p['contrast'])
            elif op=='browser':
                data,version=self.screenshot(im,**p); im=decode(data); extra['chromium_version']=version
            elif op=='pdf':
                import fitz
                with fitz.open() as doc:
                    page=doc.new_page(width=p['width_pt'],height=p['width_pt']*im.height/im.width)
                    page.insert_image(page.rect,stream=encode(im,'PNG'))
                    data=doc.tobytes()
                with fitz.open(stream=data,filetype='pdf') as doc:
                    pix=doc[0].get_pixmap(dpi=p['dpi'],alpha=False,colorspace=fitz.csRGB)
                    im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
                extra['pdf_bytes']=len(data)
            else: raise ValueError(op)
            arr=np.array(im)
            row={'stage':index,'operation':op,'parameters':p,'input_resolution':list(before),'output_resolution':list(im.size),'input_pixel_sha256':before_hash,'output_pixel_sha256':pixel_hash(arr),**extra}
            if data is not None: row.update(encoded_bytes=len(data),encoded_sha256=bytes_hash(data))
            if stage_callback is not None: row.update(stage_callback(arr))
            trace.append(row)
        return np.array(im),trace
