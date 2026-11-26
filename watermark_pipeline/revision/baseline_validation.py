"""Native-mode sanity checks, explicitly not reproduction of original paper tables."""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from watermark_pipeline.baselines.methods import build_baselines,BASELINE_METHOD_IDS
from watermark_pipeline.shared.metrics import ber,psnr,ssim
from .data import host_image,payloads
from .attacks import apply_normal,normal60
from .runner import NEW_BASELINES,methods,access

def validate(root,manifest,out,ids=None,max_hosts=2):
    rows=[]; ids=ids or BASELINE_METHOD_IDS
    hosts=[h for h in manifest['hosts'] if h['split']=='development'][:max_hosts]
    for mid in ids:
        for mode in (['common4096'] if mid in NEW_BASELINES+['dm_qim','stdm_qim'] else ['adapt','original-rerun']):
            for h in hosts:
                row={'method':mid,'mode':mode,'host':h['id'],'status':'failed','disclosure':'paper-guided implementation sanity check; not exact paper replication'}
                try:
                    method=methods([mid],None)[mid] if mode=='common4096' else build_baselines([mid],baseline_modes={mid:mode})[mid]
                    if mode=='common4096': row.update(disclosure='Paper-guided common-payload implementation; not exact paper replication',access=access(mid))
                    host=host_image(h['path']); wm=payloads(root,'bundled_reference',42)[0][1]
                    side=64
                    if mode=='original-rerun' and mid=='zhu2021_iwt_svd_adapted': side=32; host=np.repeat(np.array(Image.fromarray(host).convert('L'))[...,None],3,axis=2)
                    if mode=='original-rerun' and mid=='dwt_hd_svd_2025': side=256
                    if mode=='original-rerun' and mid=='hess_nha2023': row['disclosure']='Paper parameter setting but retained 64x64 adapter; not native payload'
                    wm=np.array(Image.fromarray(wm).resize((side,side),Image.Resampling.NEAREST)); marked,key=method.embed(host,wm)
                    pred=method.extract(marked,key,host_rgb=host); row.update(status='complete',payload_bits=wm.size,psnr=psnr(host,marked),ssim=ssim(host,marked),clean_ber=ber(wm,pred))
                    y=apply_normal(marked,normal60()[1]); row['jpeg70_ber']=ber(wm,method.extract(y,key,host_rgb=host))
                except Exception as e: row.update(status='failed',error=f'{type(e).__name__}: {e}')
                rows.append(row)
    Path(out).mkdir(parents=True,exist_ok=True); pd.DataFrame(rows).to_csv(Path(out)/'baseline_validation.csv',index=False)
