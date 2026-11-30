#!/usr/bin/env python3
"""Generate figures directly from measured cases, never from placeholder values."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

def main():
    p=argparse.ArgumentParser(); p.add_argument('output',nargs='?',default='revision_results'); args=p.parse_args(); root=Path(args.output); fig=root/'figures'; fig.mkdir(exist_ok=True)
    allrows=pd.read_csv(root/'all_cases.csv'); df=allrows[allrows.status=='complete'];
    for track in ['normal','operational']:
        g=df[df.track==track]
        if g.empty: continue
        mat=g.pivot_table(index='method',columns='case',values='ber'); f,ax=plt.subplots(figsize=(max(8,len(mat.columns)*.22),max(3,len(mat)*.45))); im=ax.imshow(mat,aspect='auto',vmin=0,vmax=.5,cmap='viridis_r'); ax.set_xticks(range(len(mat.columns)),mat.columns,rotation=90); ax.set_yticks(range(len(mat.index)),mat.index); f.colorbar(im,ax=ax,label='Mean BER'); f.tight_layout(); f.savefig(fig/f'{track}_heatmap.pdf'); plt.close(f)
        f,ax=plt.subplots(); mean=g.groupby('method')[['clean_psnr','ber']].mean()
        for mid,r in mean.iterrows(): ax.scatter(r.clean_psnr,r.ber); ax.annotate(mid,(r.clean_psnr,r.ber),fontsize=7)
        ax.set(xlabel='Clean PSNR (dB)',ylabel='Mean BER'); f.tight_layout(); f.savefig(fig/f'{track}_pareto.pdf'); plt.close(f)
    if 'ber_bound' in df:
        g=df.dropna(subset=['ber_bound']); f,ax=plt.subplots(); ax.scatter(g.ber_bound,g.ber,s=5,alpha=.3); ax.plot([0,1],[0,1],'--'); ax.set(xlabel='Sufficient BER upper bound',ylabel='Observed BER'); f.tight_layout(); f.savefig(fig/'bound.pdf'); plt.close(f)
    tests=[]
    for (access,track),g in df.groupby(['access','track']):
        mat=g.pivot_table(index=['host','payload','case'],columns='method',values='ber')
        if 'proposal_msscp' not in mat: continue
        for mid in mat.columns:
            if mid=='proposal_msscp': continue
            pair=mat[['proposal_msscp',mid]].dropna(); diff=(pair['proposal_msscp']-pair[mid]).groupby('host').mean();
            if len(diff): tests.append({'access':access,'track':track,'baseline':mid,'hosts':len(diff),'mean_paired_ber_difference':diff.mean(),'wilcoxon_p':wilcoxon(diff).pvalue if np.any(diff!=0) else 1.})
    pd.DataFrame(tests).to_csv(root/'paired_tests.csv',index=False)
    negpath=root/'negative_scores.csv'
    if negpath.exists():
        from sklearn.metrics import roc_curve
        try: neg=pd.read_csv(negpath)
        except pd.errors.EmptyDataError: neg=pd.DataFrame()
        f,ax=plt.subplots(); count=0
        if 'score' in neg:
            for mid,g in neg[(neg.status=='complete')&(neg.split=='negative_test')&(neg.track=='clean')&(neg.reference=='logo1')].groupby('method'):
                pos=df[(df.method==mid)&(df.track=='clean')&(df.payload=='logo1')].bit_accuracy
                if len(pos) and len(g):
                    y=np.r_[np.zeros(len(g)),np.ones(len(pos))]; scores=np.r_[g.score,pos]; x,z,_=roc_curve(y,scores); ax.plot(x,z,label=mid); count+=1
        if count: ax.legend(); ax.set(xlabel='False-positive rate',ylabel='True-positive rate'); f.tight_layout(); f.savefig(fig/'roc_clean.pdf')
        plt.close(f)
if __name__=='__main__':main()
