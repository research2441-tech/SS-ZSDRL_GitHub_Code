"""tables, confidence intervals and tests from exp/results/*.csv -> stats.json + LaTeX fragments"""
import os
ROOT=os.environ.get('DEHAZE_ROOT',os.path.abspath('workspace'));HERE=os.path.dirname(os.path.abspath(__file__))
import pandas as pd,numpy as np,json,glob,os
from scipy.stats import wilcoxon
R=HERE+'/results/';P=['SOTS-out','SOTS-in','O-HAZE','I-HAZE','NH-HAZE','Dense-Haze'];Q=P+['RTTS']
M=['Hazy','DCP','AOD-Net','DehazeFormer-B','MixDehazeNet-S','USID-Net','SSID','UID-KAT-S']
rd=lambda n:pd.read_csv(R+n+'.csv').set_index(['set','image'])
D={n:rd(n) for n in M if os.path.exists(R+n+'.csv')};S=[rd(f'full_s{k}') for k in range(3)]
D['SS-ZSDRL']=sum(S)/3;rng=np.random.default_rng(0);O={}
def ci(x,n=5000):
    x=np.asarray(x);b=x[rng.integers(0,len(x),(n,len(x)))].mean(1);return np.percentile(b,[2.5,97.5])
for n,d in D.items():
    O[n]={}
    for s in Q:
        for k in ('psnr','ssim','lpips','de00','niqe'):
            if s=='RTTS' and k!='niqe':continue
            x=d.loc[s][k].astype(float);l,h=ci(x);O[n][f'{s}|{k}']=[float(x.mean()),float(l),float(h)]
    for k in ('psnr','ssim','lpips','de00'):
        O[n]['real4|'+k]=[float(np.mean([O[n][f'{s}|{k}'][0] for s in P[2:]]))]
        O[n]['mean6|'+k]=[float(np.mean([O[n][f'{s}|{k}'][0] for s in P]))]
seed={}
for s in Q:
    for k in ('psnr','ssim','lpips','de00','niqe'):
        if s=='RTTS' and k!='niqe':continue
        v=[q.loc[s][k].astype(float).mean() for q in S];seed[f'{s}|{k}']=[float(np.mean(v)),float(np.std(v,ddof=1))]
for k in ('psnr','ssim','lpips','de00'):
    v=[np.mean([q.loc[s][k].mean() for s in P[2:]]) for q in S];seed['real4|'+k]=[float(np.mean(v)),float(np.std(v,ddof=1))]
    v=[np.mean([q.loc[s][k].mean() for s in P]) for q in S];seed['mean6|'+k]=[float(np.mean(v)),float(np.std(v,ddof=1))]
T={}
for n in M:
    if n not in D:continue
    for k,hi in (('psnr',1),('ssim',1),('lpips',0),('de00',0)):
        for s in P:
            a=D['SS-ZSDRL'].loc[s][k].astype(float);b=D[n].loc[s][k].astype(float).reindex(a.index);d=(a-b)*(1 if hi else -1)
            T[f'{n}|{s}|{k}']=[float(d.mean()),float(wilcoxon(d).pvalue),float((d>0).mean())]
    a=D['SS-ZSDRL'].loc['RTTS']['niqe'].astype(float);b=D[n].loc['RTTS']['niqe'].astype(float).reindex(a.index);d=b-a;T[f'{n}|RTTS|niqe']=[float(d.mean()),float(wilcoxon(d).pvalue),float((d>0).mean())]
K=list(T);p=np.array([T[k][1] for k in K]);o=p.argsort();h=np.empty(len(p));m=0   # Holm over all comparisons
for r,i in enumerate(o):m=max(m,min(1,p[i]*(len(p)-r)));h[i]=m
for k,v in zip(K,h):T[k].append(float(v))
A={}
for n in ('full_s0','nocfd_s0','nocon_s0','notransfer_s0','nodcp_s0','phys_s0'):
    if os.path.exists(R+n+'.csv'):
        d=rd(n);A[n]={f'{s}|{k}':float(d.loc[s][k].astype(float).mean()) for s in Q for k in ('psnr','ssim','lpips','de00','niqe') if not(s=='RTTS' and k!='niqe')}
        for k in ('psnr','ssim','lpips','de00'):A[n]['mean6|'+k]=float(np.mean([A[n][f'{s}|{k}'] for s in P]));A[n]['real4|'+k]=float(np.mean([A[n][f'{s}|{k}'] for s in P[2:]]))
json.dump(dict(means=O,seed=seed,tests=T,abl=A),open('stats.json','w'),indent=1)
if __name__=='__main__':
    for k in ('psnr','ssim','lpips','de00','niqe'):
        print('==',k);cols=Q if k=='niqe' else P+['real4','mean6']
        for n in D:print(f'{n:16s}',*[f"{O[n][c+'|'+k][0]:8.3f}" for c in cols])
        if k!='niqe':print('seed sd         ',*[f"{seed[c+'|'+k][1]:8.3f}" for c in cols])
    print('ABL')
    for n,a in A.items():print(f'{n:14s}',*[f'{c}:{a[c]:.3f}' for c in ('mean6|psnr','mean6|ssim','mean6|lpips','mean6|de00','real4|psnr','real4|ssim','RTTS|niqe')])
