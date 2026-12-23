import os
ROOT=os.environ.get('DEHAZE_ROOT',os.path.abspath('workspace'));HERE=os.path.dirname(os.path.abspath(__file__))
import torch,time,json,numpy as np,torch.nn as nn,os,baselines as b
os.environ['CKPT']=HERE+'/runs/full_s0/best.pt';torch.set_num_threads(2);torch.set_flush_denormal(True);torch.set_grad_enabled(False);R={}
rng=np.random.default_rng(0);I=rng.random((256,256,3),np.float32);L=rng.random((480,640,3),np.float32)
for n in ('DCP','AOD-Net','DehazeFormer-B','MixDehazeNet-S','USID-Net','SSID','UID-KAT-S','SS-ZSDRL'):
    f,m=b.load(n);c=[0]
    if m is not None:
        def h(M,i,o):
            if isinstance(M,nn.Linear):c[0]+=o.numel()*M.in_features
            else:c[0]+=(o.numel() if not isinstance(M,nn.ConvTranspose2d) else i[0].numel())*M.kernel_size[0]*M.kernel_size[1]*(M.in_channels if not isinstance(M,nn.ConvTranspose2d) else M.out_channels)//M.groups
        H=[q.register_forward_hook(h) for q in m.modules() if isinstance(q,(nn.Conv2d,nn.Linear,nn.ConvTranspose2d))];f(I);[q.remove() for q in H]
        p=m.infer_params() if n=='SS-ZSDRL' else sum(q.numel() for q in m.parameters())
    else:p=0
    f(L);t=[]
    for _ in range(4 if n in('USID-Net','DehazeFormer-B','MixDehazeNet-S') else 8):
        s=time.perf_counter();f(L);t.append(time.perf_counter()-s)
    R[n]=dict(params='--' if not p else ('%.4f'%(p/1e6) if p<1e4 else '%.2f'%(p/1e6)),macs='--' if not c[0] else '%.2f'%(c[0]/1e9),sec='%.2f'%np.median(t));print(n,R[n],flush=True)
json.dump(R,open(HERE+'/bench.json','w'))

