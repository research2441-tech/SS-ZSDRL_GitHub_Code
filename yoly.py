"""CPU port of the released YOLY optimiser (Li et al., IJCV 2021): 800 iterations per image, last iterate kept.
The released script keeps the iterate with the best PSNR against the ground truth; that choice is not available at test time."""
import os
ROOT=os.environ.get('DEHAZE_ROOT',os.path.abspath('workspace'));HERE=os.path.dirname(os.path.abspath(__file__))
import sys,types,numpy as np,torch,torch.nn as nn,cv2,importlib.util
from dcp import dark,guided
P=ROOT+'/repos/2021-IJCV-YOLY/net/'
torch.Tensor.cuda=lambda s,*a,**k:s
def imp(n):
    s=importlib.util.spec_from_file_location('yoly_'+n,P+n+'.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
class StdLoss(nn.Module):
    def __init__(s):
        super().__init__();s.k=torch.full((1,1,5,5),1/25.);s.i=torch.zeros(1,1,5,5);s.i[0,0,2,2]=1
    def forward(s,x):
        x=x.mean(1,keepdim=True);return ((nn.functional.conv2d(x,s.i)-nn.functional.conv2d(x,s.k))**2).mean()
Net,VAE=imp('Net').Net,imp('vae').VAE
@torch.enable_grad()
def yoly(I,n=800,lr=1e-3):
    torch.manual_seed(0);x=torch.from_numpy(I.transpose(2,0,1).copy())[None].float();d=dark(I,15).ravel();k=max(1,int(d.size*1e-4))
    A=torch.tensor(I.reshape(-1,3)[(-d).argsort()[:k]].max(0))[None,:,None,None];J,M,V=Net(3),Net(1),VAE(x.shape[1:]);sl=StdLoss();mse=nn.MSELoss()
    o=torch.optim.Adam([*J.parameters(),*M.parameters(),*V.parameters()],lr)
    for _ in range(n):
        o.zero_grad();j,a,t=J(x),V(x),M(x);l=mse(t*j+(1-t)*a,x)+V.getLoss()+.1*sl(a)+mse(a,A.expand_as(a));l.backward();o.step()
    t=t[0,0].detach().clamp(0,1).numpy();a=a[0].detach().clamp(0,1).permute(1,2,0).numpy();g=I.mean(2).astype(np.float32)
    # guided matting with the hazy image, radius 50, eps 1e-4, as released (grey guide)
    t=guided(cv2.cvtColor(I.astype(np.float32),cv2.COLOR_RGB2GRAY),t.astype(np.float32),50,1e-4).clip(.1,1)[...,None];return np.clip((I-(1-t)*a)/t,0,1)
if __name__=='__main__':
    import time,glob;torch.set_num_threads(1);D=ROOT+'/data/test/SOTS-out/hazy/'
    for f in sorted(glob.glob(D+'*'))[:2]:
        I=cv2.imread(f)[...,::-1].astype(np.float32)/255;G=cv2.imread(f.replace('hazy','gt'))[...,::-1].astype(np.float32)/255;t=time.time();o=yoly(I);print(I.shape,time.time()-t,-10*np.log10(((I-G)**2).mean()),-10*np.log10(((o-G)**2).mean()),flush=True)
