"""python evaluate.py METHOD[=ckpt] ...  -> results/METHOD.csv and outputs/METHOD/<set>/*.png"""
import os
ROOT=os.environ.get('DEHAZE_ROOT',os.path.abspath('workspace'));HERE=os.path.dirname(os.path.abspath(__file__))
import sys,os,glob,csv,time,cv2,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
torch.set_num_threads(int(os.environ.get('TH','1')));cv2.setNumThreads(1);torch.set_grad_enabled(False)
import baselines
D=ROOT+'/data/test/'
def files():
    o=[]
    for s in ('SOTS-out','SOTS-in','O-HAZE','I-HAZE','NH-HAZE','Dense-Haze'):
        f=sorted(glob.glob(D+s+'/hazy/*'))
        if s=='SOTS-out':f=f[::5]
        if s=='SOTS-in':      # one image per scene, cycling through the ten haze levels
            f=[D+f'SOTS-in/hazy/{1400+k}_{k%10+1}.png' for k in range(50)]
        o+=[(s,x) for x in f]
    r=sorted(glob.glob(ROOT+'/data/rtts/*'));import random;random.Random(123).shuffle(r)
    return o+[('RTTS',x) for x in r[:200][:100]]
class LP(nn.Module):
    """LPIPS v0.1, AlexNet trunk"""
    def __init__(s):
        super().__init__()
        import onnx;from onnx import numpy_helper as H
        w={i.name:torch.tensor(H.to_array(i)) for i in onnx.load(ROOT+'/ck/alex.onnx').graph.initializer}
        s.w=[(w[f'features.{k}.weight'],w[f'features.{k}.bias']) for k in(0,3,6,8,10)]
        l=torch.load(ROOT+'/ck/LPIPS_v0.1_alex-df73285e.pth',map_location='cpu',weights_only=False);s.l=[l[f'lin{i}.model.1.weight'] for i in range(5)]
        s.m=torch.tensor([-.030,-.088,-.188])[None,:,None,None];s.s=torch.tensor([.458,.448,.450])[None,:,None,None]
    def feats(s,x):
        x=(x*2-1-s.m)/s.s;o=[]
        for i,(w,b) in enumerate(s.w):
            if i in(1,2):x=F.max_pool2d(x,3,2)
            x=F.relu(F.conv2d(x,w,b,stride=4 if i==0 else 1,padding=2 if i<2 else 1));o.append(x/(x.pow(2).sum(1,keepdim=True).sqrt()+1e-10))
        return o
    def forward(s,a,b):return sum(F.conv2d((x-y)**2,l).mean() for x,y,l in zip(s.feats(a),s.feats(b),s.l)).item()
def ssim(a,b):
    g=lambda z:cv2.GaussianBlur(z,(11,11),1.5)[5:-5,5:-5];a,b=a.astype(np.float64),b.astype(np.float64);p,q=g(a),g(b)
    vx,vy,c=g(a*a)-p*p,g(b*b)-q*q,g(a*b)-p*q
    return (((2*p*q+1e-4)*(2*c+9e-4))/((p*p+q*q+1e-4)*(vx+vy+9e-4))).mean()
if __name__=='__main__':
    from skimage.color import rgb2lab,deltaE_ciede2000 as dE
    import pyiqa;niqe=pyiqa.create_metric('niqe',device='cpu',pretrained_model_path=ROOT+'/ck/niqe_modelparameters.mat');lp=LP()
    r=lambda f:cv2.imread(f)[...,::-1].astype(np.float32)/255;T=baselines.T
    os.makedirs('results',exist_ok=True);from prepare_data import fit
    for a in sys.argv[1:]:
        n,_,ck=a.partition('=')
        if ck:os.environ['CKPT']=ck;import model;m=model.load();f=(lambda I:baselines.N(m(T(I))['J'])) if n.startswith('phys') else (lambda I:baselines.N(m.dehaze(T(I))))
        else:f,m=baselines.load(n)
        W=csv.writer(open(f'results/{n}.csv','w'));W.writerow('set image psnr ssim lpips de00 niqe sec'.split())
        for s,h in files():
            I=r(h) if s!='RTTS' else fit(cv2.imread(h),640)[...,::-1].astype(np.float32)/255
            t=time.time();o=f(I).astype(np.float32);t=time.time()-t;od=f'outputs/{n}/{s}/';os.makedirs(od,exist_ok=True)
            u=(o*255).round().astype(np.uint8);cv2.imwrite(od+os.path.splitext(os.path.basename(h))[0]+'.png',u[...,::-1]);o=u.astype(np.float32)/255;q=niqe(T(o)).item()
            if s=='RTTS':W.writerow([s,os.path.basename(h),'','','','',q,t]);continue
            G=r(h.replace('/hazy/','/gt/').replace(os.path.basename(h),os.path.basename(h)))
            W.writerow([s,os.path.basename(h),-10*np.log10(((o-G)**2).mean()+1e-12),ssim(o,G),lp(T(o),T(G)),dE(rgb2lab(o),rgb2lab(G)).mean(),q,t])
        print(n,'done',flush=True)
