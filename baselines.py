import os
ROOT=os.environ.get('DEHAZE_ROOT',os.path.abspath('workspace'));HERE=os.path.dirname(os.path.abspath(__file__))
import sys,types,os,time,json,importlib,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from dcp import dcp
RP=ROOT+'/repos/';CK=ROOT+'/ck/'
def T(I): return torch.from_numpy(I.transpose(2,0,1).copy())[None].float()
def N(x): return x[0].clamp(0,1).permute(1,2,0).numpy()
class use:
    def __init__(s,p): s.p=p
    def __enter__(s): sys.path.insert(0,s.p)
    def __exit__(s,*a):
        sys.path.remove(s.p)
        for k in list(sys.modules):
            f=getattr(sys.modules[k],'__file__',None)
            if f and f.startswith(s.p): del sys.modules[k]
class KAT_Group(nn.Module):   # CPU version of the released CUDA kernel
    def __init__(s,num_groups=8,mode='gelu'):
        super().__init__();s.g=num_groups;s.weight_numerator=nn.Parameter(torch.zeros(1,6));s.weight_denominator=nn.Parameter(torch.zeros(num_groups,4))
    def forward(s,x):
        z=x.view(*x.shape[:-1],s.g,-1);a=s.weight_numerator;b=s.weight_denominator.abs();u=z.abs()
        if a.shape[0]==1:a=a.expand(s.g,-1)
        P=a[:,5,None]
        for i in range(4,-1,-1):P=P*z+a[:,i,None]
        Q=b[:,3,None]
        for i in range(2,-1,-1):Q=Q*u+b[:,i,None]
        return (P/(Q*u+1)).reshape(x.shape)
def load(name):
    L=lambda p:torch.load(p,map_location='cpu',weights_only=True)
    from safetensors.torch import load_file
    if name=='DCP': return dcp,None
    if name=='AOD-Net':
        with use(RP+'PyTorch-Image-Dehazing'): m=importlib.import_module('net').dehaze_net()
        m.load_state_dict(torch.load(RP+'PyTorch-Image-Dehazing/snapshots/dehazer.pth',map_location='cpu',weights_only=False));m.eval();return (lambda I:N(m(T(I)))),m
    if name=='MixDehazeNet-S':
        with use(RP+'MixDehazeNet'): m=importlib.import_module('models.MixDehazeNet').MixDehazeNet_s()
        m.load_state_dict(load_file(CK+'mixs_ots.safetensors'));m.eval();return (lambda I:N(m(T(I)*2-1)*.5+.5)),m
    if name=='DehazeFormer-B':
        with use(RP+'DehazeFormer'): m=importlib.import_module('models.dehazeformer').dehazeformer_b()
        m.load_state_dict(load_file(CK+'dfb.safetensors'));m.eval();return (lambda I:N(m(T(I)*2-1)*.5+.5)),m
    if name=='USID-Net':
        with use(RP+'USID-Net/code'): m=importlib.import_module('Network').USIDNet()
        sd=torch.load(RP+'USID-Net/checkpoints/model.pt',map_location='cpu',weights_only=False)
        for a,b in((m.enc,'a'),(m.dec,'b')): print('USID',b,a.load_state_dict(sd[b],strict=False))
        m.eval();return (lambda I:N(m(T(I)))),m
    if name=='SSID':
        import yaml
        with use(RP+'SSID/Code'): G=importlib.import_module('gcl.models.gan').AdaINGen
        c=yaml.safe_load(open(RP+'SSID/Code/configs/latest.yaml'));m=G(c['input_dim'],c['gen'],fp16=False)
        m.load_state_dict(L(RP+'SSID/Code/pretrained/SSID.pt')['gen']);m.eval()
        def f(I):
            x=T(I)*2-1;r=m.decode(m.encode(x));return N(m.refine(m.coordattention(torch.cat((x,r),1)))*.5+.5)
        return f,m
    if name=='UID-KAT-S':
        k=types.ModuleType('rational_kat_cu');k2=types.ModuleType('rational_kat_cu.kat_rational');k2.KAT_Group=KAT_Group;k.kat_rational=k2
        sys.modules['rational_kat_cu']=k;sys.modules['rational_kat_cu.kat_rational']=k2
        import timm.layers;sys.modules.setdefault('timm.models.layers',timm.layers)
        # load only networks.py, without the training package
        pk=types.ModuleType('kn');pk.__path__=[RP+'uid-kat/models'];sys.modules['kn']=pk
        with use(RP+'uid-kat'): K=importlib.import_module('kn.networks').KATGenerator
        o=types.SimpleNamespace(patch_size=4,n_kat_blocks=9,mixer='kan',act_type='gelu',fks=7,ngf=32)
        m=K(3,3,opt=o);m.load_state_dict(L(CK+'uid_kat_s.pth'));m.eval()
        def f(I):
            h,w=I.shape[:2];s=(max(h,w)+15)//16*16
            y=m(F.interpolate(T(I)*2-1,(s,s),mode='bicubic',align_corners=False));return N(F.interpolate(y,(h,w),mode='bicubic',align_corners=False)*.5+.5)
        return f,m
    if name=='YOLY':
        import yoly;return yoly.yoly,None
    if name=='Hazy': return (lambda I:I),None
    if name=='SS-ZSDRL':
        import model;m=model.load();return (lambda I:N(m.dehaze(T(I)))),m
if __name__=='__main__':
    import glob,cv2
    torch.set_num_threads(2);torch.set_grad_enabled(False)
    D=ROOT+'/data/test/SOTS-out/';fs=sorted(glob.glob(D+'hazy/*'))[::62]
    for n in sys.argv[1:]:
        try:
            f,m=load(n);p=[];t=0
            for h in fs:
                I=cv2.imread(h)[...,::-1].astype(np.float32)/255;G=cv2.imread(h.replace('hazy','gt'))[...,::-1].astype(np.float32)/255
                t0=time.time();o=f(I);t+=time.time()-t0;p.append(-10*np.log10(((o-G)**2).mean()))
            print(n,'PSNR',np.mean(p).round(2),'s/img',round(t/len(fs),2),'M',sum(q.numel() for q in m.parameters())/1e6 if m else 0,flush=True)
        except Exception as e:
            import traceback;traceback.print_exc()
