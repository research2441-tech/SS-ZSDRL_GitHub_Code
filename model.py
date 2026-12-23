import os
ROOT=os.environ.get('DEHAZE_ROOT',os.path.abspath('workspace'));HERE=os.path.dirname(os.path.abspath(__file__))
import torch,torch.nn as nn,torch.nn.functional as F,os
EPS=0.05
def box(x,r):
    k=2*r+1;x=F.avg_pool2d(F.pad(x,(r,r,0,0),mode='replicate'),(1,k),1);return F.avg_pool2d(F.pad(x,(0,0,r,r),mode='replicate'),(k,1),1)
def guided(g,p,r=8,e=1e-3):
    mg,mp=box(g,r),box(p,r);a=(box(g*p,r)-mg*mp)/(box(g*g,r)-mg*mg+e);b=mp-a*mg
    return box(a,r)*g+box(b,r)
def dark(x,k=7): return -F.max_pool2d(-x.amin(1,keepdim=True),k,1,k//2)
class Res(nn.Module):
    def __init__(s,c,d=1):
        super().__init__();s.b=nn.Sequential(nn.Conv2d(c,c,3,1,d,d),nn.LeakyReLU(.1),nn.Conv2d(c,c,3,1,1))
    def forward(s,x):return x+s.b(x)
class ContentEncoder(nn.Module):
    def __init__(s,c=16):
        super().__init__()
        s.e0=nn.Sequential(nn.Conv2d(3,c,3,1,1),nn.LeakyReLU(.1),nn.Conv2d(c,c,3,1,1),nn.LeakyReLU(.1))
        s.e1=nn.Sequential(nn.Conv2d(c,2*c,3,2,1),nn.LeakyReLU(.1),Res(2*c))
        s.e2=nn.Sequential(nn.Conv2d(2*c,4*c,3,2,1),nn.LeakyReLU(.1),Res(4*c),Res(4*c,2),nn.GroupNorm(4,4*c))
    def forward(s,x):
        a=s.e0(x);b=s.e1(a);return a,b,s.e2(b)
class StyleEncoder(nn.Module):
    """haze code: a map S (1/8 scale) and its pooled vector s"""
    def __init__(s,c=48):
        super().__init__()
        s.inp=nn.Sequential(nn.PixelUnshuffle(4),nn.Conv2d(64,c,3,1,1),nn.LeakyReLU(.1),nn.Conv2d(c,c,3,2,1),nn.LeakyReLU(.1),Res(c),Res(c,2),Res(c,4))
        s.g=nn.Sequential(nn.Linear(2*c,c),nn.LeakyReLU(.1),nn.Linear(c,c));s.r=Res(c)
    def forward(s,x):
        f=s.inp(torch.cat((x,dark(x)),1));v=s.g(torch.cat((f.mean((2,3)),f.amax((2,3))),1))
        S=s.r(f+v[...,None,None]);return S,v
class Decoder(nn.Module):
    """residual content decoder, modulated by the haze vector"""
    def __init__(s,c=16,cs=48):
        super().__init__()
        s.film=nn.Linear(cs,8*c);s.r=Res(4*c)
        s.u1=nn.Conv2d(4*c,2*c,1);s.d1=nn.Sequential(nn.Conv2d(4*c,2*c,3,1,1),nn.LeakyReLU(.1),Res(2*c))
        s.u0=nn.Conv2d(2*c,c,1);s.d0=nn.Sequential(nn.Conv2d(2*c+7,c,3,1,1),nn.LeakyReLU(.1),nn.Conv2d(c,c,3,1,1),nn.LeakyReLU(.1),nn.Conv2d(c,3,3,1,1))
        nn.init.zeros_(s.d0[-1].weight);nn.init.zeros_(s.d0[-1].bias)
    def forward(s,C,v,J,x,t):
        a,b,c=C;g,h=s.film(v)[...,None,None].chunk(2,1);y=s.r(c*(1+g)+h)
        up=lambda z:F.interpolate(z,scale_factor=2,mode='bilinear',align_corners=False)
        y=s.d1(torch.cat((up(s.u1(y)),b),1));return s.d0(torch.cat((up(s.u0(y)),a,J,x,t),1))
class GRL(torch.autograd.Function):
    @staticmethod
    def forward(c,x,l):c.l=l;return x.view_as(x)
    @staticmethod
    def backward(c,g):return -c.l*g,None
class SSZSDRL(nn.Module):
    def __init__(s,c=16,cs=48,residual=True,style=True):
        super().__init__();s.Ec=ContentEncoder(c);s.Es=StyleEncoder(cs)
        s.Ws=nn.Conv2d(cs,1,1);s.WA=nn.Linear(cs,3);s.D=Decoder(c,cs);s.residual=residual;s.style=style
        s.cfd=nn.Sequential(nn.Conv2d(4*c,32,3,2,1),nn.LeakyReLU(.2),nn.Conv2d(32,32,3,2,1),nn.LeakyReLU(.2),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(32,1))
        s.pc=nn.Sequential(nn.AdaptiveAvgPool2d(4),nn.Flatten(),nn.Linear(64*c,32));s.ps=nn.Linear(cs,32);nn.init.constant_(s.Ws.bias,.5);nn.init.constant_(s.WA.bias,1.5)
    def forward(s,x):
        C=s.Ec(x);S,v=s.Es(x);A=torch.sigmoid(s.WA(v))[...,None,None]
        with torch.autocast('cpu',enabled=False):   # scattering model stays in 32-bit precision
            A=A.float();t=F.interpolate(torch.sigmoid(s.Ws(S.float())),scale_factor=8,mode='bilinear',align_corners=False)
            t=guided(x.mean(1,keepdim=True),t).clamp(EPS,1);J=((x-A)/t+A).clamp(-.5,1.5)
        y=J+s.D(C,v if s.style else torch.zeros_like(v),J,x,t).float() if s.residual else J
        return dict(y=y,t=t,A=A,J=J,C=C[2],S=S,v=v)
    def dehaze(s,x):
        h,w=x.shape[-2:];p=(-w%16,-h%16)
        return s(F.pad(x,(0,p[0],0,p[1]),mode='reflect'))['y'][...,:h,:w].clamp(0,1)
    def infer_params(s):return sum(p.numel() for n,p in s.named_parameters() if n.split('.')[0] not in('cfd','pc','ps'))
def load(p=None,**k):
    d=torch.load(p or os.environ.get('CKPT',HERE+'/ss_zsdrl_seed0.pt'),map_location='cpu',weights_only=True)
    m=SSZSDRL(**d.get('cfg',{}));m.load_state_dict(d['m']);return m.eval()
