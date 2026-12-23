import os
ROOT=os.environ.get('DEHAZE_ROOT',os.path.abspath('workspace'));HERE=os.path.dirname(os.path.abspath(__file__))
import cv2,glob,json,math,os,random,sys,time,argparse,numpy as np,torch,torch.nn.functional as F
from model import *; from dcp import dcp_estimate
D=ROOT+'/data/'
p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('--seed',type=int,default=0);p.add_argument('--iters',type=int,default=4000)
p.add_argument('--no',default='');p.add_argument('--threads',type=int,default=1);p.add_argument('--lr',type=float,default=1e-3);p.add_argument('--bs',type=int,default=4);p.add_argument('--crop',type=int,default=128)
a=p.parse_args();off=set(a.no.split(',')) if a.no else set()
torch.set_num_threads(a.threads);cv2.setNumThreads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);rg=np.random.default_rng(a.seed)
rd=lambda f:cv2.imread(f)[...,::-1].copy()
clear=sorted(glob.glob(D+'clear/*.png'));hazy=sorted(glob.glob(D+'rtts/*'))
sh=random.Random(123);sh.shuffle(clear);sh.shuffle(hazy);vc,clear=clear[:80],clear[80:];hazy=hazy[200:]   # hazy[:200] is held out for testing
def small(f,L=480):
    x=rd(f);s=L/max(x.shape[:2]);return cv2.resize(x,None,fx=s,fy=s,interpolation=cv2.INTER_AREA) if s<1 else x
clear=[small(f) for f in clear];hazy=[z for z in (small(f) for f in hazy) if min(z.shape[:2])>=192]
def dc(x):
    t,A=dcp_estimate(x.astype(np.float32)/255);return t,A
hz=[]
cf=HERE+'/dcp_cache.pt'
if os.path.exists(cf):hz=torch.load(cf,weights_only=False)
else:
    hz=[dc(z) for z in hazy];hz=[((t*255).astype(np.uint8),A) for t,A in hz];torch.save(hz,cf)
def crop(x,s,g,extra=None):
    """random-scale square crop"""
    h,w=x.shape[:2];k=int(g.uniform(s,min(h,w)+1));y0,x0=int(g.integers(0,h-k+1)),int(g.integers(0,w-k+1));f=g.random()<.5;o=[]
    for z in [x]+(extra or []):
        z=cv2.resize(z[y0:y0+k,x0:x0+k],(s,s),interpolation=cv2.INTER_AREA);o.append((z[:,::-1] if f else z).astype(np.float32)/255)
    return o
def rehaze_params(g):
    if g.random()<.5 and 'transfer' not in off:   # haze borrowed from a real hazy photograph
        j=int(g.integers(len(hazy)));tt=hz[j][0].astype(np.float32)/255;h,w=tt.shape;k=int(g.uniform(.6,1)*min(h,w));y,x=int(g.integers(0,h-k+1)),int(g.integers(0,w-k+1))
        d=-np.log(cv2.GaussianBlur(tt[y:y+k,x:x+k],(0,0),k/64).clip(.05,1));A=hz[j][1];A=A.mean()+(A-A.mean())*g.uniform(.5,1.3)
        return dict(b=g.uniform(.6,1.3),A=np.clip(A,.4,1).astype(np.float32),nu=False,seed=0,d=d[:,::-1].copy() if g.random()<.5 else d)
    A=g.uniform(.6,1.)+g.normal(0,.035,3);return dict(b=g.uniform(.2,2.6),A=np.clip(A,.5,1).astype(np.float32),nu=g.random()<.35,seed=int(g.integers(1<<31)))
def scene_depth(Y,g):
    """procedural depth: vertical ramp + dark-channel cue + smooth field, snapped to image edges"""
    s=Y.shape[0];yy,xx=np.mgrid[0:s,0:s].astype(np.float32)/s;w=g.dirichlet((1.5,1.2,1.))
    k=int(g.integers(2,5));n=cv2.resize(g.random((k,k)).astype(np.float32),(s,s),interpolation=cv2.INTER_CUBIC)
    dk=cv2.erode(Y.min(2),np.ones((9,9)));dk=dk/(dk.max()+1e-3);d=w[0]*(1-yy)+w[1]*dk+w[2]*n
    gr=cv2.cvtColor(Y,cv2.COLOR_RGB2GRAY)
    if g.random()<.7:
        from dcp import guided as G;d=G(gr,d.astype(np.float32),16,1e-3)
    d=(d-d.min())/(d.max()-d.min()+1e-3);lo=g.uniform(0,.5);return (lo+(1-lo)*d).astype(np.float32)
def rehaze(Y,d,h):
    b=h['b'];m=1
    if 'd' in h:
        from dcp import guided as G;s_=Y.shape[0];d=G(cv2.cvtColor(Y,cv2.COLOR_RGB2GRAY),cv2.resize(h['d'],(s_,s_)),s_//16,1e-3).clip(0)
    if h['nu']:
        q=np.random.default_rng(h['seed']);k=int(q.integers(3,7));m=cv2.resize(q.uniform(.2,1.6,(k,k)).astype(np.float32),Y.shape[:2],interpolation=cv2.INTER_CUBIC).clip(.05,2)
    t=np.exp(-b*d*m).clip(.05,1).astype(np.float32);X=Y*t[...,None]+h['A']*(1-t[...,None]);return X.clip(0,1),t
to=lambda l:torch.from_numpy(np.stack(l)).permute(0,3,1,2).contiguous()
def batch(g):
    B=a.bs;Y=[crop(clear[int(g.integers(len(clear)))],a.crop,g)[0] for _ in range(B)];Hz=[rehaze_params(g) for _ in range(B)]
    dep=[scene_depth(y,g) for y in Y];X,t,A=[],[],[]
    for v in(0,1):
        for i in range(B):
            h=Hz[(i+v)%B];x,tt=rehaze(Y[i],dep[i],h);x=(x+g.normal(0,.004,x.shape)).clip(0,1).astype(np.float32);X.append(x);t.append(tt[...,None]);A.append(h['A'])
    R,Rt,RA=[],[],[]
    for _ in range(B):
        j=int(g.integers(len(hazy)));x,tt=crop(hazy[j],a.crop,g,[hz[j][0]]);R.append(x);Rt.append(tt[...,None]);RA.append(hz[j][1])
    U=[crop(clear[int(g.integers(len(clear)))],a.crop,g)[0] for _ in range(B)]
    return to(Y),to(X),to(t),torch.tensor(np.stack(A))[...,None,None],to(R),to(Rt),torch.tensor(np.stack(RA))[...,None,None],to(U)
def ssim(x,y):
    m=lambda z:F.avg_pool2d(z,7,1);a_,b_=m(x),m(y);vx=m(x*x)-a_*a_;vy=m(y*y)-b_*b_;c=m(x*y)-a_*b_
    return (((2*a_*b_+1e-4)*(2*c+9e-4))/((a_*a_+b_*b_+1e-4)*(vx+vy+9e-4))).mean()
def nce(p,q,tau=.1):
    l=F.normalize(p,dim=1)@F.normalize(q,dim=1).T/tau;i=torch.arange(len(p));return .5*(F.cross_entropy(l,i)+F.cross_entropy(l.T,i))
W=dict(rec=1.,ssim=.2,phy=.5,dcp=.5,con=.05,cfd=.1)
class _V:pass
vg=np.random.default_rng(7);V=[]
for f in vc:
    y=crop(small(f),256,vg)[0];h=rehaze_params(vg);V.append((y,rehaze(y,scene_depth(y,vg),h)[0].astype(np.float32)))
VY,VX=to([v[0] for v in V]),to([v[1] for v in V])
cfg=dict(residual='residual' not in off,style='style' not in off);M=SSZSDRL(**cfg).to(memory_format=torch.channels_last)
import copy
E=copy.deepcopy(M).eval()   # exponential moving average of the weights, used for validation and testing
opt=torch.optim.AdamW(M.parameters(),a.lr,betas=(.9,.99),weight_decay=1e-4);sch=torch.optim.lr_scheduler.OneCycleLR(opt,a.lr,total_steps=a.iters,pct_start=.05,final_div_factor=100)
out=HERE+f'/runs/{a.name}_s{a.seed}/';os.makedirs(out,exist_ok=True);log=open(out+'log.jsonl','w');best=-1;t0=time.time();ac={}
def validate():
    with torch.no_grad():P=torch.cat([E(VX[i:i+8])['y'].clamp(0,1) for i in range(0,len(VX),8)])
    return (-10*torch.log10(((P-VY)**2).mean((1,2,3)))).mean().item()
import threading,queue
Q=queue.Queue(6)
def feed():
    for _ in range(a.iters):Q.put(batch(rg))
threading.Thread(target=feed,daemon=True).start()
for it in range(a.iters):
    Y,X,t,A,R,Rt,RA,U=Q.get();B=a.bs;xx=torch.cat((X,R,U)).to(memory_format=torch.channels_last)
    with torch.autocast('cpu',torch.bfloat16):o=M(xx)
    o={q:v.float() for q,v in o.items()};k=2*B;YY=torch.cat((Y,Y));L={}
    L['rec']=(o['y'][:k]-YY).abs().mean()+.25*(o['y'][3*B:]-U).abs().mean();L['ssim']=1-ssim(o['y'][:k],YY)
    if 'phy' not in off:L['phy']=(o['t'][:k]-t).abs().mean()+.5*(o['A'][:k]-A).abs().mean()+.25*(1-o['t'][3*B:]).mean()
    if 'dcp' not in off:
        sky=((R-RA).abs().amax(1,keepdim=True)>.1).float();L['dcp']=(sky*(o['t'][k:3*B]-Rt)**2).sum()/(sky.sum()+1)+.5*((o['A'][k:3*B]-RA)**2).mean()
    if 'con' not in off:
        c=M.pc(o['C']);s=M.ps(o['v']);ix=(torch.arange(B)-1)%B   # view 2 of scene i carries haze i+1
        L['con']=nce(c[:B],c[B:k])+nce(s[:B],s[B:k][ix])
    if 'cfd' not in off:
        lam=.3*(2/(1+math.exp(-10*it/a.iters))-1);z=M.cfd(GRL.apply(o['C'],lam)).squeeze(1);dom=torch.cat((torch.zeros(3*B),torch.ones(B)))
        L['cfd']=F.binary_cross_entropy_with_logits(z,dom,pos_weight=torch.tensor(3.))
    l=sum(W[q]*v for q,v in L.items());opt.zero_grad();l.backward();torch.nn.utils.clip_grad_norm_(M.parameters(),1.);opt.step();sch.step()
    with torch.no_grad():
        dcy=min(.998,(1+it)/(10+it))
        for pe,pm in zip(E.parameters(),M.parameters()):pe.lerp_(pm,1-dcy)
    for q,v in L.items():ac.setdefault(q,[]).append(v.item())
    if (it+1)%250==0:
        r=dict(it=it+1,s=round(time.time()-t0),val=round(validate(),3),**{q:round(float(np.mean(v)),4) for q,v in ac.items()});ac={};print(r,flush=True);log.write(json.dumps(r)+'\n');log.flush()
        if r['val']>best:best=r['val'];torch.save(dict(m=E.state_dict(),cfg=cfg,it=it+1),out+'best.pt')
torch.save(dict(m=E.state_dict(),cfg=cfg,it=a.iters),out+'last.pt');print('done',best)
