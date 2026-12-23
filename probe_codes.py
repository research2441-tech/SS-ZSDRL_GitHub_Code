import sys,glob,random,json,cv2,numpy as np,torch
_a=sys.argv[1:];sys.argv=['train.py','dis','--iters','1'];src=open('train.py').read().split('cfg=dict(')[0];exec(src)
from sklearn.linear_model import RidgeCV;from sklearn.model_selection import GroupKFold;from sklearn.pipeline import make_pipeline;from sklearn.preprocessing import StandardScaler
import model;torch.set_grad_enabled(False);out={}
g=np.random.default_rng(11);S=[]
for f in vc[:60]:
    y=crop(small(f),256,g)[0];d=scene_depth(y,g);S.append([rehaze(y,d,dict(b=b,A=np.full(3,A,np.float32),nu=False))+(A,) for b in (.3,.8,1.3,1.8,2.3) for A in (.7,.95)])
X=to([s[0].astype(np.float32) for q in S for s in q]);dens=np.array([(-np.log(s[1])).mean() for q in S for s in q]);AA=np.array([s[2] for q in S for s in q]);sc=np.repeat(np.arange(60),10)
for ck in _a:
    m=model.load(ck);C,V=[],[]
    for i in range(0,len(X),10):
        o=m(X[i:i+10]);C.append(F.normalize(m.pc(o['C']),dim=1));V.append(o['v'])
        
    P=torch.cat(C).numpy();V=torch.cat(V).numpy()
    G=torch.cat([m(X[i:i+10])['C'].mean((2,3)) for i in range(0,len(X),10)]).numpy()
    r={}
    for n,z in (('content',P),('content_pooled',G),('haze',V)):
        for t,yy in (('density',dens),('airlight',AA)):
            pr=np.zeros(len(yy))
            for tr,te in GroupKFold(5).split(z,groups=sc):pr[te]=make_pipeline(StandardScaler(),RidgeCV(np.logspace(-3,4,15))).fit(z[tr],yy[tr]).predict(z[te])
            r[f'{n}_R2_{t}']=1-((yy-pr)**2).sum()/((yy-yy.mean())**2).sum()
        q=z/np.linalg.norm(z,axis=1,keepdims=True);s=q@q.T
        # retrieval: query at one haze setting, gallery = the 60 scenes at another
        h=np.tile(np.arange(10),60);ac=[]
        for a_ in range(10):
            for b_ in range(10):
                if a_!=b_:ac.append((s[np.ix_(h==a_,h==b_)].argmax(1)==np.arange(60)).mean())
        r[n+'_scene_top1']=float(np.mean(ac))
    out[ck]=r;print(ck,{k:round(v,3) for k,v in r.items()});np.savez('dis_'+ck.split('/')[-2]+'.npz',P=P,V=V,G=G,dens=dens,AA=AA,sc=sc)
json.dump(out,open('results/disent.json','w'),indent=1)
