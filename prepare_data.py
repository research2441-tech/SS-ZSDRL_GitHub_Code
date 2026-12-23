import os
ROOT=os.environ.get('DEHAZE_ROOT',os.path.abspath('workspace'));HERE=os.path.dirname(os.path.abspath(__file__))
import cv2,glob,os,random,zipfile,numpy as np,concurrent.futures as cf,subprocess
D=ROOT+'/data/';R=D+'raw/'
def fit(im,L,m=16):
    h,w=im.shape[:2];s=min(1,L/max(h,w))
    if s<1: im=cv2.resize(im,(round(w*s),round(h*s)),interpolation=cv2.INTER_AREA)
    h,w=im.shape[:2];H,W=h//m*m,w//m*m;a,b=(h-H)//2,(w-W)//2
    return im[a:a+H,b:b+W]
def pairs():
    P={}
    P['SOTS-out']=[(h,R+'SOTS/SOTS/outdoor/gt/'+os.path.basename(h).split('_')[0]+'.png') for h in sorted(glob.glob(R+'SOTS/SOTS/outdoor/hazy/*'))]
    P['SOTS-in']=[(h,R+'SOTS/SOTS/indoor/gt/'+os.path.basename(h).split('_')[0]+'.png') for h in sorted(glob.glob(R+'SOTS/SOTS/indoor/hazy/*'))]
    for n,d in (('I-HAZE','I-HAZE/# I-HAZY NTIRE 2018'),('O-HAZE','O-HAZE/# O-HAZY NTIRE 2018'),('Dense-Haze','Dense_Haze_NTIRE19')):
        P[n]=[(h,h.replace('/hazy/','/GT/').replace('_hazy','_GT')) for h in sorted(glob.glob(R+d+'/hazy/*'))]
    P['NH-HAZE']=[(h,h.replace('_hazy','_GT')) for h in sorted(glob.glob(R+'NH-HAZE/NH-HAZE/*_hazy.png'))]
    return P
def do(a):
    n,h,g=a;o=D+f'test/{n}/';b=os.path.splitext(os.path.basename(h))[0]
    H=cv2.imread(h);G=cv2.imread(g)
    if H.shape!=G.shape:
        dy,dx=(G.shape[0]-H.shape[0])//2,(G.shape[1]-H.shape[1])//2; G=G[dy:dy+H.shape[0],dx:dx+H.shape[1]]
    assert H.shape==G.shape,(h,H.shape,G.shape)
    cv2.imwrite(o+'hazy/'+b+'.png',fit(H,640));cv2.imwrite(o+'gt/'+b+'.png',fit(G,640))
def dh(im):
    g=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(17,16),interpolation=cv2.INTER_AREA);return (g[:,1:]>g[:,:-1]).ravel()
if __name__=='__main__':
    random.seed(0);P=pairs();J=[]
    for n,p in P.items():
        print(n,len(p));[os.makedirs(D+f'test/{n}/{x}',exist_ok=True) for x in('hazy','gt')];J+=[(n,*q) for q in p]
    with cf.ProcessPoolExecutor(2) as ex:list(ex.map(do,J))
    # clear training images, near-duplicates of SOTS removed
    T=np.array([dh(cv2.imread(f)) for f in sorted(glob.glob(D+'test/SOTS-out/gt/*'))])
    z=zipfile.ZipFile(D+'GT_unique.zip');N=[x for x in z.namelist() if x.endswith('.jpg')];random.shuffle(N)
    os.makedirs(D+'clear',exist_ok=True);k=dup=0
    for x in N:
        im=cv2.imdecode(np.frombuffer(z.read(x),np.uint8),1);d=(T!=dh(im)).sum(1).min()
        if d<40: dup+=1;continue
        im=fit(im,480)
        if min(im.shape[:2])<256: continue
        cv2.imwrite(D+'clear/'+os.path.basename(x)[:-4]+'.png',im);k+=1
        if k==3000:break
    print('clear',k,'dups skipped',dup)
