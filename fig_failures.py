import os
ROOT=os.environ.get('DEHAZE_ROOT',os.path.abspath('workspace'));HERE=os.path.dirname(os.path.abspath(__file__))
import sys,cv2,numpy as np,torch,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
sys.path.insert(0,HERE);import model,baselines as b;torch.set_grad_enabled(False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'pdf.fonttype':42})
m=model.load(HERE+'/runs/full_s0/best.pt');D=ROOT+'/data/'
R=[('dense',D+'test/Dense-Haze/hazy/%s.png'),('sky',D+'rtts/%s.png'),('colour cast',D+'test/O-HAZE/hazy/%s.png'),('patchy',D+'test/NH-HAZE/hazy/%s.png')];S=sys.argv[1:5]
fig=plt.figure(figsize=(3.5,2.42));H=.23
for r,((l,p),s) in enumerate(zip(R,S)):
    f=p%s;I=cv2.imread(f)[...,::-1].astype(np.float32)/255;h,w=I.shape[:2];I=I[:h//16*16,:w//16*16];o=m(b.T(I));G=cv2.imread(f.replace('/hazy/','/gt/'))[...,::-1] if '/hazy/' in f else None
    for c,q in enumerate((I,b.N(o['y']),o['t'][0,0].numpy(),G)):
        a=fig.add_axes([.055+c*.237,.935-H*(r+1),.232,H-.008]);a.set_xticks([]);a.set_yticks([]);[x.set_visible(False) for x in a.spines.values()]
        if q is None:a.text(.5,.5,'no reference',ha='center',va='center',fontsize=6.5,color='#555')
        else:
            H0,W0=q.shape[:2];hh=min(H0,int(W0*.68));y=(H0-hh)//2;a.imshow(q[y:y+hh],cmap='gray',vmin=0,vmax=1,aspect='auto')
        if r==0:a.set_title(('hazy','SS-ZSDRL','$\\hat t$','reference')[c],fontsize=7,pad=2)
        if c==0:a.set_ylabel(l,fontsize=6.5,labelpad=2)
fig.savefig('Fig4.pdf',dpi=300);fig.savefig('Fig4.png',dpi=220)
