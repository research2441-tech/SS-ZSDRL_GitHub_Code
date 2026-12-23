import os
ROOT=os.environ.get('DEHAZE_ROOT',os.path.abspath('workspace'));HERE=os.path.dirname(os.path.abspath(__file__))
import sys,json,cv2,numpy as np,torch,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
sys.path.insert(0,HERE);import model,baselines as b
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7})
torch.set_grad_enabled(False);E=HERE+'/';z=np.load(E+'dis_full_s0.npz');J=json.load(open(E+'results/disent.json'))
def pca(x):x=x-x.mean(0);u,s,v=np.linalg.svd(x,full_matrices=False);return u[:,:2]*s[:2],(s**2/(s**2).sum())[:2]
fig=plt.figure(figsize=(7.2,2.35))
for k,(n,t,l) in enumerate((('V','haze code $\\mathbf{s}$','a'),('P','content code','b'))):
    a=fig.add_axes([.035+k*.17,.17,.14,.66]);p,e=pca(z[n]);h=a.scatter(p[:,0],p[:,1],c=z['dens'],s=3.5,cmap='viridis',vmin=0,vmax=z['dens'].max(),lw=0,rasterized=True)
    a.set_xticks([]);a.set_yticks([]);a.set_xlabel(f'PC1 ({e[0]*100:.0f}%)',labelpad=2);a.set_ylabel(f'PC2 ({e[1]*100:.0f}%)',labelpad=2);a.set_title(t,fontsize=7,loc='left',pad=3);a.text(-.12,1.1,l,transform=a.transAxes,fontweight='bold',fontsize=9)
c=fig.add_axes([.35,.17,.007,.66]);cb=fig.colorbar(h,cax=c);cb.set_label('mean optical depth',labelpad=1);cb.outline.set_visible(False);cb.ax.tick_params(length=2,pad=1,labelsize=6);cb.set_ticks([0,.5,1,1.5])
a=fig.add_axes([.455,.17,.2,.66]);F=[J[f'runs/full_s{s}/best.pt'] for s in range(3)]
G=[('scene\nretrieval',lambda q,n:q[n+'_scene_top1']),('optical\ndepth $R^2$',lambda q,n:max(0,q[n+'_R2_density'])),('air light\n$R^2$',lambda q,n:max(0,q[n+'_R2_airlight']))]
for i,(l,f) in enumerate(G):
    for j,(n,co,ht) in enumerate((('content','#1F5F99',''),('haze','#D9822B','///'))):
        v=[f(q,n) for q in F];x=i+(j-.5)*.36;a.bar(x,np.mean(v),.33,color=co,hatch=ht,ec='white',lw=.4,label=n+' code' if i==0 else None);a.scatter([x-.07,x,x+.07],v,s=5,c='k',zorder=3,lw=0)
a.set_xticks(range(3),[g[0] for g in G]);a.set_ylim(0,1.05);a.set_ylabel('score',labelpad=1);a.tick_params(length=2,pad=1.5);a.legend(frameon=False,fontsize=6.3,bbox_to_anchor=(1.02,1.0),loc='upper right',borderaxespad=0,handlelength=1.2);a.text(-.2,1.1,'c',transform=a.transAxes,fontweight='bold',fontsize=9);a.set_title('Probe scores, 3 runs',fontsize=7,loc='left',pad=3)
m=model.load(E+'runs/full_s0/best.pt');r=lambda f:cv2.resize(cv2.imread(f)[...,::-1].astype(np.float32)/255,(480,320))
im=[r(ROOT+'/data/rtts/'+f) for f in sys.argv[1:3]];o=[m(b.T(i)) for i in im];T=[]
for i in(0,1):
    q=o[1-i];d=-torch.log(o[i]['t']);R=(-torch.log(q['t'])).mean()/d.mean();t=torch.exp(-d*R);T.append(b.N(o[i]['y'].clamp(0,1)*t+q['A']*(1-t)))
for i in(0,1):
    for k,(q,l) in enumerate(((im[i],'hazy input'),(b.N(o[i]['y']),'dehazed'),(T[i],'haze exchanged'))):
        a=fig.add_axes([.675+k*.1085,.505-i*.375,.105,.36]);a.imshow(q[:,int(q.shape[1]*.5)-137:int(q.shape[1]*.5)+137] if i else q[:,40:314],aspect='auto');a.axis('off')
        if i==0:a.set_title(l,fontsize=7,pad=3)
        if i==0 and k==0:a.text(-.05,1.19,'d',transform=a.transAxes,fontweight='bold',fontsize=9)
fig.savefig('Fig3.pdf',dpi=300);fig.savefig('Fig3.png',dpi=200)
