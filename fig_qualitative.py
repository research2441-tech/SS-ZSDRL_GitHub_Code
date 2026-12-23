import os
ROOT=os.environ.get('DEHAZE_ROOT',os.path.abspath('workspace'));HERE=os.path.dirname(os.path.abspath(__file__))
import sys,cv2,numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt;from matplotlib.patches import Rectangle
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'pdf.fonttype':42})
O=HERE+'/outputs/';D=ROOT+'/data/';rd=lambda f:cv2.imread(f)[...,::-1]
def grid(rows,meth,out,zoom=True,W=7.2,ar=.72,ours='full_s0',note=None):
    """rows: (label,set,image stem,(cx,cy,frac) of the zoomed square)"""
    n=len(meth);w=W/n;h=w*ar+(w*.5 if zoom else 0)+.03;fig=plt.figure(figsize=(W,h*len(rows)+.17));H=h*len(rows)+.17;g=.004
    for r,(lab,s,st,z) in enumerate(rows):
        for c,(m,t) in enumerate(meth):
            if m=='GT':
                im=rd(D+f'test/{s}/gt/{st}.png') if s!='RTTS' else None
            else:im=rd(O+f'{m}/{s}/{st}.png')
            y0=1-(.17+h*r+w*ar)/H
            if im is None:continue
            a=fig.add_axes([c/n+g/2,y0,1/n-g,w*ar/H]);k=im.shape[1]*ar;q=im
            hh=min(im.shape[0],int(im.shape[1]*ar));ww=min(im.shape[1],int(im.shape[0]/ar));ox=(im.shape[1]-ww)//2;oy=(im.shape[0]-hh)//2;q=im[oy:oy+hh,ox:ox+ww]
            a.imshow(q,interpolation='lanczos');a.axis('off')
            if r==0:a.set_title(t,fontsize=7 if n<9 else 6.2,pad=2,fontweight='bold' if m==ours else 'normal')
            if c==0:a.text(.03,.95,lab,transform=a.transAxes,va='top',fontsize=6.5,color='w',bbox=dict(fc='k',ec='none',alpha=.65,pad=1.2))
            if zoom:
                f=z[2];zw=int(ww*f);zh=int(zw*.5);x=int(z[0]*ww-zw/2);y=int(z[1]*hh-zh/2);x=max(0,min(x,ww-zw));y=max(0,min(y,hh-zh))
                a.add_patch(Rectangle((x,y),zw,zh,fill=False,ec='#FFD21F',lw=.9));b=fig.add_axes([c/n+g/2,y0-(w*.49)/H,1/n-g,w*.48/H]);b.imshow(q[y:y+zh,x:x+zw],interpolation='lanczos',aspect='auto');b.set_xticks([]);b.set_yticks([]);[sp.set_color('#D9A800') for sp in b.spines.values()]
    fig.savefig(out+'.pdf',dpi=300);fig.savefig(out+'.png',dpi=170);plt.close(fig)
def sheet(s,meth,out,k=12,off=0):
    import glob,os;f=sorted(glob.glob(O+f'{meth[0]}/{s}/*.png'))[off:off+k];R=[]
    for p in f:
        st=os.path.basename(p);A=[cv2.resize(rd(O+f'{m}/{s}/{st}') if m!='GT' else rd(D+f'test/{s}/gt/{st}'),(200,140)) for m in meth];A[0]=A[0].copy();cv2.putText(A[0],st[:14],(3,14),0,.45,(255,0,0),1);R.append(np.concatenate(A,1))
    cv2.imwrite(out,np.concatenate(R)[...,::-1])
