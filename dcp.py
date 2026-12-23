import cv2,numpy as np
def box(a,r): return cv2.blur(a,(2*r+1,2*r+1),borderType=cv2.BORDER_REFLECT)
def guided(g,p,r=40,e=1e-3):
    mg,mp=box(g,r),box(p,r);a=(box(g*p,r)-mg*mp)/(box(g*g,r)-mg*mg+e);b=mp-a*mg
    return box(a,r)*g+box(b,r)
def dark(I,w=15): return cv2.erode(I.min(2),np.ones((w,w),np.uint8))
def dcp_estimate(I,w=15,om=.95):
    """I: HxWx3 float32 RGB in [0,1]; returns refined transmission and air light"""
    I=I.astype(np.float32);d=dark(I,w).ravel();n=max(1,d.size//1000)
    A=I.reshape(-1,3)[np.argpartition(d,-n)[-n:]].mean(0)
    t=1-om*dark(I/A,w);g=cv2.cvtColor(I,cv2.COLOR_RGB2GRAY)
    return np.clip(guided(g,t),0.05,1).astype(np.float32),A.astype(np.float32)
def dcp(I):
    t,A=dcp_estimate(I);return np.clip((I-A)/np.maximum(t,.1)[...,None]+A,0,1)
