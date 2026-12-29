# SPDX-License-Identifier: AGPL-3.0-only
"""R: restore isolated, scale-compatible punctuation between nearby glyphs."""
from pathlib import Path
import cv2 as cv
import numpy as np
from zigzag_protect import Config,predict
ROOT=Path(__file__).resolve().parent
def baseline(rgb):
    return predict(rgb,Config(max_side=16,min_ratio=2),source=ROOT/'zigzag.py')

def restore(z,q,fixed=False,refined=True):
    """True = ink. Only whole Z components disjoint from Q can be added."""
    if z.dtype!=bool or q.dtype!=bool or z.shape!=q.shape or (q&~z).any():
        raise ValueError('Expected bool masks Q subset Z')
    # fixed controls scale only, independently of geometric refinement.
    n,labels,stats,centers=cv.connectedComponentsWithStats(z.astype('uint8'),8)
    # An anchor must still contain foreground in Q. Geometry comes from Z.
    kept=np.zeros(n,bool); kept[labels[q]]=True
    x,y,w,h,area=stats.T
    cx,cy=centers.T
    glyphs=np.flatnonzero(kept & (h>=7)&(h<=180)&(w<=(2.05 if refined else 1.3)*h)&(w>=.08*h)&(area>=(.135 if refined else .07)*h*h))
    tiny=(~kept)&(w<=48)&(h<=64)&(area<=900)&(area>=.28*w*h)
    tiny[0]=False
    accept=np.zeros(n,bool)
    if len(glyphs)<2 or not tiny.any():return q.copy()
    # Index possible anchors by horizontal coordinate.
    order=glyphs[np.argsort(cx[glyphs])]
    xs=cx[order]; bottom=y+h-1
    for k in np.flatnonzero(tiny):
        u,v=cx[k],cy[k]
        lo,hi=np.searchsorted(xs,[u-340,u+340])
        window=order[lo:hi]
        if window.size<2:continue
        H=h[window] if not fixed else 18.
        valid=(abs(cx[window]-u)<=(1.65 if refined else 1.1)*H)&(bottom[window]-v>=-.24*H)&(bottom[window]-v<=.85*H)
        ids=window[valid]
        if len(ids)<2:continue
        left=ids[x[ids]+w[ids]-1<u]; right=ids[x[ids]>u]
        if not len(left) or not len(right):continue
        l=left[np.argmax(x[left]+w[left])]; r=right[np.argmin(x[right])]
        scale=18. if fixed else (h[l]+h[r])/2.
        if min(h[l],h[r])<.57*max(h[l],h[r]) or abs(bottom[l]-bottom[r])>.22*scale:continue
        gapL=u-(x[l]+w[l]-1); gapR=x[r]-u
        if max(gapL,gapR)>.60*scale or abs(gapL-gapR)>.30*scale:continue
        if refined:
            # A third aligned glyph or an adjacent fused pair supports a text line.
            base=(bottom[l]+bottom[r])/2
            if abs(bottom[l]-bottom[r])>.14*scale or min(h[l],h[r])<.73*max(h[l],h[r]):continue
            aligned=window[(abs(bottom[window]-base)<=.14*scale)&(abs(h[window]-scale)<=.23*scale)&(abs(cx[window]-u)<3.0*scale)]
            if len(aligned)<3 and max(w[l],w[r])<1.02*scale:continue
            if min(gapL,gapR)<.07*scale or max(gapL,gapR)>.51*scale:continue
        if w[k]>.31*scale or h[k]>.42*scale or area[k]>.085*scale**2:continue
        level=((bottom[l]+bottom[r])/2.-v)/scale
        if (-.14 if not refined else -.12)<=level<=(.18 if not refined else .19):
            accept[k]=True
        elif .38<=level<=.79:
            # Upper colon dot must have an aligned lower partner.
            col=labels[max(0,int(v+.25*scale)):int(v+.81*scale)+1,
                       max(0,round(u-.09*scale)):round(u+.09*scale)+1]
            for j in np.unique(col):
                if j and abs(cx[j]-u)<=.12*scale and w[j]<=.31*scale and h[j]<=.32*scale and abs(cy[j]-(bottom[l]+bottom[r])/2)<=.19*scale:
                    accept[k]=True;break
    return q|accept[labels]

def read(path,flag=1):
    a=cv.imdecode(np.fromfile(path,np.uint8),flag)
    if a is None:raise ValueError(path)
    return cv.cvtColor(a,cv.COLOR_BGR2RGB) if flag else a
def save(path,img):
    cv.imencode('.png',img)[1].tofile(str(path))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('image');p.add_argument('out',type=Path)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    pred=baseline(read(a.image));r=restore(pred.original,pred.final)
    for key,m in [('Z',pred.original),('P',pred.screened),('Q',pred.final),('R',r)]:
        path=a.out/(key+'.png')
        if path.exists(): raise FileExistsError(path)
        save(path,255*(~m).astype('uint8'))

