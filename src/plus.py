# SPDX-License-Identifier: AGPL-3.0-only
from protect_r import *
def features(rgb,q,r):
    if np.array_equal(q,r):return
    g=cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
    n,L,stats,_=cv.connectedComponentsWithStats((r&~q).astype('uint8'),connectivity=8)
    for k,(x,y,w,h,area) in enumerate(stats[1:],1):
        pad=max(10,3*max(w,h))
        cut=np.s_[max(0,y-pad):y+h+pad,max(0,x-pad):x+w+pad]
        a=g[cut];mask=L[cut]==k
        ink=a[q[cut]]; paper=a[~r[cut]]
        if not ink.size or not paper.size:continue
        bg=np.percentile(paper,75)
        fg=np.median(ink)
        dot=a[mask].mean()
        ring=(cv.dilate(mask.astype('uint8'),np.ones((3,3),np.uint8))>0)&~r[cut]
        contrast=(bg-dot)/max(1,bg)
        rel=(bg-dot)/max(1,bg-fg)
        surround=(bg-a[ring].mean())/max(1,bg-dot) if ring.any() else 0.
        yield cut,mask,contrast,rel,surround

def refine(rgb,q,r):
    """Keep only spatial candidates with a compact local brightness dip."""
    out=q.copy()
    for cut,mask,c,d,s in features(rgb,q,r):
        if c>=.12 and .55<=d<=.95 and .36<=s<=.72:
            out[cut][mask]=True
    return out

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('image');ap.add_argument('out',type=Path)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rgb=read(a.image);p=baseline(rgb);r=restore(p.original,p.final)
    for k,m in [('Z',p.original),('P',p.screened),('Q',p.final),('R',r),('Rplus',refine(rgb,p.final,r))]:
        dst=a.out/(k+'.png')
        if dst.exists():raise FileExistsError(dst)
        save(dst,255*(~m).astype('uint8'))
