from datasets import *
def exam():
 for i in range(12):
  a=np.load(DATA/('synthetic/exams/%02d.npz'%i))
  ink=a['alpha'];ids=a['ids']
  sd=[0,.85,1.3,1.65][i//3];noise=[0,4,8][i%3]
  y,x=np.indices(ids.shape)
  illum=1-[0,.32,.51][i%3]*np.exp(-((x-.28*y-110-38*i)/205)**2)
  page=(246-210*(ink/255.))*illum
  if sd:page=cv.GaussianBlur(page,(0,0),sd)
  gray=np.clip(np.round(page+np.random.default_rng(12600+i).normal(0,noise,ids.shape)),0,255).astype('uint8')
  gold=((ink>=128)|(ids>0))&(ids>=0)
  yield 'exam',i,cv.cvtColor(gray,cv.COLOR_GRAY2RGB),gold,ids
def assess(group,index,ids,gold,M):
 y,x=np.nonzero(ids);codes=ids[y,x]
 labs={};touch={}
 for name,m in M.items():
  n,l=cv.connectedComponents(m.astype('uint8'),connectivity=8)
  on=np.zeros(n,bool);on[l[gold&(ids==0)]]=True;on[0]=False
  touch[name]=on;labs[name]=l[y,x]
 for key in np.unique(codes):
  ii=codes==key;xs=x[ii];ys=y[ii];total=len(xs)
  typ=int(np.sign(key)*(abs(key)//100)) if group in ('new','holdout','exam') else (int(key)-1)%3+1
  if typ==3:
   vals=np.unique(ys);mid=vals[np.argmax(np.diff(vals))];top=ys<=mid
   assert np.diff(vals).max()>1
  for name in M:
   pix=labs[name][ii];cnt=int((pix>0).sum())
   merge=bool(touch[name][pix].any())
   def component(v):
    h=np.unique(v[v>0])
    return int(h[0]) if len(h)==1 and 2*(v>0).sum()>=len(v) else 0
   if typ==3:
    u,v=component(pix[top]),component(pix[~top])
    ok=u>0 and v>0 and u!=v
   else:ok=component(pix)>0
   yield dict(group=group,page=index,id=key,kind=typ,method=name,x=int(xs.mean()),y=int(ys.mean()),size=total,hits=cnt,half=int(2*cnt>=total),high=int(5*cnt>=4*total),full=int(cnt==total),structure=int(ok and not merge),merge=int(merge))
if __name__=='__main__':
 from bench import bench
 from itertools import chain
 bench(chain(old(),exam()),'test')
