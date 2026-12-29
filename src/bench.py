from datasets import *
import time,hashlib
def write(file,rows):
 with open(file,'w',encoding='utf-8-sig',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
def run(rgb):
 times=[]
 for _ in range(3):
  s=time.perf_counter();p=baseline(rgb);a=time.perf_counter()
  r=restore(p.original,p.final);b=time.perf_counter()
  f=refine(rgb,p.final,r);c=time.perf_counter()
  times.append([a-s,b-s,c-s,c-b])
 q=p.final
 assert not ((q&~f)|(f&~r)|(r&~p.original)).any()
 return dict(Z=p.original,P=p.screened,Q=q,R=r),f,np.median(times,axis=0)*1000
def metrics(m,g):
 tp=int((m&g).sum());fp=int(m.sum())-tp;fn=int(g.sum())-tp
 return dict(TP=tp,FP=fp,FN=fn,Precision=100*tp/max(1,tp+fp),Recall=100*tp/max(1,tp+fn),F1=200*tp/max(1,2*tp+fp+fn))
def bench(iterator,file):
 pages=[];times=[];symbols=[];examples=[]
 run(np.full((300,450,3),240,'uint8'))
 for group,index,rgb,gold,ids in iterator:
  M,f,t=run(rgb);M['R+']=f
  key=dict(group=group,page=index)
  times.append(dict(**key,Q=t[0],R=t[1],plus=t[2],extra=t[3]))
  if isinstance(ids,str):
   assert hashlib.sha256((255*(~M['Q']).astype('uint8')).tobytes()).hexdigest()==ids
   n,lab,st,_=cv.connectedComponentsWithStats(gold.astype('uint8'),connectivity=8)
   small=st[:,4]<=64;small[0]=False
   for name,m in M.items():
    hits=np.bincount(lab[m],minlength=n)
    pages.append(dict(**key,method=name,**metrics(m,gold),small=int(small.sum()),covered=int((small&(2*hits>=st[:,4])).sum())))
   for cut,mask,c,d,s in features(rgb,M['Q'],M['R']):
    y,x=np.where(mask)
    examples.append(dict(**key,x=int(x.mean())+cut[1].start,y=int(y.mean())+cut[0].start,area=mask.sum(),true=gold[cut][mask].sum(),kept=int(f[cut][mask].sum()),contrast=c,relative=d,ring=s))
  else:
   from measure import assess
   for name,m in M.items():
    pages.append(dict(**key,method=name,**metrics(m,gold)))
   symbols.extend(assess(group,index,ids,gold,M))
  if group=='exam' or (group=='strong' and index==0):
   Path('outputs').mkdir(exist_ok=True)
   np.savez_compressed('outputs/%s_%s.npz'%(group,index),rgb=rgb,ids=ids,gold=gold,**M)
 write(file+'_pages.csv',pages);write(file+'_time.csv',times)
 if symbols:write(file+'_symbols.csv',symbols)
 if examples:write('candidates.csv',examples)
 print(file,len(pages),len(symbols),flush=True)
if __name__=='__main__':bench(real(),'real')
