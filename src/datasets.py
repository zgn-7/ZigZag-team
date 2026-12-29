from plus import *
import os,csv
DATA=ROOT.parents[1]/'data'
OUT=ROOT.parent/'results'/'stages'
OUT.mkdir(exist_ok=True,parents=True)
os.chdir(OUT)
cv.setNumThreads(1)
def cases():
 a=np.load(DATA/'synthetic/template.npz')
 for mode,sd,noise,shade in [('clean',0,0,0),('shadow',0,3,.52),('light',.85,5,.35),('strong',1.35,7,.35)]:
  for seed in range(5 if noise else 1):
   yield mode,seed,a['alpha'],a['ids'],sd,noise,shade
 for i in range(24):
  a=np.load(DATA/('synthetic/new/%02d.npz'%i))
  yield ('new' if i<12 else 'holdout'),100+i,a['alpha'],a['ids'],[.65,1.1,1.45,1.7][i%4],6,.38
def old():
 for group,seed,alpha,ids,sd,noise,shade in cases():
  illum=1-shade*np.exp(-((np.arange(alpha.shape[1])-430-seed%100*12)/230)**2)
  x=(244-207*(alpha/255.))*illum
  if sd:x=cv.GaussianBlur(x,(0,0),sd)
  x=np.clip(np.round(x+np.random.default_rng(42+seed).normal(0,noise,x.shape)),0,255).astype('uint8')
  yield group,seed,cv.cvtColor(x,cv.COLOR_GRAY2RGB),(alpha>=128)&(ids>=0),ids

def real():
 with (ROOT.parent/'reference/pages.csv').open(encoding='utf8') as fp:
  for rec in csv.DictReader(fp):
   year,i=rec['year'],rec['page']
   if year=='2013':
    root=DATA/'DIBCO2013'
    img=next((root/'OriginalImages').glob(i+'.*'));gt=root/'GTimages'/(i+'_estGT.tiff')
   else:
    root=DATA/'lite/02_supplement'/('DIBCO'+year)
    img=root/'img'/(i+'.bmp');gt=root/'gt'/(i+'_gt.bmp')
   yield year,i,read(img),read(gt,0)==0,rec['sha256']
