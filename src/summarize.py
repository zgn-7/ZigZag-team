from bench import *
from statistics import mean
def readc(n):return list(csv.DictReader(open(n+'.csv',encoding='utf-8-sig')))
def total(a,k):return sum(int(r[k]) for r in a)
def avg(a,k):return round(mean(float(r[k]) for r in a),6)
pages=readc('test_pages')+readc('real_pages')
times=readc('real_time')+readc('test_time')
syms=readc('test_symbols')
by={(r['group'],r['page'],r['id'],r['method']):r for r in syms}
def val(r,m,k='half'):return int(by[r['group'],r['page'],r['id'],m][k])
out=[];timer=[]
for key in ['clean','shadow','light','strong','new','holdout','exam','dev40','2013','all56']:
 groups={'dev40':['2016','2017','2018'],'all56':['2013','2016','2017','2018']}.get(key,[key])
 a=[r for r in times if r['group'] in groups]
 timer.append(dict(group=key,**{k:avg(a,k) for k in ['Q','R','plus','extra']}))
 for m in ['Z','P','Q','R','R+']:
  b=[r for r in pages if r['group'] in groups and r['method']==m]
  s=[r for r in syms if r['group'] in groups and r['method']==m]
  p=[r for r in s if int(r['kind'])>0];neg=[r for r in s if int(r['kind'])<0]
  miss=[r for r in neg if not val(r,'Q')]
  row=dict(group=key,method=m,n=len(b),**{k:avg(b,k) for k in ['Precision','Recall','F1']},**{k:total(b,k) for k in ['TP','FP','FN']},small=total(b,'small') if not s else '',covered=total(b,'covered') if not s else '',symbols=len(p),**{k:total(p,k) for k in ['half','high','full','structure','merge']},noise=len(neg),retained=total(neg,'half'),clearedQ=len(miss),back=total(miss,'half'),**{k:total([r for r in p if int(r['kind'])==i],'half') for i,k in enumerate(['dot','comma','colon'],1)})
  out.append(row)
  if m in ['R','R+','Q'] and key not in ('light','shadow','clean'):print(key,m,*[row[k] for k in 'F1 TP FP half high full structure merge retained clearedQ back dot comma colon'.split()])
write('summary.csv',out);write('speed.csv',timer)
print(timer[-1])
for r in syms:
 if r['method']=='R+' and r['group']=='exam' and (val(r,'Q')!=val(r,'R') or val(r,'R')!=val(r,'R+')):
  print(*[r[k] for k in ['page','id','x','y','size']],*[val(r,k,'hits') for k in ['Z','Q','R','R+']])
