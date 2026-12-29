"""Check experiment outputs from the repository root. Excludes time measurements."""
import csv
from pathlib import Path
root=Path(__file__).resolve().parent
def keyed(file,keys,cols):
    with file.open(encoding='utf-8-sig',newline='') as fp:
        rows=list(csv.DictReader(fp))
    d={tuple(r[k] for k in keys):tuple(r[c] for c in cols) for r in rows}
    if not rows or len(rows)!=len(d): raise ValueError(file)
    return d
def check(out,ref,keys,cols):
    a=keyed(root/'results'/out,keys.split(),cols.split())
    b=keyed(root/'reference'/ref,keys.split(),cols.split())
    diff=[k for k in a.keys()|b.keys() if a.get(k)!=b.get(k)]
    print(out,len(a),'rows;',len(diff),'mismatches',diff[:3])
    return len(diff)
errors=check('reproduced/per_image.csv','baseline_per_image.csv','dataset image method','tp fp fn tn')
for name in ['real_pages','test_pages','test_symbols','summary']:
    f=name+'.csv'
    with (root/'reference'/f).open(encoding='utf-8-sig') as fp:
        fields=next(csv.reader(fp))
    errors+=check('stages/'+f,f,{'test_symbols':'group page method id','summary':'group method'}.get(name,'group page method'),' '.join(k for k in fields if k not in ['Precision','Recall','F1']))
raise SystemExit(int(errors!=0))

