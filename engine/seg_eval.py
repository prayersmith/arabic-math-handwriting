import json,numpy as np,collections
import seg
from seg import *
from sklearn.ensemble import HistGradientBoostingClassifier
E=json.load(open('/mnt/user-data/uploads/Downloads/expressions.json',encoding='utf-8'))
E.sort(key=lambda r:r['id'])
mywriter=E[0]['writer'];print('n',len(E),'writer',mywriter,'in training pool:',mywriter in seg.writers)
seg.writers=[w for w in seg.writers if w!=mywriter]
ex=build(14)
res={}
for use_time in (True,False):
    X,y,g=pairs(ex,use_time);m=HistGradientBoostingClassifier(max_iter=200).fit(X,y)
    rows=[];tot_ok=0
    for r in E:
        st=[np.array(s,dtype=float) for s in json.loads(r['strokes']) if len(s)]
        exp=len(r['label'].replace(' ',''))
        if len(st)<2: continue
        P=np.array([pairfeat(a,b,use_time) for a,b in zip(st,st[1:])]);same=m.predict(P)
        groups=1+int((same==0).sum())
        rows.append((r['label'],len(st),exp,groups));tot_ok+=groups==exp
    res[use_time]=rows
    print('\n== time+space' if use_time else '\n== space only','exact group count:',tot_ok,'/',len(rows))
    d=[g-e for _,_,e,g in rows];print('over-split(+)/under-split(-) distribution',sorted(collections.Counter(d).items()))
    print('mean |error|',np.mean(np.abs(d)).round(2))
    if use_time:
        for l,s,e,gp in rows:
            if gp!=e:print(' ',l,'strokes',s,'expected',e,'got',gp)
