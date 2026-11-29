import json,numpy as np
import seg
from seg import *
from sklearn.ensemble import HistGradientBoostingClassifier
E=json.load(open('/mnt/user-data/uploads/Downloads/expressions.json',encoding='utf-8'));E.sort(key=lambda r:r['id'])
seg.writers=[w for w in seg.writers if w!=E[0]['writer']]
ex=build(14)
for use_time in (False,True):
    X,y,g=pairs(ex,use_time);m=HistGradientBoostingClassifier(max_iter=200).fit(X,y)
    data=[]
    for r in E:
        st=[np.array(s,dtype=float) for s in json.loads(r['strokes']) if len(s)]
        if len(st)<2: continue
        p=m.predict_proba(np.array([pairfeat(a,b,use_time) for a,b in zip(st,st[1:])]))[:,1]
        data.append((len(r['label'].replace(' ','')),p))
    print('time' if use_time else 'space')
    for t in (0.5,0.6,0.7,0.8,0.85,0.9,0.95):
        ok=sum(1+int((p<t).sum())==e for e,p in data);err=np.mean([abs(1+int((p<t).sum())-e) for e,p in data])
        print(f' thr {t}: exact {ok}/{len(data)} mean|err| {err:.2f}')
