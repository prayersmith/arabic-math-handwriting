import numpy as np,time
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier
d=np.load('feats.npz');X,M,y,g,dev=d['X'],d['M'],d['y'],d['g'],d['dev']
Mn=M.copy()
Z=np.hstack([X,Mn])
gkf=GroupKFold(n_splits=5)
res={'svm':[],'et':[]};per=np.zeros(0)
import collections
cor=collections.Counter();tot=collections.Counter();confs=collections.Counter()
devc=collections.Counter();devt=collections.Counter()
t=time.time()
for tr,te in gkf.split(Z,y,g):
    sc=StandardScaler().fit(Z[tr]);A=sc.transform(Z[tr]);B=sc.transform(Z[te])
    pca=PCA(120,random_state=0).fit(A);Ap=pca.transform(A);Bp=pca.transform(B)
    m=SVC(C=10,gamma='scale').fit(Ap,y[tr]);p=m.predict(Bp)
    res['svm'].append((p==y[te]).mean())
    for yt,pp,dv in zip(y[te],p,dev[te]):
        tot[yt]+=1;cor[yt]+=(yt==pp);devt[dv]+=1;devc[dv]+=(yt==pp)
        if yt!=pp: confs[(yt,pp)]+=1
    et=ExtraTreesClassifier(400,n_jobs=-1,random_state=0).fit(Z[tr],y[tr])
    res['et'].append((et.predict(Z[te])==y[te]).mean())
    print('fold',res['svm'][-1],res['et'][-1],round(time.time()-t))
print({k:(round(np.mean(v),3),round(np.std(v),3)) for k,v in res.items()})
print('by device',{k:round(devc[k]/devt[k],3) for k in devt},dict(devt))
acc={s:cor[s]/tot[s] for s in tot}
low=sorted(acc.items(),key=lambda x:x[1])[:15]
print('worst',[(chr(int(s[2:],16)),round(a,2)) for s,a in low])
print('confusions',[(chr(int(a[2:],16))+'→'+chr(int(b[2:],16)),n) for (a,b),n in confs.most_common(14)])
import json;json.dump({s:acc[s] for s in acc},open('acc.json','w'))
