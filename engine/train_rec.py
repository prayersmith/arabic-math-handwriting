import csv,json,numpy as np,pickle
from features import feat
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
csv.field_size_limit(10**9)
rows=list(csv.DictReader(open('samples.csv',encoding='utf-8')))
F=[];Y=[];W=[]
for r in rows:
    st=[s for s in json.loads(r['strokes_json']) if len(s)]
    if not st: continue
    F.append(feat(st));Y.append(r['sym_cp']);W.append(r['writer'])
F=np.array(F);Y=np.array(Y);W=np.array(W)
mk=lambda:make_pipeline(StandardScaler(),PCA(120,random_state=0),SVC(C=10,gamma='scale',probability=True,random_state=0))
ws=sorted(set(W));te=np.isin(W,ws[::5])
m=mk().fit(F[~te],Y[~te]);print('held-out-writer top1',(m.predict(F[te])==Y[te]).mean().round(3),te.sum())
pickle.dump(mk().fit(F,Y),open('rec.pkl','wb'))
