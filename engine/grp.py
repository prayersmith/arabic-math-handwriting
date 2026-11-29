import json,numpy as np,random,warnings;warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.model_selection import GroupKFold
def sf(a):
    p=a[:,:2];return p[:,0].min(),p[:,1].min(),p[:,0].max(),p[:,1].max()
def pf(a,b):
    ax0,ay0,ax1,ay1=sf(a);bx0,by0,bx1,by1=sf(b)
    aw,ah,bw,bh=[max(v,0.005) for v in (ax1-ax0,ay1-ay0,bx1-bx0,by1-by0)]
    ov=min(ax1,bx1)-max(ax0,bx0)
    return [ov/min(aw,bw),(max(ax0,bx0)-min(ax1,bx1))/max(aw,bw),(ay0+ay1-by0-by1)/2/max(ah,bh),
      np.log(aw/bw),np.log(ah/bh),np.log(aw*ah/(bw*bh)),np.hypot(*(a[-1,:2]-b[0,:2]))/max(aw,ah,bw,bh),
      (a[:,0].mean()-b[:,0].mean())/max(aw,bw)]
recs=json.load(open('/mnt/user-data/uploads/Downloads/expressions.json'))
al={o['id']:o for o in json.load(open('align_out.json'))}
X=[];y=[];g=[];E={}
for gi,r in enumerate(recs):
    st=[np.array(s,dtype=float) for s in json.loads(r['strokes']) if len(s)]
    sid=np.zeros(len(st),int)
    for k,(i,j) in enumerate(al[r['id']]['segs']): sid[i:j]=k
    E[gi]=(len(X),len(st)-1)
    for i in range(len(st)-1):
        X.append(pf(st[i],st[i+1]));y.append(int(sid[i]==sid[i+1]));g.append(gi)
X=np.array(X);y=np.array(y);g=np.array(g)
print('real pairs',len(y),'same-symbol share',y.mean().round(3))
def score(pred):
    ok=cnt=0
    for gi,(s,n) in E.items():
        p=pred[s:s+n];t=y[s:s+n]
        ok+=(p==t).all();cnt+=((p==0).sum()==(t==0).sum())
    return ok/len(E),cnt/len(E),(pred==y).mean()
# A: synthetic-only
import seg
ex=seg.build(14)
Xs,ys,_=seg.pairs(ex,False)
mA=H(max_iter=200).fit(Xs,ys);pA=mA.predict(X)
print('A synthetic-only: exact %.2f  symbol-count %.2f  pair-acc %.3f'%score(pA))
gk=GroupKFold(5);pB=np.zeros(len(y),int);pC=np.zeros(len(y),int)
for tr,te in gk.split(X,y,g):
    pB[te]=H(max_iter=150,max_depth=3,learning_rate=0.08).fit(X[tr],y[tr]).predict(X[te])
    Xc=np.vstack([Xs,X[tr]]);yc=np.concatenate([ys,y[tr]]);w=np.concatenate([np.ones(len(ys)),np.full(len(tr),8.0)])
    pC[te]=H(max_iter=200).fit(Xc,yc,sample_weight=w).predict(X[te])
print('B real-only CV : exact %.2f  symbol-count %.2f  pair-acc %.3f'%score(pB))
print('C synth+real CV: exact %.2f  symbol-count %.2f  pair-acc %.3f'%score(pC))
