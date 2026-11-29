import json,numpy as np,pickle,sys
from features import feat
clf=pickle.load(open('rec.pkl','rb'));classes=list(clf.classes_);ci={c:i for i,c in enumerate(classes)}
MAXS=6
def cps(label): return ['U+%04X'%ord(c) for c in label.replace(' ','')]
import itertools
def variants(label):
    toks=cps(label);runs=[];i=0
    while i<len(toks):
        if 0x660<=int(toks[i][2:],16)<=0x669:
            j=i
            while j<len(toks) and 0x660<=int(toks[j][2:],16)<=0x669: j+=1
            if j-i>=2: runs.append((i,j))
            i=j
        else: i+=1
    out=[]
    for mask in itertools.product([0,1],repeat=min(len(runs),4)):
        t=list(toks)
        for m,(a,b) in zip(mask,runs):
            if m: t[a:b]=t[a:b][::-1]
        out.append(t)
    return out
def align(st,label):
    best=None
    for toks in variants(label):
        r=align_t(st,toks)
        if r and (best is None or r[2]<best[2]): best=r
    return best
def align_t(st,toks):
    k=len(toks);n=len(st)
    if n<k: return None
    # cost[i][j] for segment strokes i..j-1 as token t computed lazily
    keys=[(i,j) for j in range(1,n+1) for i in range(max(0,j-MAXS),j)]
    P=np.log(clf.predict_proba(np.array([feat(st[i:j]) for i,j in keys]))+1e-6)
    cache=dict(zip(keys,P))
    def lp(i,j): return cache[(i,j)]
    INF=1e18
    D=np.full((k+1,n+1),INF);B=np.zeros((k+1,n+1),int);D[0,0]=0
    for t in range(1,k+1):
        tid=ci.get(toks[t-1])
        for j in range(t,n+1):
            for L in range(1,min(MAXS,j)+1):
                i=j-L
                if D[t-1,i]>=INF: continue
                c=-(lp(i,j)[tid] if tid is not None else -14)
                if D[t-1,i]+c<D[t,j]: D[t,j]=D[t-1,i]+c;B[t,j]=i
    if D[k,n]>=INF: return None
    segs=[];j=n
    for t in range(k,0,-1):
        i=B[t,j];segs.append((int(i),int(j)));j=int(i)
    segs=segs[::-1]
    conf=[]
    for t,(i,j) in enumerate(segs):
        p=np.exp(lp(i,j));tid=ci.get(toks[t])
        conf.append((float(p[tid]) if tid is not None else 0., classes[int(p.argmax())]==toks[t]))
    return segs,conf,D[k,n]/k
if __name__=='__main__':
    recs=json.load(open(sys.argv[1]));out=[]
    for r in recs:
        st=[np.array(s,dtype=float) for s in json.loads(r['strokes']) if len(s)]
        res=align(st,r['label'])
        if res is None: out.append(dict(id=r['id'],label=r['label'],ok=False,n=len(st)));continue
        segs,conf,avg=res
        out.append(dict(id=r['id'],label=r['label'],ok=True,n=len(st),segs=segs,top1=float(np.mean([c[1] for c in conf])),meanp=float(np.mean([c[0] for c in conf]))))
    json.dump(out,open('align_out.json','w'))
    ok=[o for o in out if o['ok']]
    print('aligned',len(ok),'of',len(out),' mean top1 per-symbol',np.mean([o['top1'] for o in ok]).round(3),' mean p',np.mean([o['meanp'] for o in ok]).round(3))
    for o in out: print(o['id'],o['label'],o['n'],o.get('segs'),round(o.get('top1',0),2))
