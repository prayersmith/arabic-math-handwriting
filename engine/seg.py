import csv,json,numpy as np,collections,random,sys
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
csv.field_size_limit(10**9)
rows=list(csv.DictReader(open('samples.csv',encoding='utf-8')))
for r in rows: r['st']=[np.array(s,dtype=float) for s in json.loads(r['strokes_json']) if len(s)]
print('strokes/symbol',sorted(collections.Counter(len(r['st']) for r in rows).items()))
bywriter=collections.defaultdict(list)
for r in rows: bywriter[r['writer']].append(r)
writers=[w for w,v in bywriter.items() if len(v)>=8]
print('writers',len(writers))
rng=random.Random(0)
def make_expr(w,k,gapmode):
    """synthetic expression: k symbols of one writer in a row (RTL), strokes (xy,t) lists + symbol id per stroke"""
    syms=rng.sample(bywriter[w],k); out=[];x=0.0;t=0.0;sid=0
    for s in reversed(syms) if False else syms:
        pts=np.concatenate([a[:,:2] for a in s['st']]);x0,y0=pts.min(0);x1,y1=pts.max(0)
        wd=max(x1-x0,0.01)
        gap={'tight':rng.uniform(-0.15,0.25),'normal':rng.uniform(0.1,0.7),'wide':rng.uniform(0.5,1.2)}[gapmode]*wd
        x-= (wd+gap)  # right-to-left
        yo=rng.uniform(-0.03,0.03)
        for a in s['st']:
            b=a.copy();b[:,0]=a[:,0]-x0+x; b[:,1]=a[:,1]+yo; b[:,2]=a[:,2]+t
            out.append((b,sid))
        t+=max(a[:,2].max() for a in s['st'])+rng.uniform(150,1200)
        sid+=1
    return out
def sf(a):
    p=a[:,:2];x0,y0=p.min(0);x1,y1=p.max(0);return x0,y0,x1,y1
def pairfeat(a,b,use_time=True):
    ax0,ay0,ax1,ay1=sf(a);bx0,by0,bx1,by1=sf(b)
    aw,ah,bw,bh=[max(v,0.005) for v in (ax1-ax0,ay1-ay0,bx1-bx0,by1-by0)]
    ov=min(ax1,bx1)-max(ax0,bx0)
    f=[ov/min(aw,bw),(max(ax0,bx0)-min(ax1,bx1))/max(aw,bw),(ay0+ay1-by0-by1)/2/max(ah,bh),
       np.log(aw/bw),np.log(ah/bh),np.log(aw*ah/(bw*bh)),
       np.hypot(*(a[-1,:2]-b[0,:2]))/max(aw,ah,bw,bh),
       (a[:,0].mean()-b[:,0].mean())/max(aw,bw)]
    if use_time: f+= [np.log1p(max(b[0,2]-a[-1,2],0))]
    return f
def pairs(exprs,use_time=True):
    X=[];y=[];g=[]
    for gw,e in exprs:
        for (a,sa),(b,sb) in zip(e,e[1:]):
            X.append(pairfeat(a,b,use_time));y.append(int(sa==sb));g.append(gw)
    return np.array(X),np.array(y),np.array(g)
def build(n_per,gapmodes=('tight','normal','wide')):
    ex=[]
    for w in writers:
        for _ in range(n_per):
            ex.append((w,make_expr(w,rng.randint(3,8),rng.choice(gapmodes))))
    return ex
if __name__=='__main__':
    ex=build(12)
    for use_time in (True,False):
        X,y,g=pairs(ex,use_time);print('time' if use_time else 'spatial-only','pairs',len(y),'pos',y.mean().round(3))
        acc=[];exact=[]
        gkf=GroupKFold(5)
        pred=np.zeros(len(y))
        for tr,te in gkf.split(X,y,g):
            m=HistGradientBoostingClassifier(max_iter=200).fit(X[tr],y[tr]);pred[te]=m.predict(X[te])
        print(' pair acc',(pred==y).mean().round(4),' same-symbol recall',pred[y==1].mean().round(3),' merge-error (diff predicted same)',pred[y==0].mean().round(3))
        # expression-level exact grouping, by writer fold
        idx=0;ok=0;n=0
        for gw,e in ex:
            m_=len(e)-1
            if m_<=0: continue
            ok+= (pred[idx:idx+m_]==y[idx:idx+m_]).all(); n+=1; idx+=m_
        print(' expression fully correct grouping',round(ok/n,3),'of',n)
