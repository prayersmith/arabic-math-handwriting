# Usage: python build_features.py samples.csv  ->  feats.npz
# Input: CSV export of the collection sheet (use the sym_cp column as the label; the sym column
# may show Arabic-Indic digits as Latin digits after Google Sheets conversion).
import csv,json,sys,numpy as np,cv2,collections
csv.field_size_limit(10**9)
rows=list(csv.DictReader(open(sys.argv[1] if len(sys.argv)>1 else 'samples.csv',encoding='utf-8')))
S=24
def feat(r):
    st=json.loads(r['strokes_json'])
    pts=np.concatenate([np.array(s,dtype=float)[:,:2] for s in st if len(s)])
    x0,y0=pts.min(0);x1,y1=pts.max(0);w=max(x1-x0,1e-4);h=max(y1-y0,1e-4)
    sc=max(w,h)
    img=np.zeros((S+8,S+8),np.uint8)
    ox=(S-(w/sc)*(S-1))/2+4; oy=(S-(h/sc)*(S-1))/2+4
    for s in st:
        a=np.array(s,dtype=float)[:,:2]
        p=np.stack([(a[:,0]-x0)/sc*(S-1)+ox,(a[:,1]-y0)/sc*(S-1)+oy],1)
        cv2.polylines(img,[np.round(p).astype(np.int32).reshape(-1,1,2)],False,255,1)
        if len(a)<3: cv2.circle(img,tuple(np.round(p[0]).astype(int)),1,255,-1)
    img=cv2.GaussianBlur(img,(3,3),0)
    img=img[2:-2,2:-2].astype(np.float32)/255
    L=sum(np.sum(np.hypot(*np.diff(np.array(s)[:,:2],axis=0).T)) for s in st if len(s)>1)
    dur=max(max(p[2] for p in s) for s in st if len(s))
    meta=[x0,y0,w,h,w/h if h else 1,len(st),L,np.log1p(dur)]
    return img.ravel(),np.array(meta,dtype=np.float32)
X=[];M=[];y=[];g=[];dev=[]
for r in rows:
    a,b=feat(r);X.append(a);M.append(b);y.append(r['sym_cp']);g.append(r['writer']);dev.append(r['dev'])
np.savez('feats.npz',X=np.array(X),M=np.array(M),y=np.array(y),g=np.array(g),dev=np.array(dev))
print('done',len(y))
