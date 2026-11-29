import json,numpy as np,cv2
recs={r['id']:r for r in json.load(open('/mnt/user-data/uploads/Downloads/expressions.json'))}
out=json.load(open('align_out.json'))
cols=[(220,60,60),(40,120,230),(40,170,70),(230,150,20),(150,60,200),(0,170,170),(120,120,0),(200,60,150),(90,90,90),(0,0,0)]
def draw(o,W=860,H=150):
    r=recs[o['id']];st=[np.array(s)[:,:2] for s in json.loads(r['strokes'])]
    pts=np.concatenate(st);x0,y0=pts.min(0);x1,y1=pts.max(0);sc=min((W-40)/(x1-x0),(H-30)/(y1-y0))
    im=np.full((H,W,3),255,np.uint8)
    for k,(i,j) in enumerate(o['segs']):
        for s in st[i:j]:
            p=((s-[x0,y0])*sc+[20,15]).astype(np.int32)
            cv2.polylines(im,[p.reshape(-1,1,2)],False,cols[k%len(cols)][::-1],3)
    return im
import sys
ids=[o for o in out if o['ok']]
sel=ids[int(sys.argv[1]):int(sys.argv[2])]
rows=[]
for o in sel:
    im=draw(o);cv2.putText(im,'%s  top1=%.2f'%(o['id'][:3],o['top1']),(5,14),cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,0,0),1);rows.append(im);rows.append(np.full((4,860,3),128,np.uint8))
cv2.imwrite(sys.argv[3],np.vstack(rows))
