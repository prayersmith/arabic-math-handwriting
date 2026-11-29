import numpy as np,cv2
S=24
def feat(st):
    st=[np.asarray(s,dtype=float)[:,:2] for s in st if len(s)]
    pts=np.concatenate(st);x0,y0=pts.min(0);x1,y1=pts.max(0);w=max(x1-x0,1e-4);h=max(y1-y0,1e-4)
    sc=max(w,h);img=np.zeros((S+8,S+8),np.uint8)
    ox=(S-(w/sc)*(S-1))/2+4;oy=(S-(h/sc)*(S-1))/2+4
    for a in st:
        p=np.stack([(a[:,0]-x0)/sc*(S-1)+ox,(a[:,1]-y0)/sc*(S-1)+oy],1)
        cv2.polylines(img,[np.round(p).astype(np.int32).reshape(-1,1,2)],False,255,1)
        if len(a)<3: cv2.circle(img,tuple(np.round(p[0]).astype(int)),1,255,-1)
    img=cv2.GaussianBlur(img,(3,3),0)[2:-2,2:-2].astype(np.float32)/255
    return np.concatenate([img.ravel(),[len(st)*0.3,np.log(w/h)]])
