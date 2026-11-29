import numpy as np,torch,torch.nn as nn,torch.nn.functional as F,time,collections
from sklearn.model_selection import GroupKFold
torch.manual_seed(0);np.random.seed(0);torch.set_num_threads(4)
d=np.load('feats.npz');X=d['X'].reshape(-1,1,28,28).astype(np.float32);M=d['M'].astype(np.float32);y=d['y'];g=d['g'];dev=d['dev']
cls=sorted(set(y));ci={c:i for i,c in enumerate(cls)};Y=np.array([ci[c] for c in y])
class Net(nn.Module):
    def __init__(s,nm,nc):
        super().__init__()
        s.c=nn.Sequential(nn.Conv2d(1,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.Conv2d(32,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(),nn.Conv2d(64,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1),nn.BatchNorm2d(128),nn.ReLU(),nn.AdaptiveAvgPool2d(1))
        s.m=nn.Sequential(nn.Linear(nm,32),nn.ReLU())
        s.f=nn.Sequential(nn.Dropout(0.3),nn.Linear(128+32,128),nn.ReLU(),nn.Dropout(0.3),nn.Linear(128,nc))
    def forward(s,x,m): return s.f(torch.cat([s.c(x).flatten(1),s.m(m)],1))
def aug(x):
    n=x.size(0);a=(torch.rand(n)-.5)*0.35;sc=1+(torch.rand(n)-.5)*0.3;tx=(torch.rand(n)-.5)*0.2;ty=(torch.rand(n)-.5)*0.2
    sh=(torch.rand(n)-.5)*0.3
    th=torch.zeros(n,2,3);th[:,0,0]=sc*torch.cos(a);th[:,0,1]=-sc*torch.sin(a)+sh;th[:,1,0]=sc*torch.sin(a);th[:,1,1]=sc*torch.cos(a);th[:,0,2]=tx;th[:,1,2]=ty
    return F.grid_sample(x,F.affine_grid(th,x.shape,align_corners=False),align_corners=False)
EP=60;accs=[];cor=collections.Counter();tot=collections.Counter();confs=collections.Counter();devc=collections.Counter();devt=collections.Counter()
t0=time.time()
for k,(tr,te) in enumerate(GroupKFold(5).split(X,Y,g)):
    mu,sd=M[tr].mean(0),M[tr].std(0)+1e-6
    Xt,Mt,Yt=torch.tensor(X[tr]),torch.tensor((M[tr]-mu)/sd),torch.tensor(Y[tr])
    Xe,Me,Ye=torch.tensor(X[te]),torch.tensor((M[te]-mu)/sd),torch.tensor(Y[te])
    net=Net(M.shape[1],len(cls));opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-3)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,6e-3,total_steps=EP*((len(tr)+127)//128))
    for ep in range(EP):
        net.train();perm=torch.randperm(len(tr))
        for i in range(0,len(tr),128):
            b=perm[i:i+128];xb=aug(Xt[b]);loss=F.cross_entropy(net(xb,Mt[b]+0.05*torch.randn_like(Mt[b])),Yt[b],label_smoothing=0.1)
            opt.zero_grad();loss.backward();opt.step();sch.step()
    net.eval()
    with torch.no_grad(): p=net(Xe,Me).argmax(1).numpy()
    a=(p==Ye.numpy()).mean();accs.append(a);print('fold',k,round(a,3),round(time.time()-t0),flush=True)
    for yt,pp,dv in zip(Ye.numpy(),p,dev[te]):
        tot[yt]+=1;cor[yt]+=(yt==pp);devt[dv]+=1;devc[dv]+=(yt==pp)
        if yt!=pp: confs[(yt,pp)]+=1
print('CNN mean',round(np.mean(accs),3),'std',round(np.std(accs),3))
print('by device',{k:round(devc[k]/devt[k],3) for k in devt})
ch=lambda i:chr(int(cls[i][2:],16))
print('worst',[(ch(i),round(cor[i]/tot[i],2)) for i in sorted(tot,key=lambda i:cor[i]/tot[i])[:12]])
print('conf',[(ch(a)+'→'+ch(b),n) for (a,b),n in confs.most_common(10)])
