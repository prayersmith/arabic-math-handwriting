import numpy as np,torch,torch.nn.functional as F,time
exec(open('train_cnn.py').read().split("EP=60")[0])
pen=dev=='pen';pw=set(g[pen]);tr=np.array([i for i in range(len(y)) if dev[i]!='pen' and g[i] not in pw]);te=np.where(pen)[0]
print('train',len(tr),'touch/mouse writers',len(set(g[tr])),'| test pen',len(te),'pen writers',len(pw),flush=True)
mu,sd=M[tr].mean(0),M[tr].std(0)+1e-6
Xt,Mt,Yt=torch.tensor(X[tr]),torch.tensor((M[tr]-mu)/sd),torch.tensor(Y[tr]);Xe,Me=torch.tensor(X[te]),torch.tensor((M[te]-mu)/sd)
net=Net(M.shape[1],len(cls));EP=60
opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-3);sch=torch.optim.lr_scheduler.OneCycleLR(opt,6e-3,total_steps=EP*((len(tr)+127)//128))
for ep in range(EP):
    net.train();perm=torch.randperm(len(tr))
    for i in range(0,len(tr),128):
        b=perm[i:i+128];loss=F.cross_entropy(net(aug(Xt[b]),Mt[b]+0.05*torch.randn_like(Mt[b])),Yt[b],label_smoothing=0.1);opt.zero_grad();loss.backward();opt.step();sch.step()
net.eval()
with torch.no_grad(): p=net(Xe,Me).argmax(1).numpy()
print('touch/mouse -> pen accuracy',round((p==Y[te]).mean(),3))
