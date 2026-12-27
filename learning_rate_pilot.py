"""Run from repo root. Initial validation accuracy in notebook: 0.989."""
import copy
import csv
import torch
from torch.nn.functional import softplus
from train_a import MLP
from task_geometry import u_A, make_task_B

torch.manual_seed(2026)
u_B = make_task_B(45)
xa, xb, xv = [torch.randn(n,20) for n in (10000,10000,5000)]
ya, yb = (xa @ u_A).sign(), (xb @ u_B).sign()
a, b = (xv @ u_A).sign(), (xv @ u_B).sign()

def update(net, opt, x, y):
    opt.zero_grad()
    softplus(-y*net(x)).mean().backward()
    opt.step()

base = MLP()
opt = torch.optim.SGD(base.parameters(),lr=.05)
for epoch in range(20):
    for ix in torch.randperm(len(xa)).split(128):
        update(base,opt,xa[ix],ya[ix])
base.eval()
with torch.no_grad():
    z = base(xv)
    keep = a*z > 0
    initial = softplus(-b*z).mean().item()
    print('Initial A accuracy',keep.float().mean().item(),'Initial B loss',initial)

with open('pilot_rerun.csv','w',newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['lr','step','initial_B_loss','B_loss','B_accuracy','forgetting_rate'])
    for lr in (.001,.01,.05,.1):
        net = copy.deepcopy(base)
        opt = torch.optim.SGD(net.parameters(),lr=lr)
        for t in range(1,51):
            ix = slice(128*(t-1),128*t)
            update(net,opt,xb[ix],yb[ix])
            if t in (1,5,20,50):
                with torch.no_grad():
                    z = net(xv)
                    writer.writerow([lr,t,initial,softplus(-b*z).mean().item(),
                                     (b*z>0).float().mean().item(),
                                     (a[keep]*z[keep]<0).float().mean().item()])
