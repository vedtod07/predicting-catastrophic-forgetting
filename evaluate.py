"""Run python train_a.py then python evaluate.py. Writes a separate rerun CSV."""
import copy
import csv
import torch
from torch.nn.utils import parameters_to_vector
from torch.nn.functional import softplus
from forecast import model, x, y, m0, agreement, J, forecasts, eta, X_B, y_B

def vector(net):
    return parameters_to_vector(net.parameters()).detach().clone()

def evaluate():
    net = copy.deepcopy(model)
    theta0 = vector(net)
    opt = torch.optim.SGD(net.parameters(), lr=eta)
    for t in range(1, max(forecasts)+1):
        sl = slice((t-1)*128, t*128)
        opt.zero_grad()
        softplus(-y_B[sl]*net(X_B[sl])).mean().backward()
        opt.step()
        if t not in forecasts:
            continue
        d = vector(net)-theta0
        if t == 1:
            assert torch.allclose(d, forecasts[t]['displacement'], atol=1e-6)
        P = forecasts[t]['margin']
        O = m0 + J @ d
        A = y * net(x).detach()
        D, R = O-P, A-O
        assert torch.allclose(A-P, D+R, atol=1e-5)
        pred, actual = P<0, A<0
        hit = pred & actual
        row = dict(step=t, eligible=len(y), predicted=int(pred.sum()),
                   actual=int(actual.sum()), tp=int(hit.sum()),
                   fn=int((actual & ~pred).sum()), fp=int((pred & ~actual).sum()))
        for name,mask in [('agreement',agreement),('conflict',~agreement)]:
            for suffix,z in [('n',mask),('pred',pred),('actual',actual),('tp',hit)]:
                row[name+'_'+suffix] = int(z[mask].sum())
        row.update(mean_abs_D=D.abs().mean().item(), mean_abs_R=R.abs().mean().item(),
                   mae=(A-P).abs().mean().item())
        yield row

if __name__ == '__main__':
    rows = list(evaluate())
    with open('rerun.csv','w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(*rows,sep='\n')
