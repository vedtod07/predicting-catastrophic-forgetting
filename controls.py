"""Run after train_a.py. Importing forecast computes initial predictions."""
import copy
import torch
from torch.nn.functional import relu, softplus
from torch.nn.utils import parameters_to_vector as vector
from forecast import model, x, y, m0, X_B, y_B, eta, forecasts, J, g0

def run(frozen):
    net = copy.deepcopy(model)
    if frozen:
        net.fc1.requires_grad_(False)
        net.fc2.requires_grad_(False)
        h = relu(net.fc2(relu(net.fc1(x))))
        jac = torch.cat([y[:, None]*h, y[:, None]], dim=1)
    else:
        jac = J
    params = [p for p in net.parameters() if p.requires_grad]
    start = vector(params).detach().clone()
    opt = torch.optim.SGD(params, lr=eta)
    for t in range(1, max(forecasts)+1):
        idx = slice((t-1)*128,t*128)
        opt.zero_grad()
        softplus(-y_B[idx]*net(X_B[idx])).mean().backward()
        if t == 1:
            initial = vector([p.grad for p in params]).detach().clone()
        opt.step()
        if t not in forecasts:
            continue
        with torch.no_grad():
            d = vector(params)-start
            O = m0 + jac @ d
            A = y*net(x)
            if frozen:
                P = m0 + jac @ (-t*eta*initial)
                residual = (A-O).abs()
                print('head: step, mean |D|, mean/max |R|, flips', t,
                      (O-P).abs().mean().item(), residual.mean().item(),
                      residual.max().item(), int((A<0).sum()))
                torch.testing.assert_close(A,O,atol=1e-5,rtol=1e-5)
            else:
                P = forecasts[t]['margin']
                missed = (P>=0) & (A<0)
                print('full: step, missed, rescued, still missed',t,
                      int(missed.sum()),int((missed & (O<0)).sum()),
                      int((missed & (O>=0)).sum()))

if __name__ == '__main__':
    run(True)
    run(False)
