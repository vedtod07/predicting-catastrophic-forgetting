"""Run after train_a.py. Reconstructed from the Kaggle cells.
45 degree pilot, seed 42, eta 0.01. User-reported predictions, NOT observed flips.
step   total/4961  agreement/3736  conflict/1225
1          2              0             2
5         40             10            30
20       179             31           148
50       457             90           367
"""
import torch
from torch.func import functional_call, grad, vmap
from torch.nn import functional as F
from task_geometry import X_B, X_test, y_test_A, make_task_B
from train_a import MLP

model = MLP()
model.load_state_dict(torch.load("model_A.pth", map_location="cpu", weights_only=True))
model.eval()
u_B = make_task_B(45)
y_B = torch.sign(X_B @ u_B)
with torch.no_grad():
    margins = y_test_A * model(X_test)
    keep = margins > 0
    x, y, m0 = X_test[keep], y_test_A[keep], margins[keep]
    agreement = y == torch.sign(x @ u_B)

def flat(s):
    return torch.cat([t.flatten() for t in s]).detach()

loss = F.softplus(-y_B[:128]*model(X_B[:128])).mean()
g0 = flat(torch.autograd.grad(loss, model.parameters()))
first = flat(torch.autograd.grad(y[0]*model(x[0]), model.parameters()))
params = dict(model.named_parameters())

def margin(p, xi, yi):
    return yi * functional_call(model, p, (xi,))

grads = vmap(grad(margin), in_dims=(None,0,0), chunk_size=256)(params,x,y)
J = torch.cat([grads[k].reshape(len(x),-1) for k in params], dim=1).detach()
assert torch.allclose(J[0],first,atol=1e-5)
print("Jacobian", J.shape)
eta = 0.01
forecasts = {}
for t in (1,5,20,50):
    p = -t*eta*g0
    P = m0 + J @ p
    forgotten = P < 0
    forecasts[t] = dict(displacement=p, margin=P, forgotten=forgotten)
    print(t, "predicted overall, agreement, conflict",
          [int(forgotten[mask].sum()) for mask in
           (torch.ones_like(agreement),agreement,~agreement)])
