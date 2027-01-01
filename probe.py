"""Run after train_a.py. K counts the known first batch plus K-1 independent probes."""
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score


def compare(model, X_probe, y_probe, g0, eta, J, m0, fresh):
    grads = [g0.detach()]
    for i in range(0, 15*128, 128):
        sl = slice(i, i+128)
        loss = F.softplus(-y_probe[sl]*model(X_probe[sl])).mean()
        grads.append(torch.cat([v.flatten() for v in torch.autograd.grad(loss, model.parameters())]))
    rows = []
    for k in [1, 2, 4, 8, 16]:
        avg = torch.stack(grads[:k]).mean(0)
        for t, r in fresh.items():
            p = -eta*(g0 + (t-1)*avg)
            P = m0 + J @ p
            A = r["A"]
            actual = A < 0
            if k == 1 or t == 1:
                torch.testing.assert_close(p, -t*eta*g0, atol=1e-6, rtol=1e-5)
            rows.append(dict(K=k, step=t, extra_labels=128*(k-1),
                AP=average_precision_score(actual.cpu().numpy(), -P.detach().cpu().numpy())
                    if 0 < actual.sum() < len(A) else float('nan'),
                MAE=float((P-A).abs().mean()), FP=int(((P<0)&~actual).sum()),
                FN=int(((P>=0)&actual).sum()),
                cosine=float(F.cosine_similarity(p,r["displacement"],dim=0))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import copy
    from forecast import model, X_B, y_B, u_B, g0, eta, J, m0, forecasts, x, y
    from torch.nn.utils import parameters_to_vector as vec
    assert torch.equal(torch.sign(X_B @ u_B), y_B)
    gen = torch.Generator(device=X_B.device).manual_seed(2027)
    probe = torch.randn(2048,20, generator=gen, device=X_B.device, dtype=X_B.dtype)
    net = copy.deepcopy(model)
    start = vec(net.parameters()).detach().clone()
    opt = torch.optim.SGD(net.parameters(), lr=eta)
    fresh = {}
    for t in range(1, max(forecasts)+1):
        sl = slice(128*(t-1),128*t)
        opt.zero_grad()
        F.softplus(-y_B[sl]*net(X_B[sl])).mean().backward()
        opt.step()
        if t in forecasts:
            with torch.no_grad():
                fresh[t] = dict(A=y*net(x), displacement=vec(net.parameters())-start)
    df = compare(model, probe, torch.sign(probe @ u_B), g0, eta, J, m0, fresh)
    df.to_csv("probe_rerun.csv", index=False)
    print(df.round(4))
