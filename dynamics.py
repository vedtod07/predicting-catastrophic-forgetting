"""Run after train_a.py. Imported helpers also work in the original notebook."""
import copy
import pandas as pd
import torch
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector as vec
from sklearn.metrics import average_precision_score


@torch.no_grad()
def diagnose(results, forecasts, J, m0, agreement, conflict):
    rows = []
    for schedule, checkpoints in results.items():
        for step, r in checkpoints.items():
            p = forecasts[step]["displacement"]
            d = r["displacement"]
            actual = r["A"]
            base = r["P"]
            assert base.shape == actual.shape == m0.shape == agreement.shape == conflict.shape
            a, b = d.norm(), p.norm()
            if min(a, b) == 0:
                raise ValueError("Direction undefined for zero displacement")
            scores = {
                "Original": base,
                "True length": m0 + J @ (p * (a / b)),
                "True direction": m0 + J @ (d * (b / a)),
                "Both": m0 + J @ d,
            }
            for region, mask in [("All", torch.ones_like(agreement)),
                                 ("Agreement", agreement), ("Conflict", conflict)]:
                y = actual[mask] < 0
                wrong = (base[mask] < 0) != y
                for method, margins in scores.items():
                    m = margins[mask]
                    err = (m < 0) != y
                    fixed = wrong & ~err
                    new = ~wrong & err
                    assert int(err.sum()) == int(wrong.sum() - fixed.sum() + new.sum())
                    ap = (average_precision_score(y.cpu().numpy(), -m.cpu().numpy())
                          if 0 < int(y.sum()) < len(y) else float("nan"))
                    rows.append(dict(schedule=schedule, step=step, region=region,
                                     method=method, flips=int(y.sum()), AP=ap,
                                     MAE=float((actual[mask]-m).abs().mean()),
                                     FP=int((err & ~y).sum()), FN=int((err & y).sum()),
                                     fixed_FP=int((fixed & ~y).sum()),
                                     fixed_FN=int((fixed & y).sum()), new=int(new.sum()),
                                     net=int(fixed.sum()-new.sum())))
    return pd.DataFrame(rows)


def run():
    from forecast import model, x, y, m0, J, g0, X_B, y_B, eta, forecasts, agreement
    start = vec(model.parameters()).detach().clone()
    results = {"Repeated": {}, "Fresh": {}}
    history = []
    for schedule, checkpoints in results.items():
        net = copy.deepcopy(model)
        opt = torch.optim.SGD(net.parameters(), lr=eta)
        for t in range(1, 51):
            i = 0 if schedule == "Repeated" else (t-1)*128
            batch = slice(i, i+128)
            opt.zero_grad()
            loss = F.softplus(-y_B[batch]*net(X_B[batch])).mean()
            loss.backward()
            g = vec([w.grad for w in net.parameters()]).detach()
            if t == 1:
                torch.testing.assert_close(g, g0, atol=1e-5, rtol=1e-5)
            opt.step()
            with torch.no_grad():
                d = vec(net.parameters()) - start
                p = -t*eta*g0
                z = y_B[6400:]*net(X_B[6400:])
                a, b = d.double().norm(), p.double().norm()
                cosine = F.cosine_similarity(d.double(), p.double(), dim=0).clamp(-1, 1)
                mag, direction = (a-b)**2, 2*a*b*(1-cosine)
                total = (d.double()-p.double()).square().sum()
                torch.testing.assert_close(total, mag+direction, atol=1e-10, rtol=1e-6)
                scale = 100/float(total) if t > 1 and total > 1e-16 else float("nan")
                history.append(dict(schedule=schedule, step=t,
                    grad_cosine=float(F.cosine_similarity(g, g0, dim=0)),
                    grad_ratio=float(g.norm()/g0.norm()), pred_norm=float(b),
                    actual_norm=float(a), norm_ratio=float(a/b), cosine=float(cosine),
                    angle_deg=float(torch.rad2deg(cosine)), relative_error=float(total.sqrt()/a),
                    magnitude_pct=float(mag)*scale, direction_pct=float(direction)*scale,
                    B_loss=float(F.softplus(-z).mean()), B_accuracy=float((z>0).float().mean())))
                if t in forecasts:
                    checkpoints[t] = dict(A=y*net(x), P=forecasts[t]["margin"], displacement=d)
    torch.testing.assert_close(results["Repeated"][1]["A"], results["Fresh"][1]["A"])
    pd.DataFrame(history).to_csv("dynamics_rerun.csv", index=False)
    diagnose(results, forecasts, J, m0, agreement, ~agreement).to_csv("oracle_rerun.csv", index=False)


if __name__ == "__main__":
    run()
