"""Run after train_a.py. The first actual batch matches the simulated MIR step."""
import copy
import torch
from torch.nn.functional import softplus
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from forecast import model, x, y, m0, agreement, J, g0, eta, X_B, y_B, forecasts

probe = LogisticRegression(fit_intercept=False,max_iter=1000).fit(X_B[:128].numpy(),y_B[:128].numpy())
geometry = -y.numpy()*probe.decision_function(x.numpy())
net = copy.deepcopy(model)
opt = torch.optim.SGD(net.parameters(),lr=eta)
rows = []
for t in range(1,max(forecasts)+1):
    ix = slice((t-1)*128,t*128)
    opt.zero_grad()
    softplus(-y_B[ix]*net(X_B[ix])).mean().backward()
    opt.step()
    if t not in forecasts:
        continue
    with torch.no_grad():
        A = y*net(x)
        if t==1:
            mir = softplus(-A)-softplus(-m0)
        actual = (A<0).numpy()
        scores = {'Initial Margin':-m0.numpy(),'Predicted Drop':(J@g0).numpy(),
                  'Our Forecast':-forecasts[t]['margin'].numpy(),'MIR':mir.numpy(),'Geometry':geometry}
    for region,mask in [('Overall',torch.ones_like(agreement)),('Agreement',agreement),('Conflict',~agreement)]:
        idx = mask.numpy()
        labels = actual[idx]
        row = dict(Horizon=t,Region=region,Eligible=len(labels),Forgotten=int(labels.sum()),Prevalence=labels.mean())
        for name,s in scores.items():
            row[name] = average_precision_score(labels,s[idx]) if 0<labels.sum()<len(labels) else float('nan')
        rows.append(row)
df = pd.DataFrame(rows)
df.to_csv('ranking_results.csv',index=False)
print(df.round(4).to_string(index=False))
overall = df[df.Region=='Overall'].set_index('Horizon')
ax = overall[list(scores)].plot(marker='o',figsize=(10,6))
ax.plot(overall.index,overall.Prevalence,'k--',label='Forgetting prevalence')
ax.set(xticks=list(forecasts),ylim=(0,1.05),xlabel='SGD updates',ylabel='Average precision',title='45 degree pilot | fresh batches')
ax.legend()
plt.tight_layout()
plt.savefig('forecast_comparison.png',dpi=300)
