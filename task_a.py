"""Task A projection check. Run in a Kaggle notebook."""
import torch

torch.manual_seed(42)
X = torch.randn(1000, 20)
v = torch.randn(20)
u_A = v / torch.linalg.norm(v)
c = X @ u_A
y_A = torch.sign(c)

print("Norm, mean, standard deviation:", u_A.norm(), c.mean(), c.std())
for label in (-1, 0, 1):
    print(label, (y_A == label).sum().item())
