"""Run alongside task_geometry.py. That module seeds and draws the data."""
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from task_geometry import X_A, X_test, u_A, y_test_A

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(20, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x).squeeze(-1)

if __name__ == "__main__":
    model = MLP()
    assert sum(p.numel() for p in model.parameters()) == 5569
    y_A = torch.sign(X_A @ u_A)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    losses, accuracies = [], []
    for epoch in range(20):
        model.train()
        for idx in torch.randperm(len(X_A)).split(128):
            loss = F.softplus(-y_A[idx] * model(X_A[idx])).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            losses.append(F.softplus(-y_A * model(X_A)).mean().item())
            accuracies.append((model(X_test).sign() == y_test_A).float().mean().item())
        print(epoch + 1, losses[-1], accuracies[-1])
    torch.save(model.state_dict(), "model_A.pth")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, values, title, color in zip(axes, [losses, accuracies],
            ["Task A training loss", "Task A held-out accuracy"], ["darkred", "royalblue"]):
        ax.plot(range(1, 21), values, color=color)
        ax.set(xlabel="Epoch", title=title)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("task_A_training.png", dpi=300)
