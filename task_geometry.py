"""Task geometry check. Run independently of the 1,000-point task_a.py exercise.

Kaggle observations reported for seed 42 (angle, conflicts, percent):
15   372/5000    7.44%
45  1242/5000   24.84%
75  2088/5000   41.76%
"""
import math
import torch

torch.manual_seed(42)
u_A = torch.randn(20)
u_A = u_A / u_A.norm()
r = torch.randn(20)
v = r - torch.dot(r, u_A) * u_A
v = v / v.norm()

def make_task_B(angle):
    alpha = math.radians(angle)
    return math.cos(alpha) * u_A + math.sin(alpha) * v

# Preserve the notebook's draw order so the held-out inputs match.
X_A = torch.randn(10000, 20)
X_B = torch.randn(10000, 20)
X_test = torch.randn(5000, 20)
y_test_A = torch.sign(X_test @ u_A)

print("degrees  conflicts  empirical  expected")
for angle in (15, 45, 75):
    u_B = make_task_B(angle)
    y_test_B = torch.sign(X_test @ u_B)
    count = (y_test_A != y_test_B).sum().item()
    print(f"{angle:7}  {count:9}  {count/len(X_test):9.2%}  {angle/180:8.2%}")
