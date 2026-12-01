"""
Autograd: Otomatik Derivative
Section: Core Curriculum | Completed: 3/3 exercises | Updated: 2026-12-01 23:09

My Notes:
Autograd ile logistic regression: ((X @ w + b > 0).float() == y).float().mean().item() calculates accuracy. It returns if logit > 0, then turn these boolean values to 1 or 0s. Checks each result with real y and finds the mean of answers which results as accuracy.
"""

# ==========================================================================
# Exercise 1: Exercise 1 [Solved]
# ==========================================================================
import torch

x = torch.tensor(2.0, requires_grad=True)
y = x ** 3 + 2 * x ** 2 - 5 * x
y.backward()
deriv = x.grad.item()

a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
g = a * torch.sin(b)
g.backward()
da, db = a.grad.item() , b.grad.item()

# ==========================================================================
# Exercise 2: Exercise 2 [Solved]
# ==========================================================================
import torch

torch.manual_seed(0)
x = torch.linspace(-1, 1, 50)
y = 3 * x - 1

w = torch.tensor(0.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
for step in range(200):
    loss = ((w * x + b - y) ** 2).mean()
    loss.backward()
    with torch.no_grad():
        w -= 0.1 * w.grad
        b -= 0.1 * b.grad
    w.grad.zero_()
    b.grad.zero_()
    
print(w.item(), b.item())

# ==========================================================================
# Exercise 3: Exercise 3 [Solved]
# ==========================================================================
# My explanation / notes:
#   ((X @ w + b > 0).float() == y).float().mean().item() calculates accuracy. It
#   returns if logit > 0, then turn these boolean values to 1 or 0s. Checks each
#   result with real y and finds the mean of answers which results as accuracy.
import torch
import torch.nn.functional as F

torch.manual_seed(0)
X = torch.cat([torch.randn(100, 2) + 2, torch.randn(100, 2) - 2])
y = torch.cat([torch.ones(100), torch.zeros(100)])

w = torch.zeros(2, requires_grad = True)
b = torch.zeros(1, requires_grad = True)
lr = 0.5
max_epoch = 500
# training loop ...
for epoch in range(max_epoch):
    loss = F.binary_cross_entropy_with_logits(X @ w + b, y)
    loss.backward()
    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad
    w.grad
acc = ((X @ w + b > 0).float() == y).float().mean().item()
print(acc)
