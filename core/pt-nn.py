"""
nn.Module, Layers and Activations
Section: Core Curriculum | Completed: 3/3 exercises | Updated: 2026-12-03 14:37

About:
Building networks with nn.Linear, nn.Sequential, custom nn.Module classes and activations.

My Notes:
Kendi nn.Module class’ın: gelu için nn.GELU yerine F'i import edip F.gelu kullandım.

nn.Parameter ile sıfırdan layer: We can initialize both weights and bias with nn.Parameter().
"""

# ==========================================================================
# Exercise 1: Sequential MLP [Solved]
# Build an nn.Sequential MLP 4 → 16 → 16 → 3 with ReLU, count its parameters
# and run a forward pass.
# ==========================================================================
import torch
from torch import nn

model = nn.Sequential(
    nn.Linear(4, 16),
    nn.ReLU(),
    nn.Linear(16,16),
    nn.ReLU(),
    nn.Linear(16,3)
)
n_param = sum(p.numel() for p in model.parameters())
x = torch.randn(10, 4)
out = model(x)

# ==========================================================================
# Exercise 2: Your own nn.Module class [Solved]
# Write TwoLayerNet(nn.Module): Linear → GELU → Linear, plus a features(x)
# method returning the hidden activations.
# ==========================================================================
# My explanation / notes:
#   gelu için nn.GELU yerine F'i import edip F.gelu kullandım.
import torch
from torch import nn
import torch.nn.functional as F

class TwoLayerNet(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        # define layers
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def features(self, x):
        return F.gelu(self.fc1(x))

    def forward(self, x):
        out = self.features(x)
        out = self.fc2(out)
        return out
m = TwoLayerNet(5, 8, 2)
print(m(torch.randn(3, 5)).shape)

# ==========================================================================
# Exercise 3: A layer from scratch with nn.Parameter [Solved]
# Write MyLinear(nn.Module) with nn.Parameter weight and bias (no nn.Linear),
# scaled random initialization and zero bias.
# ==========================================================================
# My explanation / notes:
#   We can initialize both weights and bias with nn.Parameter().
import torch
from torch import nn

class MyLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * (1 / in_features) ** 0.5)
        self.bias = nn.Parameter(torch.zeros(out_features))
        pass

    def forward(self, x):
        return x @ self.weight.T + self.bias
