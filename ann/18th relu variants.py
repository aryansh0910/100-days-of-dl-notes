# ============================================================
# RELU AND ALL ITS VARIANTS — SEPARATE NOTES
# ============================================================
# Save this as: 11b_relu_variants.py
# Complete deep dive into ReLU family
# ============================================================




# ============================================================
# WHY DO WE NEED ReLU VARIANTS?
# ============================================================

# ReLU solved the vanishing gradient problem
# But ReLU itself has a problem called DYING ReLU
# Variants were created to fix different weaknesses

# ANALOGY:
# ReLU = the first smartphone 📱
# It was revolutionary but had problems
# Leaky ReLU, PReLU, ELU, GELU = iPhone 2, 3, 4, 5...
# Each version fixed problems of the previous one

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

x = torch.linspace(-4, 4, 300)




# ============================================================
# RELU 1: RELU (THE ORIGINAL)
# ============================================================

# FORMULA: ReLU(x) = max(0, x)
# OUTPUT:
#   x > 0 → output = x   (passes through)
#   x < 0 → output = 0   (killed)

# ANALOGY:
# A one-way valve on a water pipe 🚿
# Water flows freely in one direction (positive)
# Completely blocked in the other direction (negative)

# DERIVATIVE:
#   x > 0 → gradient = 1   (gradient flows freely)
#   x < 0 → gradient = 0   (gradient is DEAD)

# PROS:
# ✅ Simple and fast to compute
# ✅ No vanishing gradient for positive values
# ✅ Sparse activation (some neurons are zero = efficient)
# ✅ Default choice for most networks

# CONS:
# ❌ DYING ReLU problem
#    If a neuron always gets negative input
#    its gradient is always 0
#    It NEVER updates its weights → permanently dead!

relu   = torch.relu(x)
relu_d = (x > 0).float()   # derivative

print("=== ReLU ===")
sample = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
print(f"Input:  {sample.tolist()}")
print(f"Output: {torch.relu(sample).tolist()}")
# Output:
# Input:  [-3.0, -1.0, 0.0, 1.0, 3.0]
# Output: [0.0,  0.0,  0.0, 1.0, 3.0]   ← negatives become 0

# PyTorch usage
relu_layer = nn.ReLU()
# OR
relu_fn    = F.relu




# ============================================================
# DYING RELU — VISUALIZED
# ============================================================

# Example of a dying neuron
torch.manual_seed(0)

dying_neuron = nn.Linear(3, 1)

# Force weights to be very negative → neuron always gets negative input
with torch.no_grad():
    dying_neuron.weight.fill_(-2.0)
    dying_neuron.bias.fill_(-3.0)

X_test = torch.randn(10, 3)
z      = dying_neuron(X_test)
a      = torch.relu(z)

print(f"\n=== Dying ReLU Demo ===")
print(f"Pre-activation z:  {z.detach().T}")
print(f"Post-ReLU output:  {a.detach().T}")
print(f"All zeros? {(a == 0).all().item()}")
# Output:
# Pre-activation z:  tensor([[-8.xx, -7.xx, -9.xx, ...]])  ← all negative
# Post-ReLU output:  tensor([[0., 0., 0., ...]])             ← all dead!
# All zeros? True
# This neuron will NEVER learn anything → it's dead!




# ============================================================
# RELU 2: LEAKY RELU
# ============================================================

# FORMULA:
# LeakyReLU(x) = x        if x > 0
#              = 0.01 × x  if x < 0

# ANALOGY:
# A valve that mostly blocks negative flow 🚿
# but allows a TINY LEAK (0.01x) through
# This tiny leak = just enough gradient to keep neuron alive!

# FIX FOR: Dying ReLU problem
# The small slope (0.01) for negative values
# means gradient is NEVER exactly 0
# Dead neurons can still recover!

# PROS:
# ✅ Fixes dying ReLU
# ✅ Simple, fast
# ✅ Still no vanishing gradient for positives

# CONS:
# ❌ The 0.01 slope is chosen manually (not learned)
# ❌ May not be optimal for all problems

alpha      = 0.01
leaky_relu = torch.where(x > 0, x, alpha * x)
leaky_d    = torch.where(x > 0,
                          torch.ones_like(x),
                          torch.full_like(x, alpha))

print("\n=== Leaky ReLU ===")
leaky_layer = nn.LeakyReLU(negative_slope=0.01)
output_lrelu = leaky_layer(sample)
print(f"Input:  {sample.tolist()}")
print(f"Output: {[round(x,4) for x in output_lrelu.tolist()]}")
# Output:
# Input:  [-3.0, -1.0, 0.0, 1.0, 3.0]
# Output: [-0.03, -0.01, 0.0, 1.0, 3.0]  ← negatives are small, not zero!




# ============================================================
# RELU 3: PARAMETRIC RELU (PReLU)
# ============================================================

# FORMULA:
# PReLU(x) = x    if x > 0
#           = α×x  if x < 0
# where α is a LEARNED parameter (not fixed at 0.01)

# ANALOGY:
# Leaky ReLU used a fixed leak of 0.01
# PReLU says: "let the model decide the leak size!"
# α starts at some value and is updated during backprop
# The model learns the OPTIMAL slope for each neuron

# PROS:
# ✅ Fixes dying ReLU
# ✅ Negative slope is LEARNED → optimal for your data
# ✅ More flexible than Leaky ReLU

# CONS:
# ❌ Extra parameter to learn (small overhead)
# ❌ Can overfit on small datasets

print("\n=== PReLU ===")
prelu_layer  = nn.PReLU()   # α starts at 0.25, will be learned
print(f"Initial α: {prelu_layer.weight.item():.4f}")
# Output: Initial α: 0.2500

output_prelu = prelu_layer(sample)
print(f"Input:  {sample.tolist()}")
print(f"Output: {[round(v,4) for v in output_prelu.tolist()]}")
# Output:
# Input:  [-3.0,   -1.0,   0.0, 1.0, 3.0]
# Output: [-0.75,  -0.25,  0.0, 1.0, 3.0]  ← α=0.25, so -3×0.25 = -0.75

# α will be updated during training
# making the model self-optimize the leak




# ============================================================
# RELU 4: ELU (EXPONENTIAL LINEAR UNIT)
# ============================================================

# FORMULA:
# ELU(x) = x               if x > 0
#         = α(e^x - 1)      if x < 0
# α is typically 1.0

# ANALOGY:
# Leaky ReLU and PReLU use straight lines for negatives
# ELU uses a SMOOTH CURVE for negatives (exponential)
# Like a smooth water slide 🎢 instead of a ramp
# The smooth curve means no sharp corners → better gradient flow

# KEY DIFFERENCE FROM RELU FAMILY:
# ELU outputs can be NEGATIVE (down to -α)
# This makes the MEAN output closer to ZERO
# Zero-centered activations → faster training!

# PROS:
# ✅ Fixes dying ReLU
# ✅ Zero-centered outputs → faster convergence
# ✅ Smooth everywhere → better gradient flow
# ✅ More biologically plausible

# CONS:
# ❌ Slower to compute than ReLU (exponential function)
# ❌ α is a hyperparameter to tune

alpha_elu = 1.0
elu_vals  = torch.where(x > 0, x,
                         torch.tensor(alpha_elu) * (torch.exp(x) - 1))

print("\n=== ELU ===")
elu_layer   = nn.ELU(alpha=1.0)
output_elu  = elu_layer(sample)
print(f"Input:  {sample.tolist()}")
print(f"Output: {[round(v,4) for v in output_elu.tolist()]}")
# Output:
# Input:  [-3.0,   -1.0,   0.0, 1.0, 3.0]
# Output: [-0.9502, -0.6321, 0.0, 1.0, 3.0]
#          ↑ smooth negative values, NOT hard zero!

# Mean of ELU outputs closer to zero:
random_input = torch.randn(1000)
print(f"\nMean of ReLU outputs:  {torch.relu(random_input).mean():.4f}")
# Output: Mean of ReLU outputs:  0.3989  ← not centered
print(f"Mean of ELU outputs:   {elu_layer(random_input).mean():.4f}")
# Output: Mean of ELU outputs:  -0.0234  ← much closer to zero!




# ============================================================
# RELU 5: SELU (SCALED EXPONENTIAL LINEAR UNIT)
# ============================================================

# FORMULA:
# SELU(x) = λ × x                 if x > 0
#          = λ × α(e^x - 1)       if x < 0
# where λ = 1.0507, α = 1.6733 (mathematically derived!)

# ANALOGY:
# SELU is the "self-healing" activation 🏥
# No matter what happens in earlier layers
# SELU automatically ensures outputs have
# mean ≈ 0 and std ≈ 1
# It is SELF-NORMALIZING!
# You don't even need BatchNorm if you use SELU!

# WHY IT WORKS:
# The specific values (λ=1.0507, α=1.6733) were mathematically
# proven to make the network SELF-NORMALIZE
# Every layer's output will always be roughly standardized

# PROS:
# ✅ Self-normalizing → no need for BatchNorm
# ✅ Fixes dying ReLU
# ✅ Zero-centered

# CONS:
# ❌ Requires specific weight init (LeCun normal init)
# ❌ Requires AlphaDropout instead of regular Dropout
# ❌ Less commonly used in practice

print("\n=== SELU ===")
selu_layer  = nn.SELU()
output_selu = selu_layer(sample)
print(f"Input:  {sample.tolist()}")
print(f"Output: {[round(v,4) for v in output_selu.tolist()]}")
# Output:
# Input:  [-3.0,    -1.0,   0.0, 1.0,   3.0]
# Output: [-1.6706, -1.1113, 0.0, 1.0507, 3.1521]

# Using SELU correctly:
class SELUNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(10, 64),  nn.SELU(),
            nn.Linear(64, 32),  nn.SELU(),
            nn.Linear(32,  1),  nn.Sigmoid()
        )
        # MUST use LeCun normal init with SELU
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in',
                                         nonlinearity='linear')

    def forward(self, x):
        return self.net(x)




# ============================================================
# RELU 6: GELU (GAUSSIAN ERROR LINEAR UNIT)
# ============================================================

# FORMULA:
# GELU(x) = x × Φ(x)
# where Φ(x) = standard normal CDF (probability that N(0,1) < x)
# Approximation: 0.5x × (1 + tanh(√(2/π) × (x + 0.044715x³)))

# ANALOGY:
# ReLU is like a hard gate — fully open or fully closed 🚪
# GELU is like a soft gate — gradually opens based on probability 🌊
# If input is very positive → gate fully open (like ReLU)
# If input is very negative → gate mostly closed (but smooth)
# Around zero → partially open (probabilistic)

# WHERE IT'S USED:
# BERT, GPT-2, GPT-3, GPT-4, Vision Transformers
# Basically ALL modern transformer-based models use GELU!
# You WILL see this when you study NLP in Phase 3

# PROS:
# ✅ Smooth everywhere
# ✅ Better than ReLU on NLP/Transformer tasks
# ✅ State of the art performance
# ✅ Probabilistic interpretation

# CONS:
# ❌ Slower to compute than ReLU
# ❌ Slight overkill for simple networks

print("\n=== GELU ===")
gelu_layer  = nn.GELU()
output_gelu = gelu_layer(sample)
print(f"Input:  {sample.tolist()}")
print(f"Output: {[round(v,4) for v in output_gelu.tolist()]}")
# Output:
# Input:  [-3.0,    -1.0,   0.0, 1.0,  3.0]
# Output: [-0.0036, -0.1588, 0.0, 0.8413, 2.9964]
#          ↑ smooth, slight negative for small negatives

gelu_vals = gelu_layer(x)




# ============================================================
# RELU 7: SWISH (SiLU)
# ============================================================

# FORMULA: Swish(x) = x × sigmoid(x) = x × σ(x)
# Also called SiLU (Sigmoid Linear Unit) in PyTorch

# ANALOGY:
# Swish combines the best of both worlds 🌍
# For large positives: behaves like ReLU (linear)
# For small values: smooth like sigmoid
# For small negatives: slight dip below zero

# DISCOVERED BY:
# Google Brain in 2017 using Neural Architecture Search
# The model found this activation AUTOMATICALLY by searching!

# PROS:
# ✅ Smooth everywhere (no kink at zero like ReLU)
# ✅ Slight negative values → zero-centered
# ✅ Outperforms ReLU on deep networks
# ✅ Used in EfficientNet, MobileNetV3

# CONS:
# ❌ Slightly more expensive than ReLU
# ❌ Not as widely adopted as GELU in NLP

print("\n=== Swish (SiLU) ===")
silu_layer   = nn.SiLU()    # SiLU = Swish in PyTorch
output_swish = silu_layer(sample)
print(f"Input:  {sample.tolist()}")
print(f"Output: {[round(v,4) for v in output_swish.tolist()]}")
# Output:
# Input:  [-3.0,    -1.0,   0.0, 1.0,  3.0]
# Output: [-0.1426, -0.2689, 0.0, 0.7311, 2.8574]

swish_vals = silu_layer(x)




# ============================================================
# VISUALIZE ALL RELU VARIANTS TOGETHER
# ============================================================

variants = {
    'ReLU':        torch.relu(x),
    'Leaky ReLU':  nn.LeakyReLU(0.1)(x),
    'ELU':         nn.ELU()(x),
    'SELU':        nn.SELU()(x),
    'GELU':        nn.GELU()(x),
    'Swish (SiLU)':nn.SiLU()(x),
}

colors = ['blue', 'green', 'orange', 'red', 'purple', 'brown']

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

for i, (name, vals) in enumerate(variants.items()):
    axes[i].plot(x.numpy(), vals.detach().numpy(), color=colors[i], linewidth=2)
    axes[i].set_title(name, fontsize=13)
    axes[i].axhline(0, color='black', linewidth=0.8, linestyle='--')
    axes[i].axvline(0, color='black', linewidth=0.8, linestyle='--')
    axes[i].set_xlim(-4, 4)
    axes[i].set_ylim(-2, 4)
    axes[i].grid(True, alpha=0.3)

plt.suptitle('All ReLU Variants Compared', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.show()




# ============================================================
# SIDE BY SIDE COMPARISON
# ============================================================

print("\n=== All Variants on Same Input ===")
test_input = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])
print(f"Input: {test_input.tolist()}\n")

fns = {
    'ReLU       ': nn.ReLU(),
    'Leaky ReLU ': nn.LeakyReLU(0.1),
    'PReLU      ': nn.PReLU(),
    'ELU        ': nn.ELU(),
    'SELU       ': nn.SELU(),
    'GELU       ': nn.GELU(),
    'Swish(SiLU)': nn.SiLU(),
}

for name, fn in fns.items():
    out = [round(v, 4) for v in fn(test_input).tolist()]
    print(f"{name}: {out}")

# Output:
# ReLU       : [0.0,   0.0,    0.0, 0.5,  2.0]
# Leaky ReLU : [-0.2,  -0.05,  0.0, 0.5,  2.0]
# PReLU      : [-0.5,  -0.125, 0.0, 0.5,  2.0]
# ELU        : [-0.865,-0.394, 0.0, 0.5,  2.0]
# SELU       : [-1.520,-0.691, 0.0, 0.525, 2.101]
# GELU       : [-0.046,-0.154, 0.0, 0.346, 1.954]
# Swish(SiLU): [-0.238,-0.185, 0.0, 0.311, 1.762]




# ============================================================
# HOW TO CHOOSE — DECISION GUIDE
# ============================================================

#
#   WHAT ARE YOU BUILDING?         USE THIS
#   ────────────────────────────────────────────────────────
#   Simple ANN / MLP               ReLU (default, fast)
#   Deep ANN (dying neurons)       Leaky ReLU or ELU
#   Need learned slope             PReLU
#   Want zero-centered activations ELU or SELU
#   Deep net, no BatchNorm         SELU (self-normalizing)
#   Transformer / BERT / GPT       GELU ← you'll use this in Phase 3!
#   EfficientNet / MobileNet       Swish (SiLU)
#   RNN / LSTM (hidden state)      Tanh (not ReLU family)
#   Output: binary classification  Sigmoid
#   Output: multi classification   Softmax (or none + CrossEntropy)
#   Output: regression             Linear (no activation)




# ============================================================
# PRACTICAL PYTORCH CODE — SWITCHING ACTIVATIONS
# ============================================================

class FlexibleMLP(nn.Module):
    def __init__(self, activation='relu'):
        super().__init__()

        # Activation lookup dictionary
        act_fns = {
            'relu':       nn.ReLU(),
            'leaky_relu': nn.LeakyReLU(0.1),
            'prelu':      nn.PReLU(),
            'elu':        nn.ELU(),
            'selu':       nn.SELU(),
            'gelu':       nn.GELU(),
            'swish':      nn.SiLU(),
        }

        act = act_fns[activation]

        self.network = nn.Sequential(
            nn.Linear(10, 64), act,
            nn.Linear(64, 32), act,
            nn.Linear(32,  1), nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)


# Try different activations easily:
for act_name in ['relu', 'leaky_relu', 'gelu', 'swish']:
    model  = FlexibleMLP(activation=act_name)
    sample = torch.randn(4, 10)
    out    = model(sample)
    print(f"{act_name:12s} output shape: {out.shape} | "
          f"mean: {out.mean().item():.4f}")
    # Output:
    # relu         output shape: torch.Size([4, 1]) | mean: 0.XXXX
    # leaky_relu   output shape: torch.Size([4, 1]) | mean: 0.XXXX
    # gelu         output shape: torch.Size([4, 1]) | mean: 0.XXXX
    # swish        output shape: torch.Size([4, 1]) | mean: 0.XXXX




# ============================================================
# KEY POINTS TO REMEMBER:
# ============================================================

# 1.  ReLU       = max(0,x) → default choice, fast, simple
# 2.  Dying ReLU = neuron stuck at 0 forever → fixed by variants
# 3.  Leaky ReLU = small slope (0.01) for negatives → fixes dying ReLU
# 4.  PReLU      = learned slope for negatives → more flexible
# 5.  ELU        = smooth exponential for negatives → zero-centered
# 6.  SELU       = self-normalizing → no BatchNorm needed
# 7.  GELU       = smooth, probabilistic → used in ALL transformers
# 8.  Swish/SiLU = x×sigmoid(x) → used in EfficientNet
# 9.  Default pick: ReLU for simple, GELU for transformers
# 10. GELU is what powers ChatGPT, BERT, GPT-4 — you'll use it in Phase 3!
# 11. Never use Sigmoid/Tanh in hidden layers of deep networks
# 12. Output activation depends on problem: Sigmoid/Softmax/None

# ============================================================
# NEXT TOPIC: Convolutional Neural Networks (CNN)
# The architecture that revolutionized computer vision!
# ============================================================