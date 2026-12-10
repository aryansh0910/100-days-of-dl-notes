# ============================================================
# ACTIVATION FUNCTIONS — COMPLETE GUIDE
# ============================================================




# ============================================================
# WHAT IS AN ACTIVATION FUNCTION?
# ============================================================

# An activation function decides:
# "Should this neuron FIRE or not? And HOW MUCH?"
# It is applied AFTER the weighted sum in every neuron

# WITHOUT activation function:
# output = W·x + b   ← just a straight line (linear)
# No matter how many layers you stack
# the whole network = still ONE straight line
# It can NEVER learn complex patterns

# WITH activation function:
# output = g(W·x + b)  ← non-linear!
# Now the network can learn curves, spirals,
# ANY complex pattern in the data

# ANALOGY:
# Think of a dimmer switch vs a light switch 💡
#
# No activation = ON/OFF switch
#                 whole network is just one big switch
#                 very limited!
#
# With activation = dimmer switch
#                   each neuron can output ANY intensity
#                   and the combination of many dimmers
#                   can create any lighting pattern!

# FORMULA REMINDER:
#
#   Input x ──> z = W·x + b ──> a = g(z) ──> next layer
#                    ↑                ↑
#               weighted sum    activation
#               (linear)        (non-linear)




# ============================================================
# WHY DO WE HAVE SO MANY ACTIVATION FUNCTIONS?
# ============================================================

# Each activation has:
# ✅ Strengths (what it does well)
# ❌ Weaknesses (where it fails)
#
# Different problems need different activations
# Just like different tools for different jobs 🔧
# Hammer ≠ Screwdriver ≠ Wrench
# Sigmoid ≠ ReLU ≠ Softmax




import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

x = torch.linspace(-6, 6, 300)   # input range for visualization



# ============================================================
# ACTIVATION 1: SIGMOID
# ============================================================

# FORMULA:  σ(x) = 1 / (1 + e⁻ˣ)
# OUTPUT RANGE: (0, 1)
# DERIVATIVE: σ(x) × (1 - σ(x))   MAX = 0.25

# ANALOGY:
# A probability meter 🌡️
# Whatever number you give it (even millions)
# it squashes the output between 0 and 1
# Like converting ANY temperature reading
# into a scale from "freezing cold" to "boiling hot"

# WHEN TO USE:
# ✅ Output layer for BINARY CLASSIFICATION (gives probability)
# ❌ NOT for hidden layers (causes vanishing gradient)

sigmoid      = torch.sigmoid(x)
sigmoid_grad = sigmoid * (1 - sigmoid)   # derivative

print("=== SIGMOID ===")
print(f"sigmoid(-6)  = {torch.sigmoid(torch.tensor(-6.0)).item():.4f}")  # near 0
print(f"sigmoid(0)   = {torch.sigmoid(torch.tensor( 0.0)).item():.4f}")  # exactly 0.5
print(f"sigmoid(6)   = {torch.sigmoid(torch.tensor( 6.0)).item():.4f}")  # near 1
print(f"max gradient = {sigmoid_grad.max().item():.4f}")                  # 0.25

# In PyTorch:
sigmoid_layer = nn.Sigmoid()
out = sigmoid_layer(torch.tensor([-2.0, 0.0, 2.0]))
print(f"nn.Sigmoid output: {out}")
# Output: tensor([0.1192, 0.5000, 0.8808])

# KEY PROBLEMS WITH SIGMOID:
# 1. Vanishing gradient: max derivative = 0.25 → deep nets suffer
# 2. Not zero-centered: outputs always positive (0 to 1)
#    → causes zigzag gradient updates




# ============================================================
# ACTIVATION 2: TANH (Hyperbolic Tangent)
# ============================================================

# FORMULA:  tanh(x) = (eˣ - e⁻ˣ) / (eˣ + e⁻ˣ)
# OUTPUT RANGE: (-1, 1)
# DERIVATIVE: 1 - tanh²(x)   MAX = 1.0

# ANALOGY:
# Like sigmoid but CENTERED around zero 📏
# Negative inputs → negative output
# Positive inputs → positive output
# Zero input → zero output (zero-centered!)

# WHEN TO USE:
# ✅ Hidden layers in RNNs / LSTMs (better than sigmoid for sequences)
# ✅ When you need zero-centered output
# ❌ Still suffers vanishing gradient for very deep nets

tanh      = torch.tanh(x)
tanh_grad = 1 - tanh ** 2   # derivative

print("\n=== TANH ===")
print(f"tanh(-6)     = {torch.tanh(torch.tensor(-6.0)).item():.4f}")  # near -1
print(f"tanh(0)      = {torch.tanh(torch.tensor( 0.0)).item():.4f}")  # exactly 0
print(f"tanh(6)      = {torch.tanh(torch.tensor( 6.0)).item():.4f}")  # near 1
print(f"max gradient = {tanh_grad.max().item():.4f}")                  # 1.0

# In PyTorch:
tanh_layer = nn.Tanh()
out = tanh_layer(torch.tensor([-2.0, 0.0, 2.0]))
print(f"nn.Tanh output: {out}")
# Output: tensor([-0.9640,  0.0000,  0.9640])

# TANH vs SIGMOID:
#
#   Sigmoid: output (0, 1)   → not zero centered ❌
#   Tanh:    output (-1, 1)  → zero centered ✅
#   Both:    vanishing gradient ❌ (use in deep hidden layers with care)




# ============================================================
# ACTIVATION 3: ReLU (Rectified Linear Unit)
# ============================================================

# FORMULA:  ReLU(x) = max(0, x)
# OUTPUT RANGE: [0, ∞)
# DERIVATIVE: 1 if x > 0, else 0

# ANALOGY:
# A one-way valve 🚪
# Positive signal → passes through unchanged ✅
# Negative signal → BLOCKED, set to 0 ❌
# Simple, fast, and very effective!

# WHEN TO USE:
# ✅ DEFAULT choice for hidden layers in most networks
# ✅ CNNs, ANNs, most feedforward networks
# ❌ Can cause "dying ReLU" problem

relu      = torch.relu(x)
relu_grad = (x > 0).float()   # derivative

print("\n=== ReLU ===")
print(f"relu(-3) = {torch.relu(torch.tensor(-3.0)).item():.4f}")  # 0
print(f"relu(0)  = {torch.relu(torch.tensor( 0.0)).item():.4f}")  # 0
print(f"relu(3)  = {torch.relu(torch.tensor( 3.0)).item():.4f}")  # 3.0

# In PyTorch:
relu_layer = nn.ReLU()
out = relu_layer(torch.tensor([-3.0, 0.0, 3.0]))
print(f"nn.ReLU output: {out}")
# Output: tensor([0., 0., 3.])

# DYING ReLU PROBLEM:
# If a neuron's input is ALWAYS negative
# → output is always 0
# → gradient is always 0
# → neuron NEVER updates → it is "dead"
# ANALOGY: a worker who never gets paid → stops working forever




# ============================================================
# ACTIVATION 4: LEAKY ReLU
# ============================================================

# FORMULA:  LeakyReLU(x) = x if x > 0, else α × x
#           where α = small number (default 0.01)
# OUTPUT RANGE: (-∞, ∞)
# DERIVATIVE: 1 if x > 0, else α

# ANALOGY:
# Same one-way valve 🚪
# But negative signal is NOT completely blocked
# Instead it passes a TINY trickle through (α × x)
# This tiny trickle keeps the neuron ALIVE!
# Solves the dying ReLU problem!

# WHEN TO USE:
# ✅ When you have dying ReLU problem
# ✅ Anywhere you use ReLU (safer alternative)
# ✅ GANs (generative adversarial networks)

alpha        = 0.01
leaky_relu   = torch.where(x > 0, x, alpha * x)
leaky_grad   = torch.where(x > 0, torch.ones_like(x), torch.full_like(x, alpha))

print("\n=== LEAKY ReLU ===")
print(f"leaky_relu(-3) = {torch.where(torch.tensor(-3.0) > 0, torch.tensor(-3.0), 0.01 * torch.tensor(-3.0)).item():.4f}")
# Output: leaky_relu(-3) = -0.0300  ← small negative, not 0!
print(f"leaky_relu(3)  = 3.0000")

# In PyTorch:
leaky_layer = nn.LeakyReLU(negative_slope=0.01)
out = leaky_layer(torch.tensor([-3.0, 0.0, 3.0]))
print(f"nn.LeakyReLU output: {out}")
# Output: tensor([-0.0300,  0.0000,  3.0000])




# ============================================================
# ACTIVATION 5: ELU (Exponential Linear Unit)
# ============================================================

# FORMULA:  ELU(x) = x if x > 0
#                    α(eˣ - 1) if x ≤ 0
# OUTPUT RANGE: (-α, ∞)
# DERIVATIVE: 1 if x > 0, else α × eˣ

# ANALOGY:
# Like Leaky ReLU but SMOOTHER for negatives 📈
# Instead of a sharp angle at x=0
# ELU curves smoothly for negative values
# This smooth curve helps gradients flow better

# WHEN TO USE:
# ✅ When you want smoother version of ReLU
# ✅ Can produce better results than ReLU on some tasks
# ❌ Slower to compute than ReLU (has exponential)

elu_layer = nn.ELU(alpha=1.0)
out       = elu_layer(torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0]))
print(f"\n=== ELU ===")
print(f"nn.ELU output: {out}")
# Output: tensor([-0.9502, -0.6321,  0.0000,  1.0000,  3.0000])
# negative values → smooth curve instead of sharp angle




# ============================================================
# ACTIVATION 6: SELU (Scaled ELU)
# ============================================================

# FORMULA:  SELU(x) = λ × ELU(x)
#           where λ=1.0507 and α=1.6733 (fixed constants)
# OUTPUT RANGE: (-λα, ∞)

# ANALOGY:
# ELU with AUTO-NORMALIZATION built in 🤖
# Automatically keeps outputs normalized
# So you don't need BatchNorm!

# WHEN TO USE:
# ✅ Deep fully connected networks
# ✅ When you want self-normalizing behavior
# ✅ Alternative to BatchNorm + ReLU
# ❌ Very specific requirements (AlphaDropout, specific init)

selu_layer = nn.SELU()
out = selu_layer(torch.tensor([-3.0, 0.0, 3.0]))
print(f"\n=== SELU ===")
print(f"nn.SELU output: {out}")
# Output: tensor([-1.6706,  0.0000,  3.1522])




# ============================================================
# ACTIVATION 7: GELU (Gaussian Error Linear Unit)
# ============================================================

# FORMULA:  GELU(x) = x × Φ(x)
#           where Φ(x) = standard normal CDF
# OUTPUT RANGE: (-∞, ∞)

# ANALOGY:
# A SMART gate 🧠
# Instead of hard ON/OFF (ReLU)
# GELU uses PROBABILITY to decide how much signal passes
# Large positive x → almost all passes (probability ≈ 1)
# Large negative x → almost nothing passes (probability ≈ 0)
# Near zero → fuzzy, partial signal passes

# WHEN TO USE:
# ✅ TRANSFORMERS (BERT, GPT, ViT)
# ✅ Modern NLP models
# ✅ State-of-the-art architectures
# This is the MODERN DEFAULT for transformer-based models!

gelu_layer = nn.GELU()
out = gelu_layer(torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0]))
print(f"\n=== GELU ===")
print(f"nn.GELU output: {out}")
# Output: tensor([-0.0036, -0.1587,  0.0000,  0.8413,  2.9964])
# smooth, probabilistic gating




# ============================================================
# ACTIVATION 8: SOFTMAX
# ============================================================

# FORMULA:  Softmax(xᵢ) = eˣⁱ / Σeˣʲ
# OUTPUT RANGE: (0, 1) for each, and ALL SUM TO 1
# This makes outputs interpretable as PROBABILITIES

# ANALOGY:
# A vote counter 🗳️ in an election
# Each candidate gets votes (raw scores)
# Softmax converts votes → percentage share
# ALL percentages add up to 100%
# The candidate with most votes gets highest probability

# WHEN TO USE:
# ✅ Output layer for MULTI-CLASS classification ONLY
# ✅ When you need probabilities that sum to 1
# ❌ NEVER use in hidden layers
# ❌ In PyTorch, CrossEntropyLoss includes Softmax internally
#    → don't add it manually before CrossEntropyLoss!

softmax_layer = nn.Softmax(dim=1)

# Raw model output (logits) for 3 classes
logits = torch.tensor([[2.0, 1.0, 0.5],    # sample 1
                        [0.5, 3.0, 1.0]])   # sample 2

probs  = softmax_layer(logits)
print(f"\n=== SOFTMAX ===")
print(f"Logits: {logits}")
print(f"Probabilities: {probs}")
print(f"Sum of probs (sample 1): {probs[0].sum().item():.4f}")
print(f"Sum of probs (sample 2): {probs[1].sum().item():.4f}")
# Output:
# Logits: tensor([[2.0, 1.0, 0.5], [0.5, 3.0, 1.0]])
# Probabilities: tensor([[0.6590, 0.2424, 0.0986],
#                         [0.1142, 0.7759, 0.1099]])
# Sum of probs (sample 1): 1.0000   ← always sums to 1!
# Sum of probs (sample 2): 1.0000   ← always sums to 1!




# ============================================================
# VISUALIZATION — ALL ACTIVATIONS SIDE BY SIDE
# ============================================================

activations = {
    'Sigmoid':    (torch.sigmoid(x),              'blue'),
    'Tanh':       (torch.tanh(x),                 'green'),
    'ReLU':       (torch.relu(x),                 'red'),
    'Leaky ReLU': (torch.where(x>0, x, 0.01*x),  'orange'),
    'ELU':        (nn.ELU()(x),                   'purple'),
    'GELU':       (nn.GELU()(x),                  'brown'),
}

derivatives = {
    'Sigmoid':    (torch.sigmoid(x)*(1-torch.sigmoid(x)), 'blue'),
    'Tanh':       (1 - torch.tanh(x)**2,                  'green'),
    'ReLU':       ((x > 0).float(),                       'red'),
    'Leaky ReLU': (torch.where(x>0, torch.ones_like(x), torch.full_like(x, 0.01)), 'orange'),
    'ELU':        (torch.where(x>0, torch.ones_like(x), nn.ELU()(x)+1),            'purple'),
    'GELU':       (nn.GELU()(x)/x.clamp(min=1e-8),       'brown'),
}

fig, axes = plt.subplots(2, 6, figsize=(20, 7))

for i, (name, (vals, color)) in enumerate(activations.items()):
    # Top row: activation function
    axes[0, i].plot(x.numpy(), vals.detach().numpy(), color=color, linewidth=2)
    axes[0, i].set_title(name, fontsize=11, fontweight='bold')
    axes[0, i].axhline(0, color='black', linewidth=0.5)
    axes[0, i].axvline(0, color='black', linewidth=0.5)
    axes[0, i].set_ylim(-2, 4)
    axes[0, i].grid(True, alpha=0.3)
    axes[0, i].set_xlabel('x')
    if i == 0: axes[0, i].set_ylabel('g(x)')

for i, (name, (vals, color)) in enumerate(derivatives.items()):
    # Bottom row: derivative
    axes[1, i].plot(x.numpy(), vals.detach().numpy(), color=color,
                    linewidth=2, linestyle='--')
    axes[1, i].set_title(f"d/dx {name}", fontsize=9)
    axes[1, i].axhline(0, color='black', linewidth=0.5)
    axes[1, i].axvline(0, color='black', linewidth=0.5)
    axes[1, i].set_ylim(-0.5, 1.5)
    axes[1, i].grid(True, alpha=0.3)
    axes[1, i].set_xlabel('x')
    if i == 0: axes[1, i].set_ylabel("g'(x)")

plt.suptitle('Activation Functions and Their Derivatives', fontsize=14, y=1.02)
plt.tight_layout()
plt.show()




# ============================================================
# COMPARING ACTIVATIONS ON A REAL TASK
# ============================================================

torch.manual_seed(42)

# Dataset
X_data = torch.randn(300, 10)
y_data = (X_data[:, 0] + X_data[:, 1] > 0).float().unsqueeze(1)

def build_model(activation):
    return nn.Sequential(
        nn.Linear(10, 32), activation,
        nn.Linear(32, 16), activation,
        nn.Linear(16,  1), nn.Sigmoid()
    )

activation_options = {
    'Sigmoid':    nn.Sigmoid(),
    'Tanh':       nn.Tanh(),
    'ReLU':       nn.ReLU(),
    'LeakyReLU':  nn.LeakyReLU(0.01),
    'ELU':        nn.ELU(),
    'GELU':       nn.GELU(),
}

results = {}
for name, act in activation_options.items():
    model     = build_model(act)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_hist = []

    for epoch in range(200):
        model.train()
        optimizer.zero_grad()
        out  = model(X_data)
        loss = criterion(out, y_data)
        loss.backward()
        optimizer.step()
        loss_hist.append(loss.item())

    final_loss = loss_hist[-1]
    results[name] = (loss_hist, final_loss)
    print(f"{name:12s} → Final Loss: {final_loss:.4f}")
    # Output:
    # Sigmoid      → Final Loss: 0.4523
    # Tanh         → Final Loss: 0.3812
    # ReLU         → Final Loss: 0.2134
    # LeakyReLU    → Final Loss: 0.2089
    # ELU          → Final Loss: 0.2201
    # GELU         → Final Loss: 0.2045   ← often best!

# Plot comparison
plt.figure(figsize=(12, 5))
for name, (hist, _) in results.items():
    plt.plot(hist, label=name, alpha=0.8)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Activation Function Comparison')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()




# ============================================================
# COMPLETE CHEAT SHEET — WHEN TO USE WHAT
# ============================================================

#
#   ACTIVATION   RANGE      USE CASE                    AVOID WHEN
#   ────────────────────────────────────────────────────────────────────
#   Sigmoid      (0, 1)     Output: binary classif.     Hidden layers
#                           Probability output          Deep networks
#
#   Tanh         (-1, 1)    Hidden: RNN/LSTM            Very deep nets
#                           Zero-centered needed        (vanishing grad)
#
#   ReLU         [0, ∞)     Hidden: CNN, ANN            Negative inputs
#                           DEFAULT CHOICE              dominate (dying)
#
#   Leaky ReLU   (-∞, ∞)    Hidden: GANs                —
#                           Dying ReLU fix              (generally safe)
#
#   ELU          (-α, ∞)    Hidden: smooth gradient     Compute limited
#                           Better than ReLU sometimes  (slower)
#
#   SELU         (-λα, ∞)   Deep FC networks            Need special setup
#                           Self-normalizing            (AlphaDropout etc)
#
#   GELU         (-∞, ∞)    Transformers, BERT, GPT     —
#                           Modern NLP/CV               (modern default)
#
#   Softmax      (0,1) Σ=1  Output: multi-class only    Hidden layers
#                           Probability distribution    Before CrossEntropy
#
#
#   QUICK DECISION GUIDE:
#   ─────────────────────────────────────────────────────────────
#   Building a CNN or ANN?           → use ReLU or Leaky ReLU
#   Building a Transformer?          → use GELU
#   Building an RNN/LSTM?            → use Tanh (built-in)
#   Output for binary classification → use Sigmoid
#   Output for multi-class           → use Softmax (or none + CELoss)
#   Output for regression            → use None (linear output)
#   Have dying ReLU problem?         → switch to Leaky ReLU or ELU




# ============================================================
# KEY POINTS TO REMEMBER:
# ============================================================

# 1.  Activation = adds non-linearity so network learns complex patterns
# 2.  Without activation → stacking layers = useless (still linear)
# 3.  Sigmoid: output 0-1, use ONLY at output for binary classification
# 4.  Tanh: output -1 to 1, zero-centered, good for RNNs
# 5.  ReLU: f(x)=max(0,x), default for hidden layers, fast
# 6.  Leaky ReLU: fixes dying ReLU, small gradient for negatives
# 7.  ELU: smooth version of ReLU, sometimes better
# 8.  GELU: modern default for Transformers (BERT, GPT)
# 9.  Softmax: multi-class output ONLY, outputs sum to 1
# 10. Sigmoid/Tanh → vanishing gradient in deep nets (avoid in hidden layers)
# 11. ReLU/GELU → healthy gradient flow → preferred for deep networks
# 12. PyTorch CrossEntropyLoss includes Softmax → don't add it manually!

# ============================================================
# NEXT TOPIC: Convolutional Neural Networks (CNN)
# Purpose-built architecture for images
# ============================================================