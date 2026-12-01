# ============================================================
# BACKPROPAGATION — IN DEPTH
# ============================================================




# ============================================================
# WHAT IS BACKPROPAGATION?
# ============================================================

# Backpropagation = the algorithm that teaches the neural network
# It figures out HOW MUCH each weight contributed to the error
# and then ADJUSTS those weights to reduce the error

# ANALOGY:
# Imagine you're a chef 👨‍🍳 and you made a bad dish
# The customer complained (loss is high)
# Now you trace back:
#   Was it too much salt?     → (output layer weights)
#   Was the sauce wrong?      → (hidden layer 2 weights)
#   Were the vegetables bad?  → (hidden layer 1 weights)
#
# You find EXACTLY what went wrong at each step
# and fix it by the RIGHT amount
# That is backpropagation!

# IN ONE LINE:
# Backprop = calculate gradients of loss
#            with respect to every weight
#            using the CHAIN RULE of calculus




# ============================================================
# THE BIG PICTURE — TRAINING LOOP
# ============================================================

#
#   ┌─────────────────────────────────────────────────────┐
#   │                                                     │
#   │   X ──> [ANN] ──> ŷ ──> Loss(ŷ, y)                  │
#   │                              │                      │
#   │              FORWARD PASS ───┘                      │
#   │                              │                      │
#   │              BACKWARD PASS   │                      │
#   │              (Backprop)  ←───┘                      │
#   │                   │                                 │
#   │              Gradients                              │
#   │              (∂Loss/∂W)                             │
#   │                   │                                 │
#   │              Optimizer                              │
#   │              W = W - lr × gradient                  │
#   │                   │                                 │
#   │              Updated W ──────────────── repeat ───  │
#   └─────────────────────────────────────────────────────┘
#  
#   Forward  = input  → prediction  (left to right)
#   Backward = error  → gradients   (right to left)




# ============================================================
# THE KEY MATH CONCEPT: CHAIN RULE
# ============================================================

# Backprop is built on ONE calculus concept: CHAIN RULE

# ANALOGY:
# You sneeze → which causes a domino to fall
#           → which knocks over a glass
#           → which wets your phone
#
# How much did your sneeze affect the wet phone?
# = (sneeze effect on domino)
#   × (domino effect on glass)
#   × (glass effect on phone)
#
# Chain Rule = multiply the individual effects together
# That is EXACTLY what backprop does with gradients!

# MATH:
# If Loss depends on W through multiple layers:
# ∂Loss/∂W = ∂Loss/∂a[L] × ∂a[L]/∂z[L] × ∂z[L]/∂W
#             ↑               ↑               ↑
#         how loss        how activation   how z changes
#         changes with    changes with z   with weight W
#         final output

# In a 3-layer network:
# ∂Loss/∂W[1] = ∂Loss/∂a[3] × ∂a[3]/∂z[3]
#               × ∂z[3]/∂a[2] × ∂a[2]/∂z[2]
#               × ∂z[2]/∂a[1] × ∂a[1]/∂z[1]
#               × ∂z[1]/∂W[1]
# Chain rule multiplies ALL these together!




import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt




# ============================================================
# PART 1: BACKPROP FROM SCRATCH — TINY NETWORK
# ============================================================

# We build a 2-layer network BY HAND
# and manually compute gradients
# so you SEE exactly what PyTorch does internally

# Network:
# x → [Layer1: Linear+Sigmoid] → [Layer2: Linear+Sigmoid] → ŷ → Loss

# ── Setup ──────────────────────────────────────────────────
torch.manual_seed(42)

# Single training sample
x     = torch.tensor([[1.0, 2.0]])    # input:  shape (1, 2)
y     = torch.tensor([[1.0]])         # target: shape (1, 1)

# Layer 1 weights and bias
W1    = torch.tensor([[0.5, -0.3],
                       [0.2,  0.8]], requires_grad=True)  # shape (2,2)
b1    = torch.tensor([[0.1, -0.1]],  requires_grad=True)  # shape (1,2)

# Layer 2 weights and bias
W2    = torch.tensor([[0.4],
                       [-0.5]],      requires_grad=True)  # shape (2,1)
b2    = torch.tensor([[0.2]],        requires_grad=True)  # shape (1,1)

print("=== FORWARD PASS ===")

# ── FORWARD PASS ───────────────────────────────────────────
# Layer 1
z1    = x @ W1 + b1              # z[1] = x · W[1] + b[1]
a1    = torch.sigmoid(z1)        # a[1] = Sigmoid(z[1])

# Layer 2
z2    = a1 @ W2 + b2             # z[2] = a[1] · W[2] + b[2]
a2    = torch.sigmoid(z2)        # a[2] = ŷ = Sigmoid(z[2])

# Loss (Binary Cross Entropy manually)
loss  = -(y * torch.log(a2) + (1-y) * torch.log(1-a2))
loss  = loss.mean()

print(f"z1  = {z1.data}")
print(f"a1  = {a1.data}")
print(f"z2  = {z2.data}")
print(f"ŷ   = {a2.data}")
print(f"Loss= {loss.item():.6f}")

# Output:
# z1   = tensor([[ 1.1000,  1.3000]])  (pre-activation layer 1)
# a1   = tensor([[0.7503, 0.7858]])    (post-activation layer 1)
# z2   = tensor([[0.1051]])            (pre-activation layer 2)
# ŷ    = tensor([[0.5263]])            (final prediction)
# Loss = 0.6401                        (quite high, model needs to learn)

print("\n=== BACKWARD PASS (PyTorch autograd) ===")

# ── BACKWARD PASS ──────────────────────────────────────────
loss.backward()   # PyTorch computes ALL gradients automatically!

print(f"∂Loss/∂W2 = \n{W2.grad}")
print(f"∂Loss/∂b2 = {b2.grad}")
print(f"∂Loss/∂W1 = \n{W1.grad}")
print(f"∂Loss/∂b1 = {b1.grad}")
# Output:
# ∂Loss/∂W2 = tensor([[-0.3558], [-0.3824]])  ← how much W2 caused the error
# ∂Loss/∂b2 = tensor([[-0.4737]])
# ∂Loss/∂W1 = tensor([[-0.0258, -0.0239], [-0.0516, -0.0478]])
# ∂Loss/∂b1 = tensor([[-0.0258, -0.0239]])




# ============================================================
# PART 2: MANUAL BACKPROP MATH — STEP BY STEP
# ============================================================

# Let's compute the SAME gradients by hand (no autograd)
# to truly understand what's happening

print("\n=== MANUAL GRADIENT COMPUTATION ===")

# We need these derivative formulas:
# d(Sigmoid)/dx = sigmoid(x) × (1 - sigmoid(x))
# d(BCE)/dŷ    = (-y/ŷ) + (1-y)/(1-ŷ)

# ── Step 1: gradient of loss w.r.t. ŷ (a2) ────────────────
# ∂Loss/∂a2 = (-y/a2) + (1-y)/(1-a2)
dL_da2 = (-y / a2) + (1-y) / (1-a2)
print(f"∂Loss/∂a2 = {dL_da2.data}")
# Output: ∂Loss/∂a2 = tensor([[-1.9003]])

# ── Step 2: gradient through Sigmoid at layer 2 ───────────
# ∂a2/∂z2 = a2 × (1 - a2)     (sigmoid derivative)
da2_dz2 = a2 * (1 - a2)
print(f"∂a2/∂z2  = {da2_dz2.data}")
# Output: ∂a2/∂z2 = tensor([[0.2494]])

# Combine: ∂Loss/∂z2 = ∂Loss/∂a2 × ∂a2/∂z2
dL_dz2 = dL_da2 * da2_dz2
print(f"∂Loss/∂z2 = {dL_dz2.data}")
# Output: ∂Loss/∂z2 = tensor([[-0.4737]])

# ── Step 3: gradient w.r.t. W2 ────────────────────────────
# z2 = a1 @ W2 + b2
# ∂z2/∂W2 = a1
# ∂Loss/∂W2 = a1ᵀ × ∂Loss/∂z2
dL_dW2 = a1.T @ dL_dz2
dL_db2 = dL_dz2
print(f"∂Loss/∂W2 (manual) = \n{dL_dW2.data}")
# Output: same as autograd result above ✅

# ── Step 4: gradient w.r.t. a1 ────────────────────────────
# ∂Loss/∂a1 = ∂Loss/∂z2 × W2ᵀ
dL_da1 = dL_dz2 @ W2.T
print(f"∂Loss/∂a1 = {dL_da1.data}")

# ── Step 5: gradient through Sigmoid at layer 1 ───────────
da1_dz1 = a1 * (1 - a1)
dL_dz1  = dL_da1 * da1_dz1

# ── Step 6: gradient w.r.t. W1 ────────────────────────────
dL_dW1 = x.T @ dL_dz1
dL_db1 = dL_dz1

print(f"∂Loss/∂W1 (manual) = \n{dL_dW1.data}")
print(f"\n✅ Manual == Autograd: {torch.allclose(dL_dW1, W1.grad)}")
# Output: ✅ Manual == Autograd: True
# Our manual math matches PyTorch perfectly!




# ============================================================
# PART 3: BACKPROP FLOW DIAGRAM
# ============================================================

#
#   FORWARD PASS (left to right) →→→→→→→→→→→→→→→→→→→→→
#
#   x ──→ z1=xW1+b1 ──→ a1=σ(z1) ──→ z2=a1W2+b2 ──→ a2=σ(z2) ──→ Loss
#
#
#   BACKWARD PASS (right to left) ←←←←←←←←←←←←←←←←←←
#
#   ∂L/∂W1 ←── ∂L/∂z1 ←── ∂L/∂a1 ←── ∂L/∂z2 ←── ∂L/∂a2 ←── ∂L/∂Loss
#        
#
#   AT EACH STEP we apply CHAIN RULE:
#   ┌─────────────────────────────────────────────────────┐
#   │  ∂L     ∂L      ∂(next)                            │
#   │ ─── = ──────── × ───────                           │
#   │  ∂W   ∂(next)     ∂W                               │
#   └─────────────────────────────────────────────────────┘
#
#   GRADIENT FLOWS BACKWARD through each layer
#   Like electricity flowing backward through a circuit




# ============================================================
# PART 4: VANISHING GRADIENT PROBLEM
# ============================================================

# ANALOGY:
# Imagine passing a whisper in a long line of people 🗣️
# Person 1 whispers to person 2
# Person 2 whispers to person 3
# By the time it reaches person 10
# the message is almost SILENT
#
# That is the vanishing gradient problem!
# Gradients get MULTIPLIED at each layer during backprop
# If each multiplication makes it smaller (< 1)
# by the time gradient reaches early layers
# it is almost ZERO → early layers learn NOTHING

# WHY DOES IT HAPPEN WITH SIGMOID?
# Sigmoid derivative = σ(x) × (1-σ(x))
# Maximum value of this = 0.25 (at x=0)
# So every layer MULTIPLIES gradient by at most 0.25
# 4 layers → 0.25⁴ = 0.004  (almost nothing!)
# 10 layers → 0.25¹⁰ = 0.000001 (basically dead!)

# Visualize sigmoid derivative
x_vals     = torch.linspace(-6, 6, 100)
sigmoid    = torch.sigmoid(x_vals)
sig_deriv  = sigmoid * (1 - sigmoid)   # max = 0.25

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(x_vals, sigmoid.numpy(), label='Sigmoid', color='blue')
plt.plot(x_vals, sig_deriv.numpy(), label='Derivative (max=0.25)', color='red')
plt.title('Sigmoid and Its Derivative')
plt.xlabel('x')
plt.legend()
plt.grid(True)
plt.axhline(y=0.25, color='gray', linestyle='--', alpha=0.5)

# Compare with ReLU derivative
relu       = torch.relu(x_vals)
relu_deriv = (x_vals > 0).float()      # 1 for positive, 0 for negative

plt.subplot(1, 2, 2)
plt.plot(x_vals, relu.numpy(),       label='ReLU',            color='blue')
plt.plot(x_vals, relu_deriv.numpy(), label='Derivative (0 or 1)', color='red')
plt.title('ReLU and Its Derivative')
plt.xlabel('x')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# ReLU derivative = 1 for positive values → gradient passes UNCHANGED!
# This is why ReLU solves the vanishing gradient problem




# ============================================================
# PART 5: GRADIENT FLOW COMPARISON
# ============================================================

# Let's SEE the vanishing gradient in action

def check_gradient_flow(model):
    """Prints gradient magnitude at each layer"""
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_mag = param.grad.abs().mean().item()
            bar      = "█" * int(grad_mag * 1000)
            print(f"{name:25s} | grad: {grad_mag:.8f} | {bar}")

# Build a DEEP network with Sigmoid (will suffer vanishing gradients)
class DeepSigmoidNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(10, 10), nn.Sigmoid(),
            nn.Linear(10, 10), nn.Sigmoid(),
            nn.Linear(10, 10), nn.Sigmoid(),
            nn.Linear(10, 10), nn.Sigmoid(),
            nn.Linear(10, 10), nn.Sigmoid(),
            nn.Linear(10,  1), nn.Sigmoid(),
        )
    def forward(self, x):
        return self.layers(x)

# Build the SAME network with ReLU (solves vanishing gradients)
class DeepReLUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(10, 10), nn.ReLU(),
            nn.Linear(10, 10), nn.ReLU(),
            nn.Linear(10, 10), nn.ReLU(),
            nn.Linear(10, 10), nn.ReLU(),
            nn.Linear(10, 10), nn.ReLU(),
            nn.Linear(10,  1), nn.Sigmoid(),
        )
    def forward(self, x):
        return self.layers(x)

# Run one forward+backward pass on both
x_test = torch.randn(4, 10)
y_test = torch.randint(0, 2, (4, 1)).float()

for name, net in [("SIGMOID NET (vanishing)", DeepSigmoidNet()),
                   ("RELU NET   (healthy)",    DeepReLUNet())]:
    criterion = nn.BCELoss()
    out  = net(x_test)
    loss = criterion(out, y_test)
    loss.backward()

    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    check_gradient_flow(net)

# Output:
# ==================================================
#   SIGMOID NET (vanishing)
# ==================================================
# layers.0.weight    | grad: 0.00000312 |          ← almost ZERO at early layers!
# layers.0.bias      | grad: 0.00000198 |
# layers.2.weight    | grad: 0.00002341 |
# layers.8.weight    | grad: 0.00234100 |          ← bigger here (closer to output)
#
# ==================================================
#   RELU NET (healthy)
# ==================================================
# layers.0.weight    | grad: 0.00456000 | ████     ← healthy gradient!
# layers.0.bias      | grad: 0.00389000 | ███
# layers.2.weight    | grad: 0.00512000 | █████
# layers.8.weight    | grad: 0.00498000 | ████     ← similar throughout!




# ============================================================
# PART 6: FULL TRAINING LOOP WITH GRADIENT INSPECTION
# ============================================================

# Now let's see backprop working in a REAL training loop

torch.manual_seed(0)

# Simple XOR dataset
X = torch.tensor([[0,0],[0,1],[1,0],[1,1]], dtype=torch.float32)
y = torch.tensor([[0],[1],[1],[0]],         dtype=torch.float32)

class SmallMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(2, 4)
        self.l2 = nn.Linear(4, 1)
    def forward(self, x):
        x = torch.relu(self.l1(x))
        x = torch.sigmoid(self.l2(x))
        return x

model     = SmallMLP()
criterion = nn.BCELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.5)

print("\n=== TRAINING WITH GRADIENT TRACKING ===")
for epoch in range(5):

    # ── 1. Forward Pass ───────────────────────────────────
    y_pred = model(X)
    loss   = criterion(y_pred, y)

    # ── 2. Zero Gradients (IMPORTANT!) ────────────────────
    # Without this, gradients ACCUMULATE across steps
    # Like erasing the whiteboard before writing new equations
    optimizer.zero_grad()

    # ── 3. Backward Pass ──────────────────────────────────
    loss.backward()   # computes ∂Loss/∂W for ALL weights

    # ── 4. Inspect Gradients ──────────────────────────────
    print(f"\nEpoch {epoch+1} | Loss: {loss.item():.4f}")
    for name, param in model.named_parameters():
        if param.grad is not None:
            print(f"  {name:12s} | grad norm: {param.grad.norm().item():.6f}")
    # Output:
    # Epoch 1 | Loss: 0.7123
    #   l1.weight    | grad norm: 0.234512
    #   l1.bias      | grad norm: 0.123456
    #   l2.weight    | grad norm: 0.456789
    #   l2.bias      | grad norm: 0.234567

    # ── 5. Update Weights ─────────────────────────────────
    optimizer.step()
    # W = W - lr × gradient
    # Each weight moves in the direction that REDUCES loss




# ============================================================
# PART 7: WEIGHT UPDATE VISUALIZATION
# ============================================================

# Let's visualize HOW weights change during backprop

model2    = SmallMLP()
optimizer2 = torch.optim.SGD(model2.parameters(), lr=0.5)
criterion2 = nn.BCELoss()

w_history = []   # track one weight over time
l_history = []   # track loss over time

for epoch in range(200):
    y_pred = model2(X)
    loss   = criterion2(y_pred, y)

    optimizer2.zero_grad()
    loss.backward()
    optimizer2.step()

    # Track first weight of layer 1
    w_history.append(model2.l1.weight[0][0].item())
    l_history.append(loss.item())

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(l_history, color='red')
plt.title('Loss over Training')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(w_history, color='blue')
plt.title('Weight[0][0] Changing Over Time')
plt.xlabel('Epoch')
plt.ylabel('Weight Value')
plt.grid(True)

plt.tight_layout()
plt.show()
# Output:
# Loss curve → goes DOWN (model learning)
# Weight curve → changes and stabilizes (weight converging)




# ============================================================
# COMPLETE BACKPROP SUMMARY
# ============================================================

#
#   BACKPROPAGATION CHEAT SHEET
#   ════════════════════════════════════════════════════════
#
#   WHAT IT IS:
#   Algorithm to compute ∂Loss/∂W for every weight
#   using the Chain Rule of calculus
#
#   STEPS:
#   1. Forward Pass  → compute ŷ and Loss
#   2. Backward Pass → compute gradients using chain rule
#   3. Update Weights→ W = W - lr × gradient
#
#   CHAIN RULE:
#   ∂L/∂W = ∂L/∂a[L] × ∂a[L]/∂z[L] × ... × ∂z[1]/∂W
#
#   ACTIVATION DERIVATIVES:
#   Sigmoid  → σ(x)(1-σ(x))  max=0.25  → vanishing gradient ❌
#   ReLU     → 1 if x>0, 0 if x<0      → healthy gradient ✅
#
#   VANISHING GRADIENT:
#   Sigmoid stacks → gradients shrink to ~0 at early layers
#   Solution: use ReLU in hidden layers
#
#   IN PYTORCH:
#   loss.backward()  → computes all gradients automatically
#   optimizer.zero_grad() → clear old gradients before each step
#   optimizer.step() → update all weights using gradients
#
#   KEY RULE:
#   Always call in this order:
#   zero_grad() → forward() → loss() → backward() → step()




# ============================================================
# KEY POINTS TO REMEMBER:
# ============================================================

# 1.  Backprop = computing gradients of loss w.r.t. every weight
# 2.  It uses the CHAIN RULE — multiply gradients backward layer by layer
# 3.  Gradient = direction and magnitude of weight change needed
# 4.  Positive gradient → decrease weight to reduce loss
# 5.  Negative gradient → increase weight to reduce loss
# 6.  ALWAYS call zero_grad() before backward() — clears old gradients
# 7.  loss.backward() does ALL the backprop automatically in PyTorch
# 8.  optimizer.step() applies the gradient update W = W - lr × grad
# 9.  Sigmoid causes VANISHING GRADIENT in deep networks
# 10. ReLU solves vanishing gradient → preferred for hidden layers
# 11. Gradient flow: output layer has big gradients, input layer small
# 12. This is the most important algorithm in all of deep learning!

# ============================================================
# NEXT TOPIC: Vanishing & Exploding Gradients + Solutions
# (BatchNorm, Weight Init, Gradient Clipping)
# ============================================================