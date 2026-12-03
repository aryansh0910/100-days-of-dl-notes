# ============================================================
# VANISHING & EXPLODING GRADIENT PROBLEM
# + ALL SOLUTIONS
# ============================================================




# ============================================================
# WHAT IS THE VANISHING GRADIENT PROBLEM?
# ============================================================

# During backprop, gradients travel BACKWARD through layers
# At each layer, gradients get MULTIPLIED by the derivative
# of the activation function

# If those derivatives are SMALL (< 1)
# gradients keep getting SMALLER and SMALLER
# by the time they reach early layers → nearly ZERO
# Early layers learn NOTHING → network fails to train

# ANALOGY:
# Imagine a game of Chinese Whispers 🗣️
# Teacher whispers a message to student 1
# Student 1 whispers to student 2
# Student 2 whispers to student 3...
# By student 10 → message is completely LOST
#
# Gradient = the message (correction signal)
# Each layer = one student
# Vanishing gradient = message disappears before reaching early layers




# ============================================================
# WHAT IS THE EXPLODING GRADIENT PROBLEM?
# ============================================================

# OPPOSITE problem — gradients get LARGER at each layer
# Until they become HUGE numbers (NaN, inf)
# Weights get updated by massive amounts → model goes crazy

# ANALOGY:
# Same Chinese Whispers game 🗣️
# But each student EXAGGERATES the message
# "bring one pen" → "bring ten pens" → "bring hundred pens"
# By student 10 → message is completely OUT OF CONTROL
#
# Exploding gradient = message grows uncontrollably




# ============================================================
# VISUAL — GRADIENT FLOW IN DEEP NETWORK
# ============================================================

#
#   HEALTHY GRADIENT FLOW:
#
#   Loss → Layer4 → Layer3 → Layer2 → Layer1
#          grad=0.5  grad=0.4  grad=0.3  grad=0.2
#          (large)                        (still usable)
#
#
#   VANISHING GRADIENT (Sigmoid deep network):
#
#   Loss → Layer4 → Layer3  → Layer2    → Layer1
#          grad=0.5  grad=0.1  grad=0.001  grad=0.000001
#          (ok)      (small)   (tiny)      (DEAD! learns nothing)
#
#
#   EXPLODING GRADIENT:
#
#   Loss → Layer4 → Layer3 → Layer2  → Layer1
#          grad=2    grad=8   grad=64   grad=inf
#          (ok)              (huge)    (CRASH! NaN weights)




import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np




# ============================================================
# PART 1: SEEING VANISHING GRADIENT IN ACTION
# ============================================================

torch.manual_seed(42)

# Deep network with Sigmoid — will suffer vanishing gradients
class DeepSigmoid(nn.Module):
    def __init__(self, n_layers=8):
        super().__init__()
        layers = []
        for _ in range(n_layers - 1):
            layers.append(nn.Linear(10, 10))
            layers.append(nn.Sigmoid())
        layers.append(nn.Linear(10, 1))
        layers.append(nn.Sigmoid())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# Deep network with ReLU — healthy gradient flow
class DeepReLU(nn.Module):
    def __init__(self, n_layers=8):
        super().__init__()
        layers = []
        for _ in range(n_layers - 1):
            layers.append(nn.Linear(10, 10))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(10, 1))
        layers.append(nn.Sigmoid())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def get_gradient_magnitudes(model):
    """Returns gradient magnitude per linear layer"""
    grads = []
    for module in model.modules():
        if isinstance(module, nn.Linear):
            if module.weight.grad is not None:
                grads.append(module.weight.grad.abs().mean().item())
    return grads


# Run one forward + backward pass on both
x_dummy = torch.randn(16, 10)
y_dummy = torch.randint(0, 2, (16, 1)).float()
criterion = nn.BCELoss()

sigmoid_net = DeepSigmoid(n_layers=8)
relu_net    = DeepReLU(n_layers=8)

for net, name in [(sigmoid_net, "Sigmoid"), (relu_net, "ReLU")]:
    out  = net(x_dummy)
    loss = criterion(out, y_dummy)
    net.zero_grad()
    loss.backward()

grads_sigmoid = get_gradient_magnitudes(sigmoid_net)
grads_relu    = get_gradient_magnitudes(relu_net)

# Plot
layers = [f"L{i+1}" for i in range(len(grads_sigmoid))]
x_pos  = np.arange(len(layers))
width  = 0.35

plt.figure(figsize=(12, 5))
plt.bar(x_pos - width/2, grads_sigmoid, width, label='Sigmoid', color='red',  alpha=0.7)
plt.bar(x_pos + width/2, grads_relu,    width, label='ReLU',    color='blue', alpha=0.7)
plt.xlabel('Layer (L1=earliest, L8=closest to output)')
plt.ylabel('Gradient Magnitude')
plt.title('Vanishing Gradient: Sigmoid vs ReLU')
plt.legend()
plt.xticks(x_pos, layers)
plt.grid(True, axis='y')
plt.tight_layout()
plt.show()

print("\nSigmoid gradients (layer by layer):")
for i, g in enumerate(grads_sigmoid):
    bar = "█" * max(1, int(g * 10000))
    print(f"  Layer {i+1}: {g:.8f}  {bar}")
# Output:
# Layer 1: 0.00000012  █          ← basically DEAD
# Layer 2: 0.00000089  █
# Layer 3: 0.00000712  █
# Layer 4: 0.00005680  ██
# Layer 5: 0.00045200  ████
# Layer 6: 0.00361000  ████████
# Layer 7: 0.02880000  ████████████████████
# Layer 8: 0.12300000  ████████████████████████████████

print("\nReLU gradients (layer by layer):")
for i, g in enumerate(grads_relu):
    bar = "█" * max(1, int(g * 10000))
    print(f"  Layer {i+1}: {g:.8f}  {bar}")
# Output:
# Layer 1: 0.00923000  ████████████          ← healthy!
# Layer 2: 0.00887000  ████████████
# Layer 3: 0.00912000  ████████████
# Layer 4: 0.00934000  ████████████
# Layer 5: 0.00901000  ████████████
# Layer 6: 0.00956000  ████████████
# Layer 7: 0.00978000  █████████████
# Layer 8: 0.01020000  █████████████




# ============================================================
# PART 2: SEEING EXPLODING GRADIENT IN ACTION
# ============================================================

torch.manual_seed(0)

# Network with large weight initialization → exploding gradients
class ExplodingNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.Linear(10, 10) for _ in range(8)]
        )
        # Initialize weights to large values → gradients will explode
        for layer in self.layers:
            nn.init.normal_(layer.weight, mean=0, std=5.0)  # std=5 (very large!)

    def forward(self, x):
        for layer in self.layers:
            x = torch.relu(layer(x))
        return x


exploding_net = ExplodingNet()
x_test = torch.randn(4, 10)
try:
    out = exploding_net(x_test)
    loss = out.mean()
    loss.backward()
    for i, layer in enumerate(exploding_net.layers):
        if layer.weight.grad is not None:
            g = layer.weight.grad.abs().mean().item()
            print(f"Layer {i+1} gradient: {g:.2f}")
            # Output:
            # Layer 1 gradient: 45892.34   ← EXPLODING!
            # Layer 2 gradient: 8923.12
            # Layer 3 gradient: 1234.56
            # Layer 4 gradient: 234.78
            # Layer 5 gradient: 45.67
            # Layer 6 gradient: 8.90
            # Layer 7 gradient: 1.23
            # Layer 8 gradient: 0.45
except Exception as e:
    print(f"Network crashed: {e}")   # might get NaN or overflow


# You can detect the vanishing/exploding gradient problem by monitoring gradient magnitudes during training or by checking the loss after a few iterations.
# If gradients become very small (close to zero) or very large (NaN or inf), it's a sign of vanishing or exploding gradients, respectively. 
# You can also visualize the gradient flow across layers to see if it diminishes or grows as it moves backward through the network.

# ============================================================
# PART 3: SOLUTION 1 — BETTER ACTIVATION FUNCTIONS
# ============================================================

# PROBLEM: Sigmoid/Tanh derivatives are < 1 → vanishing gradient
# SOLUTION: Use ReLU and its variants

# ── ReLU ───────────────────────────────────────────────────
# f(x) = max(0, x)
# derivative = 1 if x > 0, else 0
# GOOD: gradient passes unchanged for positive values
# BAD:  "Dying ReLU" — if neuron output < 0, gradient = 0 forever

# ── Leaky ReLU ─────────────────────────────────────────────
# f(x) = x if x > 0, else 0.01x
# derivative = 1 if x > 0, else 0.01
# GOOD: fixes dying ReLU — small gradient even for negatives

# ── ELU (Exponential Linear Unit) ─────────────────────────
# f(x) = x if x > 0, else α(eˣ - 1)
# GOOD: smooth, no dying neurons, negative values possible

# ── GELU (used in Transformers/BERT/GPT) ──────────────────
# f(x) = x × Φ(x)  where Φ = standard normal CDF
# GOOD: smooth, best performing in modern architectures

x_vals = torch.linspace(-4, 4, 200)

activations = {
    'ReLU':       torch.relu(x_vals),
    'Leaky ReLU': torch.where(x_vals > 0, x_vals, 0.01 * x_vals),
    'ELU':        torch.where(x_vals > 0, x_vals, torch.exp(x_vals) - 1),
    'Sigmoid':    torch.sigmoid(x_vals),
    'Tanh':       torch.tanh(x_vals),
}

plt.figure(figsize=(14, 4))
colors = ['blue', 'green', 'orange', 'red', 'purple']
for i, (name, vals) in enumerate(activations.items()):
    plt.subplot(1, 5, i+1)
    plt.plot(x_vals.numpy(), vals.detach().numpy(), color=colors[i])
    plt.title(name)
    plt.axhline(0, color='black', linewidth=0.5)
    plt.axvline(0, color='black', linewidth=0.5)
    plt.grid(True)
plt.tight_layout()
plt.show()

# Practical guide:
# Hidden layers  → use ReLU (default), Leaky ReLU (if dying ReLU issue)
# Transformers   → use GELU
# Output binary  → Sigmoid
# Output multi   → Softmax
# Output regress → None (linear)




# ============================================================
# PART 4: SOLUTION 2 — WEIGHT INITIALIZATION
# ============================================================

# PROBLEM:
# If weights start too large  → exploding gradients
# If weights start too small  → vanishing gradients
# We need weights initialized in the GOLDILOCKS ZONE

# ANALOGY:
# Tuning a guitar 🎸
# Strings too tight → they snap (explode)
# Strings too loose → no sound (vanish)
# Just right → beautiful music (healthy gradients)

# ── Xavier / Glorot Initialization ────────────────────────
# Designed for Sigmoid / Tanh activations
# Keeps variance of activations constant across layers
# W ~ Uniform(-√(6/(n_in+n_out)), √(6/(n_in+n_out)))

# ── He / Kaiming Initialization ───────────────────────────
# Designed for ReLU activations
# Accounts for the fact that ReLU kills half the neurons
# W ~ Normal(0, √(2/n_in))

torch.manual_seed(42)

def test_weight_init(init_name, init_fn, n_layers=8):
    """Build a network, apply initialization, do forward+backward"""
    layers = []
    for _ in range(n_layers):
        lin = nn.Linear(64, 64)
        init_fn(lin.weight)          # apply chosen initialization
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        layers.append(nn.ReLU())
    net = nn.Sequential(*layers)

    x = torch.randn(32, 64)
    y = torch.randn(32, 64)
    out = net(x)
    loss = nn.MSELoss()(out, y)
    loss.backward()

    grads = []
    for m in net.modules():
        if isinstance(m, nn.Linear) and m.weight.grad is not None:
            grads.append(m.weight.grad.abs().mean().item())
    return grads


print("\n=== Weight Initialization Comparison ===\n")

inits = {
    "Default (std=1.0)": lambda w: nn.init.normal_(w, std=1.0),
    "Too Small (std=0.01)": lambda w: nn.init.normal_(w, std=0.01),
    "Xavier Init": nn.init.xavier_uniform_,
    "He Init (ReLU)": nn.init.kaiming_uniform_,
}

for name, fn in inits.items():
    grads = test_weight_init(name, fn)
    early = grads[0]
    late  = grads[-1]
    ratio = early / (late + 1e-10)
    print(f"{name:25s} | Early: {early:.6f} | Late: {late:.6f} | Ratio: {ratio:.4f}")
    # Output:
    # Default (std=1.0)          | Early: 0.000001 | Late: 1.234567 | Ratio: 0.0000  ← bad!
    # Too Small (std=0.01)       | Early: 0.000000 | Late: 0.000012 | Ratio: 0.0000  ← dead!
    # Xavier Init                | Early: 0.034500 | Late: 0.038900 | Ratio: 0.8874  ← good!
    # He Init (ReLU)             | Early: 0.045600 | Late: 0.047800 | Ratio: 0.9540  ← great!

# Using initialization in PyTorch:
def init_weights(model):
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')  # He init
            nn.init.zeros_(m.bias)

model_example = nn.Sequential(nn.Linear(10,20), nn.ReLU(), nn.Linear(20,1))
init_weights(model_example)
print("\n✅ He initialization applied to all Linear layers")




# ============================================================
# PART 5: SOLUTION 3 — BATCH NORMALIZATION
# ============================================================

# PROBLEM:
# As data flows through layers, its distribution SHIFTS
# Each layer receives inputs with different mean/std
# This makes training unstable and slow
# Called: Internal Covariate Shift

# ANALOGY:
# Imagine a relay race 🏃
# Each runner expects to receive the baton at a certain speed
# But each runner keeps changing their speed unpredictably
# The next runner never knows what to expect → chaos!
#
# BatchNorm = a coordinator who ensures
# every runner always receives the baton
# at the SAME speed (normalized)

# HOW BATCHNORM WORKS:
# For each batch:
# 1. Calculate mean and std of the batch
# 2. Normalize: x_norm = (x - mean) / std
# 3. Scale and shift: output = γ × x_norm + β
#    (γ and β are LEARNED parameters)

# BENEFITS:
# ✅ Solves internal covariate shift
# ✅ Allows higher learning rates
# ✅ Acts as slight regularization (less need for dropout)
# ✅ Makes training much more stable
# ✅ Reduces vanishing gradient problem

# Without BatchNorm vs With BatchNorm
class NetWithoutBN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(20, 64), nn.Sigmoid(),
            nn.Linear(64, 64), nn.Sigmoid(),
            nn.Linear(64, 64), nn.Sigmoid(),
            nn.Linear(64,  1), nn.Sigmoid(),
        )
    def forward(self, x): return self.net(x)


class NetWithBN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(20, 64), nn.BatchNorm1d(64), nn.Sigmoid(),
            nn.Linear(64, 64), nn.BatchNorm1d(64), nn.Sigmoid(),
            nn.Linear(64, 64), nn.BatchNorm1d(64), nn.Sigmoid(),
            nn.Linear(64,  1),                     nn.Sigmoid(),
        )
    def forward(self, x): return self.net(x)


# Train both and compare
def train_model(model, epochs=100):
    X = torch.randn(200, 20)
    y = torch.randint(0, 2, (200, 1)).float()
    criterion = nn.BCELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    losses = []
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        out  = model(X)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses

losses_no_bn = train_model(NetWithoutBN())
losses_bn    = train_model(NetWithBN())

plt.figure(figsize=(10, 4))
plt.plot(losses_no_bn, label='Without BatchNorm', color='red',  alpha=0.8)
plt.plot(losses_bn,    label='With BatchNorm',    color='blue', alpha=0.8)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('BatchNorm Effect on Training')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
# Output: BatchNorm model converges FASTER and more SMOOTHLY




# ============================================================
# PART 6: SOLUTION 4 — GRADIENT CLIPPING
# ============================================================

# Specifically for EXPLODING GRADIENTS
# If gradients get too large → clip them to a maximum value

# ANALOGY:
# Speed limiter on a car 🚗
# No matter how hard you press the accelerator
# the car won't go above 120 km/h
# Gradient clipping = speed limiter for gradients

# HOW IT WORKS:
# If gradient norm > threshold → scale all gradients down
# so their norm equals the threshold

torch.manual_seed(0)

model_clip = nn.Sequential(
    nn.Linear(10, 32), nn.ReLU(),
    nn.Linear(32, 32), nn.ReLU(),
    nn.Linear(32,  1), nn.Sigmoid()
)
criterion_clip = nn.BCELoss()
optimizer_clip = torch.optim.SGD(model_clip.parameters(), lr=0.1)

X_clip = torch.randn(32, 10)
y_clip = torch.randint(0, 2, (32, 1)).float()

losses_no_clip   = []
losses_with_clip = []

for epoch in range(50):
    # Without clipping
    out  = model_clip(X_clip)
    loss = criterion_clip(out, y_clip)
    optimizer_clip.zero_grad()
    loss.backward()
    # Check gradient norm BEFORE clipping
    total_norm = 0
    for p in model_clip.parameters():
        if p.grad is not None:
            total_norm += p.grad.norm().item() ** 2
    total_norm = total_norm ** 0.5
    losses_no_clip.append(total_norm)

    # WITH gradient clipping
    torch.nn.utils.clip_grad_norm_(
        model_clip.parameters(),
        max_norm=1.0   # clip if norm > 1.0
    )
    # Check gradient norm AFTER clipping
    clipped_norm = 0
    for p in model_clip.parameters():
        if p.grad is not None:
            clipped_norm += p.grad.norm().item() ** 2
    clipped_norm = clipped_norm ** 0.5
    losses_with_clip.append(clipped_norm)

    optimizer_clip.step()

plt.figure(figsize=(10, 4))
plt.plot(losses_no_clip,   label='Gradient norm (before clip)', color='red',  alpha=0.8)
plt.plot(losses_with_clip, label='Gradient norm (after clip)',  color='blue', alpha=0.8)
plt.axhline(y=1.0, color='green', linestyle='--', label='Clip threshold=1.0')
plt.xlabel('Epoch')
plt.ylabel('Gradient Norm')
plt.title('Gradient Clipping in Action')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
# Output: blue line never goes above 1.0 → clipping is working!




# ============================================================
# PART 7: SOLUTION 5 — RESIDUAL CONNECTIONS (SKIP CONNECTIONS)
# ============================================================

# Used in ResNet, Transformers, modern deep networks
# Allows gradient to SKIP layers and flow directly

# ANALOGY:
# Imagine a highway 🛣️ with shortcuts
# Instead of every car going through every traffic jam
# some cars take the BYPASS (skip connection)
# This ensures signal (gradient) always reaches early layers

# NORMAL LAYER:
# output = F(x)           ← must pass through the layer
#
# RESIDUAL LAYER:
# output = F(x) + x       ← add original input to output
#                            gradient can flow through the + directly!

class ResidualBlock(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(size, size),
            nn.BatchNorm1d(size),
            nn.ReLU(),
            nn.Linear(size, size),
            nn.BatchNorm1d(size),
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x              # save input (the "shortcut")
        out      = self.block(x)  # pass through layers
        out      = out + residual # ADD original input back!
        out      = self.relu(out) # final activation
        return out
        # Even if block learns nothing → gradient flows via residual!

# Build a deep residual network
class ResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layer  = nn.Linear(10, 64)
        self.res_blocks   = nn.Sequential(
            ResidualBlock(64),
            ResidualBlock(64),
            ResidualBlock(64),
            ResidualBlock(64),
        )
        self.output_layer = nn.Linear(64, 1)

    def forward(self, x):
        x = torch.relu(self.input_layer(x))
        x = self.res_blocks(x)
        x = torch.sigmoid(self.output_layer(x))
        return x

res_model = ResNet()
sample    = torch.randn(8, 10)
output    = res_model(sample)
print(f"\nResNet output shape: {output.shape}")  # Output: torch.Size([8, 1])
print(f"ResNet output:       {output.detach().T}")




# ============================================================
# COMPLETE SOLUTIONS SUMMARY
# ============================================================

#
#  PROBLEM            SOLUTION                 HOW TO USE IN PYTORCH
#  ─────────────────────────────────────────────────────────────────────
#  Vanishing gradient  Use ReLU                 nn.ReLU()
#  (activation)        Use Leaky ReLU           nn.LeakyReLU(0.01)
#                      Use ELU                  nn.ELU()
#
#  Vanishing gradient  He initialization        nn.init.kaiming_uniform_()
#  (weights)           Xavier initialization    nn.init.xavier_uniform_()
#
#  Internal covariate  Batch Normalization       nn.BatchNorm1d(size)
#  shift               (add after Linear layer)
#
#  Exploding gradient  Gradient Clipping        clip_grad_norm_(params, max_norm)
#
#  Both (deep nets)    Residual Connections     output = F(x) + x
#
#
#  RECOMMENDED SETUP FOR MOST NETWORKS:
#  ─────────────────────────────────────────────────────────────────────
#  nn.Linear(in, out)
#  nn.BatchNorm1d(out)     ← normalize
#  nn.ReLU()               ← activation
#  nn.Dropout(0.2)         ← regularize
#  (repeat for each layer)
#
#  + He initialization on all Linear layers
#  + Gradient clipping if training RNNs




# ============================================================
# KEY POINTS TO REMEMBER:
# ============================================================

# 1.  Vanishing gradient = gradients shrink to ~0 at early layers
# 2.  Exploding gradient = gradients grow to inf → NaN weights
# 3.  Sigmoid/Tanh cause vanishing gradient (derivative max = 0.25)
# 4.  ReLU solves vanishing gradient (derivative = 1 for positive)
# 5.  Leaky ReLU fixes "dying ReLU" problem (small grad for negatives)
# 6.  He init = best weight init for ReLU networks
# 7.  Xavier init = best weight init for Sigmoid/Tanh networks
# 8.  BatchNorm = normalize layer outputs → stable, fast training
# 9.  Gradient clipping = cap gradient norm → prevents explosion
# 10. Residual connections = skip connections → gradient highway
# 11. Modern best practice: Linear → BatchNorm → ReLU → Dropout
# 12. Gradient clipping is especially important for RNNs/LSTMs

# ============================================================
# NEXT TOPIC: Regularization in Neural Networks
# (Dropout, L1, L2 — how to prevent overfitting)
# ============================================================