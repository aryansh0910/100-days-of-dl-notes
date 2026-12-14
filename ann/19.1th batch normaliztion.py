# ============================================================
# BATCH NORMALIZATION — COMPLETE NOTES
# ============================================================


# ============================================================
# WHAT IS BATCH NORMALIZATION?
# ============================================================

# Batch Normalization (BatchNorm) = normalizes the activations
# of a layer for EACH MINI-BATCH during training

# ANALOGY:
# Students have scores 0-10 and 0-1000 in same class 📝
# Without normalizing, comparing/combining them is unstable
# BatchNorm = rescale everyone to the SAME range
# so the next layer always gets a consistent, predictable input


# ============================================================
# WHY DO WE NEED IT? — INTERNAL COVARIATE SHIFT
# ============================================================

# As training progresses, earlier layers' weights change
# → distribution of inputs to later layers keeps shifting
# → later layers must constantly "re-adapt"
# This is called INTERNAL COVARIATE SHIFT

# ANALOGY:
# Aiming at a target 🎯 that keeps moving — hard to converge
# BatchNorm "freezes" the target's position so each layer
# learns against a stable reference

# WITHOUT BatchNorm:
#   - training is slow (need low learning rate)
#   - sensitive to weight initialization
#   - hard to train very deep networks


# ============================================================
# THE MATH (what happens inside nn.BatchNorm1d/2d)
# ============================================================

# For a batch of activations x:
#   μ_B     = mean of the batch
#   σ²_B    = variance of the batch
#   x̂       = (x - μ_B) / sqrt(σ²_B + ε)     ← normalize
#   y       = γ * x̂ + β                       ← learnable scale & shift

# γ, β are LEARNED during training.
# If normalization isn't helpful for some layer, network can
# learn γ = std, β = mean → effectively undo it.
# So BatchNorm never hurts representational power, only helps training.

# ANALOGY:
# γ, β = a "dimmer switch" + "offset dial" 🎚️
# Normalization sets a default brightness
# γ, β let the network adjust it however it wants


# ============================================================
# TRAINING vs INFERENCE — THE KEY DIFFERENCE
# ============================================================

# TRAINING: μ, σ² computed from the CURRENT mini-batch
# INFERENCE: uses RUNNING AVERAGES (running_mean, running_var)
#            collected during training via exponential moving average
#
# THIS IS WHY model.train() / model.eval() MATTERS:
#   model.train() → uses current batch statistics
#   model.eval()  → uses stored running_mean/running_var
#
# ⚠️ Forgetting model.eval() at test time is a VERY common bug
# (especially bad with batch_size=1, since variance of 1 sample
# is undefined)


import torch
import torch.nn as nn


# ============================================================
# HOW YOU ACTUALLY USE IT IN A PROJECT
# ============================================================

# Just drop nn.BatchNorm1d / nn.BatchNorm2d into your model,
# right after Linear/Conv, before the activation.

# --- MLP (tabular / fully-connected) ---
class MLPWithBatchNorm(nn.Module):
    def __init__(self, input_dim=20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128, bias=False),   # bias=False: BN's beta replaces it
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Linear(32, 1)   # final layer: no BN, no activation
        )

    def forward(self, x):
        return self.net(x)


# --- CNN (images) ---
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),   # per-channel gamma/beta
            nn.ReLU(),

            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# TRAINING LOOP — where train()/eval() actually matters
# ============================================================

model = MLPWithBatchNorm()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.BCEWithLogitsLoss()

# --- during training ---
model.train()                      # tells BatchNorm: use batch stats
for epoch in range(1):              # example loop shape
    for x_batch, y_batch in [(torch.randn(32, 20), torch.randn(32, 1))]:
        optimizer.zero_grad()
        preds = model(x_batch)
        loss = loss_fn(preds, y_batch)
        loss.backward()
        optimizer.step()

# --- during inference / evaluation ---
model.eval()                        # tells BatchNorm: use running stats
with torch.no_grad():
    x_test = torch.randn(1, 20)     # even a single sample works fine now
    prediction = model(x_test)

# WHAT WOULD HAPPEN IF YOU FORGOT model.eval():
# - BatchNorm would try to compute mean/var from your test batch
# - with batch_size=1, variance is undefined → garbage/unstable predictions
# - this is one of the most common silent bugs in PyTorch projects


# ============================================================
# BATCHNORM VARIANTS — pick based on your data shape
# ============================================================

# nn.BatchNorm1d → (batch, features)              → MLPs
# nn.BatchNorm2d → (batch, channels, H, W)         → CNNs
# nn.BatchNorm3d → (batch, channels, D, H, W)      → 3D/video CNNs

# If batch size is very small (e.g. 2-4), BatchNorm's stats get
# noisy/unreliable. Alternatives that don't depend on batch size:
ln = nn.LayerNorm(normalized_shape=128)   # used heavily in Transformers
# nn.GroupNorm(num_groups, num_channels)   # good for small-batch CNNs
# nn.InstanceNorm2d(num_channels)          # used in style transfer


# ============================================================
# COMPLETE BATCHNORM CHEAT SHEET
# ============================================================

#  CONCEPT              DESCRIPTION
#  ─────────────────────────────────────────────────────────
#  What it does          Normalizes activations per mini-batch
#  Formula               x̂ = (x-μ_B)/√(σ²_B+ε);  y = γx̂+β
#  Learnable params      γ (scale), β (shift) — per feature/channel
#  Train mode            Uses CURRENT batch's mean/var
#  Eval mode             Uses stored running_mean/running_var
#  Placement             Linear/Conv → BatchNorm → Activation
#  Bias in prev layer    Set bias=False (redundant with β)
#  Small batch size      Unreliable stats → use LayerNorm/GroupNorm
#  1D data (MLP)         nn.BatchNorm1d
#  Image data (CNN)      nn.BatchNorm2d
#  Video/3D data         nn.BatchNorm3d
#  Common bug            Forgetting model.eval() at inference


# ============================================================
# KEY POINTS TO REMEMBER
# ============================================================

# 1.  BatchNorm normalizes layer activations per mini-batch
# 2.  γ, β are learnable — network can undo normalization if needed
# 3.  Reduces internal covariate shift → more stable training
# 4.  Training uses batch stats; inference uses running (EMA) stats
# 5.  model.train() vs model.eval() controls which stats are used
# 6.  Standard placement: Linear/Conv → BatchNorm → Activation
# 7.  Set bias=False in the layer just before BatchNorm
# 8.  BatchNorm1d = MLPs, BatchNorm2d = CNNs, BatchNorm3d = video/3D
# 9.  Small batch sizes make BatchNorm stats unreliable
# 10. Alternatives: LayerNorm (Transformers), GroupNorm, InstanceNorm
# 11. Forgetting model.eval() at test time is a very common bug

# ============================================================
# NEXT TOPIC: Dropout Regularization
# ============================================================