# ============================================================
# WEIGHT INITIALIZATION — COMPLETE NOTES
# ============================================================


# ============================================================
# WHAT IS WEIGHT INITIALIZATION?
# ============================================================

# Weight initialization = the starting values of all weights
# in a neural network BEFORE training begins

# ANALOGY:
# Starting a new job 💼 — if you start with zero/wrong skills,
# you're useless or actively make things worse on day 1
# Bad init  → training slow, unstable, or fails completely
# Good init → training fast, stable, converges well


# ============================================================
# WHY IT MATTERS
# ============================================================

# Where you START affects:
#   1. How fast you converge
#   2. Whether you reach a good minimum
#   3. Whether training works at all

# TWO MAIN FAILURE MODES:
#
# VANISHING GRADIENTS: weights too small
#   → activations shrink at each layer → gradients ~0
#   → early layers learn NOTHING
#
# EXPLODING GRADIENTS: weights too large
#   → activations explode at each layer → gradients huge/NaN
#   → training crashes

# ANALOGY: tuning a guitar 🎸
# Too loose (small weights) = no sound (vanishing)
# Too tight (large weights) = string snaps (exploding)

# KEY INSIGHT:
# We want the VARIANCE of activations to stay roughly the
# SAME across all layers. Good init = preserves variance.


import torch
import torch.nn as nn


# ============================================================
# WHY ZERO / CONSTANT INIT FAILS (never do this)
# ============================================================

# If all weights start equal (e.g. all 0, or all 0.5),
# every neuron in a layer computes the EXACT SAME thing.
# Backprop updates them all identically → they never differ.
# This is called the SYMMETRY PROBLEM.
# ANALOGY: a classroom where every student gives the same
# answer — the teacher can't tell them apart, nothing is learned.

# RULE: weights must start DIFFERENT from each other
# (random) so each neuron can specialize.

# You'll basically never call these directly in real projects
# except to understand why they're wrong:
#   nn.init.zeros_(layer.weight)      # ❌ breaks symmetry
#   nn.init.constant_(layer.weight, 0.5)   # ❌ same problem


# ============================================================
# XAVIER / GLOROT INIT — for Sigmoid / Tanh
# ============================================================

# KEY IDEA: scale weight variance based on fan_in + fan_out
# so activation variance stays stable forward AND backward.
# ANALOGY: a megaphone 📢 that adjusts volume to room size,
# so the loudness (variance) stays consistent everywhere.

# WHEN TO USE: ✅ Sigmoid, ✅ Tanh   ❌ NOT for ReLU

layer = nn.Linear(128, 64)
nn.init.xavier_uniform_(layer.weight)   # or xavier_normal_
nn.init.zeros_(layer.bias)


# ============================================================
# HE / KAIMING INIT — for ReLU family
# ============================================================

# WHY XAVIER FAILS FOR RELU:
# ReLU kills all negative values → zeroes out ~half the
# activations → halves the variance at each layer.
# Xavier doesn't account for this, so it still vanishes.

# KEY IDEA: since ReLU kills half the neurons, start with
# TWICE the variance to compensate.
# ANALOGY: a chef 🍽️ who knows half the guests are vegetarian,
# so he prepares double the food to make sure everyone eats.

# WHEN TO USE: ✅ ReLU, ✅ LeakyReLU, ✅ PReLU   ❌ NOT for Sigmoid/Tanh

layer = nn.Linear(128, 64)
nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')   # or kaiming_normal_
nn.init.zeros_(layer.bias)


# ============================================================
# LECUN INIT — for SELU
# ============================================================

# Same family as He, but no "×2" compensation (SELU doesn't
# kill half the activations the way ReLU does).
# WHEN TO USE: ✅ SELU only

layer = nn.Linear(128, 64)
nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='linear')


# ============================================================
# ORTHOGONAL INIT — for RNNs / very deep nets
# ============================================================

# Weights form an orthogonal matrix (rows perpendicular to
# each other) → preserves gradient norms over many steps.
# ANALOGY: furniture placed 🛋️ so every piece faces a
# different direction — no overlap, maximum diversity.
# WHEN TO USE: ✅ RNNs/LSTMs, ✅ very deep networks

layer = nn.Linear(64, 64)
nn.init.orthogonal_(layer.weight)


# ============================================================
# HOW YOU ACTUALLY USE THIS IN A REAL PROJECT
# ============================================================

# Don't init layers one by one — write a function that walks
# the whole model and applies the correct rule based on your
# activation function. Call it once, right after building the model.

def init_weights(model, activation='relu'):
    """
    Apply correct initialization based on activation function.
    activation: 'relu', 'tanh', 'sigmoid', 'selu'
    """
    for m in model.modules():
        if isinstance(m, nn.Linear):
            if activation in ['relu', 'leaky_relu']:
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
            elif activation in ['tanh', 'sigmoid']:
                nn.init.xavier_uniform_(m.weight)
            elif activation == 'selu':
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='linear')

            if m.bias is not None:
                nn.init.zeros_(m.bias)   # bias is ALWAYS zero

        elif isinstance(m, nn.BatchNorm1d):
            nn.init.ones_(m.weight)      # BatchNorm scale=1
            nn.init.zeros_(m.bias)       # BatchNorm shift=0

        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0, std=0.01)


class RealNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(20, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.BatchNorm1d(64),  nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64,  32), nn.BatchNorm1d(32),  nn.ReLU(),
            nn.Linear(32,   1), nn.Sigmoid()
        )
        init_weights(self, activation='relu')   # apply once, right here

    def forward(self, x):
        return self.net(x)


model = RealNetwork()
# That's it — every Linear layer in the model now has He init,
# every bias is zero, every BatchNorm is scale=1/shift=0.
# You never need to touch individual layers again.


# ============================================================
# COMPLETE INITIALIZATION CHEAT SHEET
# ============================================================

#  INIT METHOD    USE WITH         PYTORCH CALL
#  ──────────────────────────────────────────────────
#  Xavier         Sigmoid/Tanh     xavier_uniform_(w) / xavier_normal_(w)
#  He (Kaiming)   ReLU family ✅   kaiming_uniform_(w, nonlinearity='relu')
#  LeCun          SELU             kaiming_normal_(w, mode='fan_in', nonlinearity='linear')
#  Orthogonal     RNNs             orthogonal_(w)
#  Bias           always           zeros_(bias)
#  BatchNorm      always           weight=ones_, bias=zeros_

#  QUICK DECISION GUIDE:
#  Hidden activation = ReLU/LeakyReLU  → He init ✅
#  Hidden activation = Sigmoid/Tanh    → Xavier init ✅
#  Hidden activation = SELU            → LeCun init ✅
#  Using RNNs/LSTMs                    → Orthogonal init ✅


# ============================================================
# KEY POINTS TO REMEMBER
# ============================================================

# 1.  Weight init = starting values of weights before training
# 2.  Zero/constant init = breaks symmetry, never use
# 3.  Too small weights → vanishing gradients
# 4.  Too large weights → exploding gradients
# 5.  Xavier = for Sigmoid/Tanh, keeps variance stable
# 6.  He = for ReLU, compensates for half the neurons dying
# 7.  LeCun = for SELU (enables self-normalization)
# 8.  Orthogonal = best for RNNs, preserves gradient norms
# 9.  Bias is always initialized to zero
# 10. Write one init_weights() function, apply once to whole model

# ============================================================
# NEXT TOPIC: Batch Normalization (already covered above)
# ============================================================