# ============================================================
# REGULARIZATION IN DEEP LEARNING
# ============================================================

# ============================================================
# WHAT IS IT?
# Regularization = techniques that PENALIZE the model
# for becoming too complex, forcing it to stay simple
# and generalize better on new data.
# ============================================================

# ============================================================
# REAL LIFE ANALOGY:
# Imagine a student who memorizes EXACT answers from
# past papers instead of understanding concepts.
# → Gets 100% on past papers (training data)
# → Fails on new exam questions (test data)
# → This is OVERFITTING
#
# Regularization is like a strict teacher who says:
# "Your answer is correct BUT too long and complicated.
#  I will deduct marks for unnecessary complexity."
# → Student is FORCED to write simple, general answers
# → Performs better on new questions too
# ============================================================

# ============================================================
# WHY DO WE USE IT?
# Neural networks have millions of weights. 
# Without control, weights grow very large. 
# Large weights = model fits training data TOO perfectly
#              = fails on new unseen data = OVERFITTING
#
# Regularization adds a PENALTY to the loss function
# for having large weights → forces weights to stay small
# → model stays simple → generalizes better
# ============================================================

# ============================================================
# TWO TYPES WE WILL COVER:
#
# 1. L2 Regularization (Weight Decay)
#    → Penalizes sum of SQUARED weights
#    → Pushes weights close to zero but not exactly zero
#    → Most commonly used
#    → Built into PyTorch optimizer as "weight_decay"
#
# 2. L1 Regularization
#    → Penalizes sum of ABSOLUTE weights
#    → Can push weights to EXACTLY zero (feature selection)
#    → Must be added manually in PyTorch
#
# ANALOGY:
# L2 = Teacher says "keep answers short" (shrink everything)
# L1 = Teacher says "cut irrelevant points completely" (remove some)
# ============================================================


# ============================================================
# IMPORTS
# ============================================================

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ============================================================
# STEP 1 — PREPARE AND SCALE DATA
# ============================================================

X, y = make_classification(n_samples=1000, n_features=10, random_state=42)

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)  # fit on train only
X_val   = scaler.transform(X_val)        # apply same scale to val

X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
X_val_t   = torch.tensor(X_val,   dtype=torch.float32)
y_val_t   = torch.tensor(y_val,   dtype=torch.float32).unsqueeze(1)


# ============================================================
# STEP 2 — BUILD THE NEURAL NETWORK
# ============================================================

class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(10, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)


# ============================================================
# METHOD 1 — L2 REGULARIZATION (Weight Decay)
# ============================================================

# HOW IT WORKS MATHEMATICALLY:
# Normal Loss   = BCELoss
# L2 Loss       = BCELoss + lambda * sum(weights²)
# lambda        = how strong the penalty is (weight_decay value)
#
# PyTorch makes this VERY easy.
# Just pass weight_decay to the optimizer. That's it.
# PyTorch adds the L2 penalty automatically behind the scenes.

print("=" * 55)
print("METHOD 1 — L2 REGULARIZATION (Weight Decay)")
print("=" * 55)

model_l2  = SimpleNN()
criterion = nn.BCELoss()

# weight_decay = lambda = strength of L2 penalty
# Common values → 1e-4, 1e-3, 1e-2
# Higher weight_decay = stronger penalty = simpler model
optimizer_l2 = optim.Adam(model_l2.parameters(),
                           lr=0.001,
                           weight_decay=1e-4)   # ← L2 regularization here

for epoch in range(1, 51):

    model_l2.train()
    optimizer_l2.zero_grad()
    preds      = model_l2(X_train_t)
    train_loss = criterion(preds, y_train_t)
    train_loss.backward()
    optimizer_l2.step()

    model_l2.eval()
    with torch.no_grad():
        val_preds = model_l2(X_val_t)
        val_loss  = criterion(val_preds, y_val_t)

    if epoch % 10 == 0:
        print(f"Epoch {epoch:3d}  |  Train Loss: {train_loss.item():.4f}  |  Val Loss: {val_loss.item():.4f}")

print()


# ============================================================
# METHOD 2 — L1 REGULARIZATION (Manual)
# ============================================================

# HOW IT WORKS MATHEMATICALLY:
# Normal Loss = BCELoss
# L1 Loss     = BCELoss + lambda * sum(|weights|)
#
# PyTorch does NOT have built-in L1 regularization.
# We calculate it manually and ADD it to the loss ourselves.

print("=" * 55)
print("METHOD 2 — L1 REGULARIZATION (Manual)")
print("=" * 55)

model_l1     = SimpleNN()
optimizer_l1 = optim.Adam(model_l1.parameters(), lr=0.001)
l1_lambda    = 1e-4    # strength of L1 penalty

for epoch in range(1, 51):

    model_l1.train()
    optimizer_l1.zero_grad()
    preds      = model_l1(X_train_t)
    train_loss = criterion(preds, y_train_t)

    # ── MANUALLY CALCULATE L1 PENALTY ────────────────────────
    l1_penalty = sum(param.abs().sum()              # |weights|
                     for param in model_l1.parameters())

    # ── ADD PENALTY TO LOSS ───────────────────────────────────
    total_loss = train_loss + l1_lambda * l1_penalty

    total_loss.backward()
    optimizer_l1.step()

    model_l1.eval()
    with torch.no_grad():
        val_preds = model_l1(X_val_t)
        val_loss  = criterion(val_preds, y_val_t)

    if epoch % 10 == 0:
        print(f"Epoch {epoch:3d}  |  Train Loss: {train_loss.item():.4f}  |  Val Loss: {val_loss.item():.4f}")


# ============================================================
# EXPECTED OUTPUT (approximate):
#
# =======================================================
# METHOD 1 — L2 REGULARIZATION (Weight Decay)
# =======================================================
# Epoch  10  |  Train Loss: 0.5701  |  Val Loss: 0.5643
# Epoch  20  |  Train Loss: 0.4812  |  Val Loss: 0.4756
# Epoch  30  |  Train Loss: 0.4102  |  Val Loss: 0.4067
# Epoch  40  |  Train Loss: 0.3754  |  Val Loss: 0.3721
# Epoch  50  |  Train Loss: 0.3502  |  Val Loss: 0.3489
#
# =======================================================
# METHOD 2 — L1 REGULARIZATION (Manual)
# =======================================================
# Epoch  10  |  Train Loss: 0.5823  |  Val Loss: 0.5791
# Epoch  20  |  Train Loss: 0.4943  |  Val Loss: 0.4902
# Epoch  30  |  Train Loss: 0.4301  |  Val Loss: 0.4278
# Epoch  40  |  Train Loss: 0.3901  |  Val Loss: 0.3876
# Epoch  50  |  Train Loss: 0.3634  |  Val Loss: 0.3612
#
# NOTICE: Train loss and Val loss stay CLOSE → no overfitting
# ============================================================


# ============================================================
# QUICK COMPARISON — L1 vs L2
# ============================================================

# L1 (Lasso):
#   → Penalty = sum of ABSOLUTE values of weights
#   → Can make weights exactly ZERO (removes useless features)
#   → Good when you suspect many features are irrelevant
#   → Must be added manually in PyTorch

# L2 (Ridge / Weight Decay):
#   → Penalty = sum of SQUARED values of weights
#   → Shrinks weights close to zero but NOT exactly zero
#   → Good general purpose regularization
#   → Built into PyTorch optimizer via weight_decay

# IN PRACTICE:
#   → Use L2 (weight_decay) almost always
#   → Use L1 only when you want automatic feature selection
#   → Use BOTH together = ElasticNet (rare in deep learning)


# ============================================================
# KEY POINTS TO REMEMBER:
#
# 1. Regularization adds a PENALTY to the loss function
#    for large weights → forces the model to stay simple.
#
# 2. L2 is the most common → just add weight_decay to optimizer.
#    optimizer = optim.Adam(..., weight_decay=1e-4)
#
# 3. L1 must be calculated manually and added to loss.
#    total_loss = bce_loss + lambda * sum(|weights|)
#
# 4. lambda (weight_decay) controls penalty strength.
#    Too high → model underfits (too simple)
#    Too low  → model overfits (penalty too weak)
#    Sweet spot → 1e-4 to 1e-3 in most cases
#
# 5. Regularization + Dropout + Early Stopping together
#    = a very well protected model against overfitting.
# ============================================================


# ============================================================
# COMING UP NEXT:
# → Batch Normalization
#    Normalizes the output of each layer during training
#    so the network trains faster and more stably.
# ============================================================