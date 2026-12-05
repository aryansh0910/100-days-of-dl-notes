# ============================================================
# DROPOUT LAYER IN DEEP LEARNING
# ============================================================

# ============================================================
# WHAT IS IT?
# Dropout is a technique where we RANDOMLY TURN OFF some
# neurons during training. Each neuron has a probability
# of being switched off in every forward pass.
# ============================================================

# ============================================================
# REAL LIFE ANALOGY:
# Imagine a cricket team where 2-3 random players sit out
# every practice session.
# → No single player becomes "the only one who can do it"
# → Every player is FORCED to be independently capable
# → The whole team becomes stronger and more reliable
# Same thing happens in a neural network with Dropout.
# Neurons can't rely on each other → each becomes stronger.
# ============================================================

# ============================================================
# WHY DO WE USE IT?
# Without Dropout:
#   → Some neurons become too dominant
#   → Network memorizes training data = OVERFITTING
#   → Fails badly on new unseen data
#
# With Dropout:
#   → Random neurons are turned off each epoch
#   → Network learns multiple independent patterns
#   → Generalizes better on new data = less overfitting
# ============================================================

# ============================================================
# KEY TERM: DROPOUT RATE (p)
# p = 0.3 means 30% of neurons are randomly turned OFF
# p = 0.5 means 50% of neurons are randomly turned OFF
# Common values → 0.2 to 0.5
# Too high (0.8) → network learns nothing
# Too low (0.05) → almost no effect
# ============================================================

# ============================================================
# IMPORTANT BEHAVIOR:
# Dropout is ACTIVE during training   → model.train()
# Dropout is DISABLED during testing  → model.eval()
# During eval, ALL neurons are ON (we want full power)
# PyTorch handles this automatically when you call
# model.train() and model.eval()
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
# STEP 2 — BUILD NEURAL NETWORK WITH DROPOUT
# ============================================================

class NNWithDropout(nn.Module):
    def __init__(self):
        super(NNWithDropout, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(10, 64),
            nn.ReLU(),
            nn.Dropout(p=0.3),       # ← turns off 30% neurons randomly
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(p=0.3),       # ← turns off 30% neurons randomly
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)


model     = NNWithDropout()
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


# ============================================================
# STEP 3 — TRAINING LOOP
# ============================================================

NUM_EPOCHS = 50

print("=" * 55)
print("TRAINING WITH DROPOUT")
print("=" * 55)

for epoch in range(1, NUM_EPOCHS + 1):

    # ── TRAIN (Dropout is ACTIVE here) ───────────────────────
    model.train()                        # dropout ON
    optimizer.zero_grad()
    train_preds = model(X_train_t)
    train_loss  = criterion(train_preds, y_train_t)
    train_loss.backward()
    optimizer.step()

    # ── VALIDATE (Dropout is DISABLED here) ──────────────────
    model.eval()                         # dropout OFF
    with torch.no_grad():
        val_preds = model(X_val_t)
        val_loss  = criterion(val_preds, y_val_t)

    # Print every 10 epochs to keep output clean
    if epoch % 10 == 0:
        print(f"Epoch {epoch:3d}  |  Train Loss: {train_loss.item():.4f}  |  Val Loss: {val_loss.item():.4f}")

print("=" * 55)
print("TRAINING COMPLETE")
print("=" * 55)


# ============================================================
# EXPECTED OUTPUT (approximate):
#
# =======================================================
# TRAINING WITH DROPOUT
# =======================================================
# Epoch  10  |  Train Loss: 0.5823  |  Val Loss: 0.5701
# Epoch  20  |  Train Loss: 0.4912  |  Val Loss: 0.4734
# Epoch  30  |  Train Loss: 0.4201  |  Val Loss: 0.4089
# Epoch  40  |  Train Loss: 0.3845  |  Val Loss: 0.3790
# Epoch  50  |  Train Loss: 0.3601  |  Val Loss: 0.3543
# =======================================================
# TRAINING COMPLETE
# =======================================================
#
# NOTICE: Train loss and Val loss are CLOSE to each other.
# That means the model is NOT overfitting. Dropout worked!
# Without dropout, train loss would be much lower than val loss.
# ============================================================


# ============================================================
# KEY POINTS TO REMEMBER:
#
# 1. nn.Dropout(p=0.3) turns off 30% of neurons randomly
#    during EVERY forward pass in training.
#
# 2. Dropout is placed AFTER activation functions (after ReLU).
#    Never before. Order → Linear → ReLU → Dropout.
#
# 3. model.train() → Dropout is ON  (training phase)
#    model.eval()  → Dropout is OFF (validation/test phase)
#    PyTorch handles this automatically.
#
# 4. Dropout and Early Stopping work GREAT together.
#    Dropout reduces overfitting.
#    Early Stopping prevents over-training.
#    Use both in the same model for best results.
#
# 5. Don't use Dropout on the OUTPUT layer.
#    Only use it on hidden layers.
# ============================================================


# ============================================================
# COMING UP NEXT:
# → Batch Normalization
#    A technique that normalizes the outputs of each layer
#    during training to make the network train faster
#    and more stably.
# ============================================================