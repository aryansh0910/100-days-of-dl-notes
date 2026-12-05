# ============================================================
# EARLY STOPPING IN A NEURAL NETWORK (with Data Scaling)
# ============================================================

# ============================================================
# WHAT IS IT?
# Early Stopping = Stop training when model stops improving.
# Instead of running all 100 epochs blindly, we monitor
# validation loss and stop the moment it stops getting better.
# ============================================================

# ============================================================
# REAL LIFE ANALOGY:
# You're preparing for an exam.
# Day 1-10  → Marks improve every day  → Keep studying
# Day 11-15 → Marks stop improving     → You're plateauing
# Day 16    → Marks start dropping     → You're overthinking
# Smart move = STOP at Day 10. That's Early Stopping.
# ============================================================

# ============================================================
# WHY DO WE USE IT?
# Without Early Stopping:
#   → Model trains all 200 epochs
#   → Starts memorizing training data = OVERFITTING
#   → Great on train data, TERRIBLE on new data
#
# With Early Stopping:
#   → We watch validation loss every epoch
#   → If no improvement for N epochs (patience), we STOP
#   → We restore the BEST weights we ever saw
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
# STEP 1 — CREATE AND SCALE DATA
# ============================================================

# WHY SCALE?
# Neural networks use math (multiplications, additions).
# If one feature is 0-1 and another is 0-100000,
# the big feature will DOMINATE and the model will train badly.
# Scaling brings ALL features to the same range (mean=0, std=1).
# ANALOGY: Comparing apples to apples, not apples to elephants.

# Create dummy classification dataset
X, y = make_classification(
    n_samples=1000,
    n_features=10,
    random_state=42
)

# Split BEFORE scaling (very important — don't leak val data into scaler)
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Scale: fit ONLY on train, then transform both train and val
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)  # learns mean & std from train
X_val   = scaler.transform(X_val)        # applies same mean & std to val

# Convert to PyTorch tensors
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)   # shape → (800, 1)
X_val_t   = torch.tensor(X_val,   dtype=torch.float32)
y_val_t   = torch.tensor(y_val,   dtype=torch.float32).unsqueeze(1)   # shape → (200, 1)


# ============================================================
# STEP 2 — BUILD THE NEURAL NETWORK
# ============================================================

class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(10, 64),    # 10 input features → 64 neurons
            nn.ReLU(),
            nn.Linear(64, 32),    # 64 → 32 neurons
            nn.ReLU(),
            nn.Linear(32, 1),     # 32 → 1 output neuron
            nn.Sigmoid()          # squish output between 0 and 1 (binary classification)
        )

    def forward(self, x):
        return self.network(x)


model     = SimpleNN()
criterion = nn.BCELoss()                          # Binary Cross Entropy for binary classification
optimizer = optim.Adam(model.parameters(), lr=0.001)


# ============================================================
# STEP 3 — EARLY STOPPING CLASS
# ============================================================

# KEY TERMS:
# patience  → how many epochs to wait before giving up
# min_delta → minimum drop in loss to count as "real improvement"
#             (avoids stopping for tiny meaningless changes)

class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.001):
        self.patience      = patience
        self.min_delta     = min_delta
        self.counter       = 0        # counts epochs with no improvement
        self.best_loss     = None     # best val loss seen so far
        self.best_weights  = None     # model weights at best val loss
        self.stop          = False    # True = time to stop training

    def check(self, val_loss, model):

        if self.best_loss is None:
            # Very first epoch — save everything, no comparison yet
            self.best_loss    = val_loss
            self.best_weights = model.state_dict()

        elif val_loss < self.best_loss - self.min_delta:
            # Loss IMPROVED → save new best, reset counter
            self.best_loss    = val_loss
            self.best_weights = model.state_dict()
            self.counter      = 0
            print(f"        ✅ Val loss improved → {val_loss:.4f}  (model saved)")

        else:
            # Loss did NOT improve → increment counter
            self.counter += 1
            print(f"        ⚠️  No improvement. Counter: {self.counter}/{self.patience}")

            if self.counter >= self.patience:
                # Waited long enough → trigger stop
                self.stop = True


# ============================================================
# STEP 4 — TRAINING LOOP WITH EARLY STOPPING
# ============================================================

early_stopping = EarlyStopping(patience=5, min_delta=0.001)
NUM_EPOCHS     = 100   # max epochs — early stopping may cut this short

print("=" * 60)
print("TRAINING STARTED")
print("=" * 60)

for epoch in range(1, NUM_EPOCHS + 1):

    # ── TRAIN ────────────────────────────────────────────────
    model.train()
    optimizer.zero_grad()
    train_preds = model(X_train_t)
    train_loss  = criterion(train_preds, y_train_t)
    train_loss.backward()
    optimizer.step()

    # ── VALIDATE ─────────────────────────────────────────────
    model.eval()
    with torch.no_grad():
        val_preds = model(X_val_t)
        val_loss  = criterion(val_preds, y_val_t)

    print(f"Epoch {epoch:3d}  |  Train Loss: {train_loss.item():.4f}  |  Val Loss: {val_loss.item():.4f}")

    # ── CHECK EARLY STOPPING ─────────────────────────────────
    early_stopping.check(val_loss.item(), model)

    if early_stopping.stop:
        print(f"\n🛑 Early Stopping triggered at epoch {epoch}!")
        break


# ============================================================
# STEP 5 — RESTORE BEST WEIGHTS
# ============================================================

# Right now model has the LAST weights (possibly bad)
# We restore the BEST weights we saved during training
model.load_state_dict(early_stopping.best_weights)
print(f"\n✅ Best model restored  |  Best Val Loss: {early_stopping.best_loss:.4f}")
print("=" * 60)


# ============================================================
# EXPECTED OUTPUT (approximate — varies by run):
#
# ============================================================
# TRAINING STARTED
# ============================================================
# Epoch   1  |  Train Loss: 0.6891  |  Val Loss: 0.6805
# Epoch   2  |  Train Loss: 0.6712  |  Val Loss: 0.6643
#         ✅ Val loss improved → 0.6643  (model saved)
# Epoch   3  |  Train Loss: 0.6480  |  Val Loss: 0.6412
#         ✅ Val loss improved → 0.6412  (model saved)
# ...
# Epoch  24  |  Train Loss: 0.3120  |  Val Loss: 0.3550
#         ⚠️  No improvement. Counter: 1/5
# Epoch  25  |  Train Loss: 0.3050  |  Val Loss: 0.3560
#         ⚠️  No improvement. Counter: 2/5
# ...
# Epoch  28  |  Train Loss: 0.2980  |  Val Loss: 0.3570
#         ⚠️  No improvement. Counter: 5/5
#
# 🛑 Early Stopping triggered at epoch 28!
# ✅ Best model restored  |  Best Val Loss: 0.3489
# ============================================================
# ============================================================


# ============================================================
# KEY POINTS TO REMEMBER:
#
# 1. ALWAYS scale your data BEFORE feeding it to a neural net.
#    Use StandardScaler — fit on train, transform on both.
#
# 2. NEVER fit the scaler on validation data.
#    That would be data leakage — the model sneaks a peek at val.
#
# 3. Early Stopping monitors VALIDATION loss, not training loss.
#    Training loss always drops — that's meaningless on its own.
#
# 4. PATIENCE controls how forgiving you are.
#    Low patience (3) = stops quickly.
#    High patience (10) = gives more time to recover.
#
# 5. Always RESTORE best weights after stopping.
#    Without this you keep the LAST weights, not the BEST ones.
#
# 6. min_delta filters out noise.
#    A drop from 0.5001 → 0.5000 is NOT real improvement.
# ============================================================


# ============================================================
# COMING UP NEXT:
# → Dropout Regularization
#    Another way to fight overfitting — this time by randomly
#    "switching off" neurons during training so the network
#    doesn't rely too heavily on any single neuron.
# ============================================================