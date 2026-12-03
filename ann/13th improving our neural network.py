# ============================================================
# IMPROVING YOUR NEURAL NETWORK
# Complete Guide — All Techniques in One Place
# ============================================================




# ============================================================
# WHY DO NEURAL NETWORKS NEED IMPROVEMENT?
# ============================================================

# You build a neural network → train it → but:
# Problem 1: Training accuracy = 99%, Test accuracy = 60%
#            → Model MEMORIZED training data (Overfitting)
#
# Problem 2: Training accuracy = 60%, Test accuracy = 58%
#            → Model didn't learn enough (Underfitting)
#
# Problem 3: Training is very slow or unstable
#            → Need better optimization techniques
#
# Problem 4: Model works on your data but fails on new data
#            → Poor Generalization

# ANALOGY:
# Imagine a student preparing for an exam 📚
#
# Overfitting  = student MEMORIZED the textbook word by word
#                but can't solve new problems → fails the exam
#
# Underfitting = student barely studied
#                understands nothing → fails the exam
#
# Goal = student UNDERSTANDS concepts
#        and can solve ANY new problem → passes the exam
#
# Improving neural network = helping the student
# study SMARTER, not just harder




# ============================================================
# THE IMPROVEMENT ROADMAP
# ============================================================

#
#   YOUR NEURAL NETWORK HAS A PROBLEM?
#   ════════════════════════════════════════════════════
#
#   High Train Loss + High Test Loss?
#   → UNDERFITTING
#   → Solutions: bigger model, more epochs,
#                better architecture, reduce regularization
#
#   Low Train Loss + High Test Loss?
#   → OVERFITTING
#   → Solutions: Dropout, L1/L2, more data,
#                early stopping, data augmentation
#
#   Training is slow / unstable?
#   → OPTIMIZATION PROBLEM
#   → Solutions: better optimizer, LR scheduler,
#                batch normalization, weight init
#
#   Good accuracy but wrong on edge cases?
#   → GENERALIZATION PROBLEM
#   → Solutions: more diverse data, cross-validation




import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset, random_split




# ============================================================
# CREATE A DATASET FOR ALL EXPERIMENTS
# ============================================================

torch.manual_seed(42)
np.random.seed(42)

# Binary classification dataset (400 samples, 20 features)
X = torch.randn(400, 20)
# True pattern: depends on first 5 features only
true_weights = torch.cat([torch.randn(5), torch.zeros(15)])
logits       = X @ true_weights
y            = (torch.sigmoid(logits) > 0.5).float().unsqueeze(1)

# Train/val/test split
dataset    = TensorDataset(X, y)
train_size = int(0.6 * len(dataset))   # 240 samples
val_size   = int(0.2 * len(dataset))   # 80  samples
test_size  = len(dataset) - train_size - val_size  # 80 samples

train_ds, val_ds, test_ds = random_split(dataset, [train_size, val_size, test_size])

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=32)
test_loader  = DataLoader(test_ds,  batch_size=32)

print(f"Train: {train_size} | Val: {val_size} | Test: {test_size}")
# Output: Train: 240 | Val: 80 | Test: 80




# ============================================================
# TECHNIQUE 1: DROPOUT
# ============================================================

# WHAT IS DROPOUT?
# During EACH training step, randomly TURN OFF some neurons
# Those neurons don't participate in forward or backward pass

# ANALOGY:
# A cricket team 🏏 has 11 players
# In practice, randomly 3 players sit out each session
# The remaining 8 players MUST work harder to cover
# Result: every player becomes more capable independently
# On match day (test time) → ALL 11 play together → STRONGER team!

# WHY IT HELPS:
# → Forces network to NOT rely on any single neuron
# → Each neuron learns more robust, independent features
# → Acts like training many different networks simultaneously
# → Reduces overfitting

# IMPORTANT:
# Dropout is ACTIVE during training (model.train())
# Dropout is DISABLED during testing (model.eval())
# PyTorch handles this automatically!

class NetworkWithDropout(nn.Module):
    def __init__(self, dropout_rate=0.3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(20, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),    # drops 30% of neurons randomly

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),    # drops 30% again

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),             # lighter dropout near output

            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)


# See dropout in action
model_drop = NetworkWithDropout(dropout_rate=0.5)
sample     = torch.randn(1, 20)

model_drop.train()
out1 = model_drop(sample)
out2 = model_drop(sample)
out3 = model_drop(sample)
print(f"\n=== Dropout Demo ===")
print(f"Same input, 3 different outputs during TRAINING:")
print(f"  Output 1: {out1.item():.4f}")   # different each time!
print(f"  Output 2: {out2.item():.4f}")   # different each time!
print(f"  Output 3: {out3.item():.4f}")   # different each time!
# Output: values change because different neurons are dropped

model_drop.eval()
out_eval1 = model_drop(sample)
out_eval2 = model_drop(sample)
print(f"\nSame input, 2 outputs during EVAL (no dropout):")
print(f"  Output 1: {out_eval1.item():.4f}")   # same!
print(f"  Output 2: {out_eval2.item():.4f}")   # same!
# Output: values are IDENTICAL — dropout is disabled in eval mode




# ============================================================
# TECHNIQUE 2: L1 AND L2 REGULARIZATION
# ============================================================

# WHAT IS REGULARIZATION?
# Adding a PENALTY to the loss function
# to discourage the model from making weights too large

# ANALOGY:
# You're hiring employees 👔
# L2 reg = company policy: all employees must have MODERATE salary
#           no one earns too much (penalizes large weights)
# L1 reg = stricter policy: most employees should earn ZERO
#           only a few key employees get paid (creates sparse weights)

# ── L2 Regularization (Weight Decay) ──────────────────────
# Adds λ × Σ(w²) to the loss
# Penalizes LARGE weights
# Pushes all weights toward zero but not exactly zero
# Called "weight decay" in optimizers

# In PyTorch: just add weight_decay to optimizer!
# optimizer = torch.optim.Adam(model.parameters(), 
#                               lr=0.001,
#                               weight_decay=1e-4)  ← this IS L2 reg!

# ── L1 Regularization ─────────────────────────────────────
# Adds λ × Σ|w| to the loss
# Pushes weights toward EXACTLY zero
# Creates SPARSE networks (many zero weights)
# Useful for feature selection

# Manual L1+L2 implementation
class RegularizedNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(20, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32,  1), nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)

    def l1_loss(self, lambda_l1=1e-4):
        """Sum of absolute values of all weights"""
        l1 = sum(p.abs().sum() for p in self.parameters())
        return lambda_l1 * l1

    def l2_loss(self, lambda_l2=1e-4):
        """Sum of squared values of all weights"""
        l2 = sum(p.pow(2).sum() for p in self.parameters())
        return lambda_l2 * l2


model_reg  = RegularizedNetwork()
criterion  = nn.BCELoss()

# Training with L2 via weight_decay (recommended way)
optimizer_l2 = optim.Adam(
    model_reg.parameters(),
    lr=0.001,
    weight_decay=1e-4    # ← L2 regularization built in!
)

# Training with L1 manually
optimizer_l1 = optim.Adam(model_reg.parameters(), lr=0.001)

# One training step with L1
X_batch, y_batch = next(iter(train_loader))
out     = model_reg(X_batch)
loss_ce = criterion(out, y_batch)
loss_l1 = model_reg.l1_loss(lambda_l1=1e-4)    # add L1 penalty
loss    = loss_ce + loss_l1                     # total loss

optimizer_l1.zero_grad()
loss.backward()
optimizer_l1.step()

print(f"\n=== L1/L2 Regularization ===")
print(f"CE Loss:    {loss_ce.item():.4f}")
print(f"L1 Penalty: {loss_l1.item():.4f}")
print(f"Total Loss: {loss.item():.4f}")
# Output:
# CE Loss:    0.6712
# L1 Penalty: 0.0234
# Total Loss: 0.6946




# ============================================================
# TECHNIQUE 3: EARLY STOPPING
# ============================================================

# WHAT IS EARLY STOPPING?
# Monitor validation loss during training
# STOP training when validation loss stops improving
# Save the best model weights

# ANALOGY:
# You're baking a cake 🎂
# Every 5 minutes you check if it's done
# When it's perfect → TAKE IT OUT immediately
# If you leave it too long → it burns (overfitting)
# Early stopping = taking the cake out at the perfect moment!

class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.001):
        # patience  = how many epochs to wait after last improvement
        # min_delta = minimum change to count as improvement
        self.patience   = patience
        self.min_delta  = min_delta
        self.counter    = 0
        self.best_loss  = None
        self.stop       = False
        self.best_weights = None

    def check(self, val_loss, model):
        if self.best_loss is None:
            # First epoch — save as best
            self.best_loss    = val_loss
            self.best_weights = {k: v.clone() for k, v in model.state_dict().items()}

        elif val_loss < self.best_loss - self.min_delta:
            # Improvement found!
            self.best_loss    = val_loss
            self.counter      = 0
            self.best_weights = {k: v.clone() for k, v in model.state_dict().items()}
            print(f"    ✅ New best val loss: {val_loss:.4f}")

        else:
            # No improvement
            self.counter += 1
            print(f"    ⏳ No improvement. Patience: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.stop = True
                print(f"    🛑 Early stopping triggered!")

    def restore_best(self, model):
        """Load the best weights back into model"""
        model.load_state_dict(self.best_weights)
        print(f"    ✅ Restored best model weights (val loss: {self.best_loss:.4f})")


# Full training with early stopping
def full_train(model, train_loader, val_loader,
               epochs=100, lr=0.001, patience=10):

    criterion     = nn.BCELoss()
    optimizer     = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    early_stop    = EarlyStopping(patience=patience, min_delta=0.001)
    train_losses  = []
    val_losses    = []

    for epoch in range(epochs):
        # ── Training ───────────────────────────────────────
        model.train()
        train_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            out  = model(X_batch)
            loss = criterion(out, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # ── Validation ─────────────────────────────────────
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                out  = model(X_batch)
                loss = criterion(out, y_batch)
                val_loss += loss.item()
        val_loss /= len(val_loader)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch+1:3d}] "
                  f"Train: {train_loss:.4f} | Val: {val_loss:.4f}")

        # ── Early Stopping Check ───────────────────────────
        early_stop.check(val_loss, model)
        if early_stop.stop:
            print(f"\nTraining stopped at epoch {epoch+1}")
            break

    # Restore best weights
    early_stop.restore_best(model)
    return train_losses, val_losses


print("\n=== Training with Early Stopping ===\n")
model_es = NetworkWithDropout(dropout_rate=0.3)
train_l, val_l = full_train(model_es, train_loader, val_loader,
                             epochs=100, patience=10)
# Output:
# Epoch [  5] Train: 0.6234 | Val: 0.6198
#     ✅ New best val loss: 0.6198
# Epoch [ 10] Train: 0.5891 | Val: 0.5923
#     ✅ New best val loss: 0.5923
# ...
# Epoch [ 45] Train: 0.4123 | Val: 0.4891
#     ⏳ No improvement. Patience: 1/10
# ...
# 🛑 Early stopping triggered!
# ✅ Restored best model weights (val loss: 0.4712)




# ============================================================
# TECHNIQUE 4: LEARNING RATE SCHEDULING
# ============================================================

# WHAT IS LR SCHEDULING?
# Start with a large learning rate (fast learning)
# Gradually reduce it over time (fine tuning)

# ANALOGY:
# Parking a car in a tight spot 🚗
# First you drive fast toward the parking spot (large LR)
# Then you slow down carefully to fit perfectly (small LR)
# If you park fast the whole time → you'll crash!

# Types of schedulers:
# StepLR            → reduce by factor every N epochs
# CosineAnnealingLR → follow a cosine curve (smooth)
# ReduceLROnPlateau → reduce when val loss stops improving

model_lr   = NetworkWithDropout()
optimizer  = optim.Adam(model_lr.parameters(), lr=0.01)

# Scheduler options:
scheduler1 = optim.lr_scheduler.StepLR(
    optimizer, step_size=10, gamma=0.5
)  # halve LR every 10 epochs

scheduler2 = optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=50, eta_min=1e-6
)  # smooth cosine decay

scheduler3 = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', patience=5, factor=0.5
)  # reduce when plateau

# Visualize LR schedules
lr1_history, lr2_history = [], []
opt1 = optim.Adam(model_lr.parameters(), lr=0.01)
opt2 = optim.Adam(model_lr.parameters(), lr=0.01)
sch1 = optim.lr_scheduler.StepLR(opt1, step_size=10, gamma=0.5)
sch2 = optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=50, eta_min=1e-6)

for _ in range(50):
    lr1_history.append(opt1.param_groups[0]['lr'])
    lr2_history.append(opt2.param_groups[0]['lr'])
    sch1.step()
    sch2.step()

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(lr1_history, color='blue', marker='o', markersize=3)
plt.title('StepLR (halves every 10 epochs)')
plt.xlabel('Epoch')
plt.ylabel('Learning Rate')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(lr2_history, color='green')
plt.title('CosineAnnealingLR (smooth decay)')
plt.xlabel('Epoch')
plt.ylabel('Learning Rate')
plt.grid(True)

plt.tight_layout()
plt.show()




# ============================================================
# TECHNIQUE 5: BATCH NORMALIZATION (QUICK RECAP + PLACEMENT)
# ============================================================

# WHERE TO PUT BATCHNORM?
# Two schools of thought:
#
# Original paper: Linear → BatchNorm → Activation
# Some practitioners: Linear → Activation → BatchNorm
# Most common in practice: Linear → BatchNorm → Activation ✅

# Correct order:
class ProperNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            # Block 1
            nn.Linear(20, 128),
            nn.BatchNorm1d(128),   # ← after linear, before activation
            nn.ReLU(),
            nn.Dropout(0.3),

            # Block 2
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),

            # Block 3
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            # Output
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)




# ============================================================
# TECHNIQUE 6: WEIGHT INITIALIZATION
# ============================================================

# Apply He initialization to all layers at once
def apply_he_init(model):
    """Apply He initialization to all Linear layers"""
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.kaiming_uniform_(module.weight, nonlinearity='relu')
            nn.init.constant_(module.bias, 0)  # bias starts at 0

model_init = ProperNetwork()
apply_he_init(model_init)

# Check weight distribution before and after
raw_model   = ProperNetwork()
init_model  = ProperNetwork()
apply_he_init(init_model)

raw_weights  = raw_model.network[0].weight.data.numpy().flatten()
init_weights = init_model.network[0].weight.data.numpy().flatten()

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.hist(raw_weights,  bins=50, color='red',  alpha=0.7, label='Default init')
plt.title('Default Weight Distribution')
plt.xlabel('Weight Value')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.hist(init_weights, bins=50, color='blue', alpha=0.7, label='He init')
plt.title('He Init Weight Distribution')
plt.xlabel('Weight Value')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
# He init: smaller, more controlled weights → better gradient flow




# ============================================================
# PUTTING IT ALL TOGETHER — THE ULTIMATE NETWORK
# ============================================================

# Best practices applied all at once:
# ✅ Dropout (regularization)
# ✅ BatchNorm (stable training)
# ✅ He initialization (good starting weights)
# ✅ Adam optimizer with weight decay (L2 reg)
# ✅ LR scheduler (adaptive learning rate)
# ✅ Early stopping (prevent overfitting)
# ✅ model.train() / model.eval() correctly

class UltimateNetwork(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size,
                 dropout_rate=0.3):
        super().__init__()

        layers = []
        prev_size = input_size

        for hidden_size in hidden_sizes:
            layers += [
                nn.Linear(prev_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
            ]
            prev_size = hidden_size

        layers.append(nn.Linear(prev_size, output_size))
        layers.append(nn.Sigmoid())

        self.network = nn.Sequential(*layers)
        self._init_weights()    # apply He init immediately
 
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.network(x)


# Build the ultimate model
ultimate_model = UltimateNetwork(
    input_size   = 20,
    hidden_sizes = [128, 64, 32],
    output_size  = 1,
    dropout_rate = 0.3
)

# Training setup with ALL best practices
optimizer_ult = optim.Adam(
    ultimate_model.parameters(),
    lr           = 0.001,
    weight_decay = 1e-4       # L2 regularization
)
scheduler_ult = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer_ult, mode='min', patience=5, factor=0.5, verbose=False
)
criterion_ult = nn.BCELoss()
early_stop    = EarlyStopping(patience=15, min_delta=0.001)

train_losses_ult = []
val_losses_ult   = []

print("\n=== ULTIMATE NETWORK TRAINING ===\n")
for epoch in range(100):
    # Training
    ultimate_model.train()
    t_loss = 0
    for Xb, yb in train_loader:
        optimizer_ult.zero_grad()
        out  = ultimate_model(Xb)
        loss = criterion_ult(out, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            ultimate_model.parameters(), max_norm=1.0  # gradient clipping
        )
        optimizer_ult.step()
        t_loss += loss.item()
    t_loss /= len(train_loader)

    # Validation
    ultimate_model.eval()
    v_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for Xb, yb in val_loader:
            out    = ultimate_model(Xb)
            v_loss += criterion_ult(out, yb).item()
            preds   = (out > 0.5).float()
            correct += (preds == yb).sum().item()
            total   += yb.size(0)
    v_loss  /= len(val_loader)
    v_acc    = correct / total * 100

    train_losses_ult.append(t_loss)
    val_losses_ult.append(v_loss)

    scheduler_ult.step(v_loss)

    if (epoch + 1) % 10 == 0:
        lr_now = optimizer_ult.param_groups[0]['lr']
        print(f"Epoch [{epoch+1:3d}] "
              f"Train: {t_loss:.4f} | "
              f"Val: {v_loss:.4f} | "
              f"Val Acc: {v_acc:.1f}% | "
              f"LR: {lr_now:.6f}")
        # Output:
        # Epoch [ 10] Train: 0.5823 | Val: 0.5712 | Val Acc: 71.2% | LR: 0.001000
        # Epoch [ 20] Train: 0.4912 | Val: 0.4834 | Val Acc: 76.3% | LR: 0.001000
        # Epoch [ 30] Train: 0.4234 | Val: 0.4198 | Val Acc: 80.0% | LR: 0.000500
        # Epoch [ 50] Train: 0.3891 | Val: 0.3923 | Val Acc: 82.5% | LR: 0.000250

    early_stop.check(v_loss, ultimate_model)
    if early_stop.stop:
        print(f"\n🛑 Early stopping at epoch {epoch+1}")
        break

early_stop.restore_best(ultimate_model)

# Final test evaluation
ultimate_model.eval()
correct, total = 0, 0
with torch.no_grad():
    for Xb, yb in test_loader:
        preds    = (ultimate_model(Xb) > 0.5).float()
        correct += (preds == yb).sum().item()
        total   += yb.size(0)
print(f"\n✅ Final Test Accuracy: {correct/total*100:.2f}%")
# Output: ✅ Final Test Accuracy: ~83-85%

# Plot final training curves
plt.figure(figsize=(10, 4))
plt.plot(train_losses_ult, label='Train Loss', color='blue')
plt.plot(val_losses_ult,   label='Val Loss',   color='orange')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Ultimate Network — Training Curves')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()




# ============================================================
# OVERFITTING vs UNDERFITTING — HOW TO DIAGNOSE
# ============================================================

#
#   LOOK AT YOUR LOSS CURVES:
#
#   UNDERFITTING:
#   Train Loss: 0.65 ──────────────── (barely moving, stuck high)
#   Val   Loss: 0.66 ──────────────── (both high and similar)
#   FIX: bigger model, more epochs, less regularization, lower LR
#
#   OVERFITTING:
#   Train Loss: 0.10 ──────────────── (very low, still dropping)
#   Val   Loss: 0.55    /‾‾‾‾‾‾‾‾‾‾‾ (goes UP after some point!)
#   FIX: more dropout, L2 reg, early stopping, more data
#
#   GOOD FIT:
#   Train Loss: 0.25 ─────\___
#   Val   Loss: 0.28 ──────\___  (both go down, stay close!)
#   This is what you want! ✅




# ============================================================
# COMPLETE BEST PRACTICES CHECKLIST
# ============================================================

#
#  STEP                  WHAT TO DO                      CODE
#  ─────────────────────────────────────────────────────────────────────
#  Architecture     Add BatchNorm after Linear       nn.BatchNorm1d()
#  Architecture     Use ReLU for hidden layers       nn.ReLU()
#  Architecture     Add Dropout after activation     nn.Dropout(0.3)
#  Initialization   Use He init for ReLU nets        kaiming_uniform_()
#  Loss Function    Match to problem type            BCELoss / CrossEntropy
#  Optimizer        Use Adam with weight decay       Adam(wd=1e-4)
#  LR Schedule      Reduce on plateau               ReduceLROnPlateau
#  Regularization   Dropout + L2 (weight decay)     combined
#  Training         Gradient clipping               clip_grad_norm_()
#  Training         Early stopping                  custom or library
#  Evaluation       model.train() / model.eval()    always switch!
#  Evaluation       torch.no_grad() for test        saves memory




# ============================================================
# KEY POINTS TO REMEMBER:
# ============================================================

# 1.  Overfitting  = low train loss, high val loss → add regularization
# 2.  Underfitting = high train loss, high val loss → bigger model
# 3.  Dropout = randomly kills neurons during training → prevents memorizing
# 4.  Dropout is ON during train, OFF during eval (automatic in PyTorch)
# 5.  L2 reg = weight_decay in Adam optimizer (easiest way)
# 6.  L1 reg = add λ × Σ|w| to loss manually
# 7.  Early stopping = save best model, stop when val loss stops improving
# 8.  LR scheduling = start fast, slow down → better convergence
# 9.  BatchNorm order = Linear → BatchNorm → ReLU → Dropout
# 10. He init = best starting point for ReLU networks
# 11. Gradient clipping = cap gradient norm, especially for RNNs
# 12. Always call model.train() before training, model.eval() before testing

# ============================================================
# NEXT TOPIC: Convolutional Neural Networks (CNN)
# The architecture built specifically for IMAGES
# ============================================================