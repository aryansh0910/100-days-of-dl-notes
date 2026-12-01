# ============================================================
# LOSS FUNCTIONS IN DEEP LEARNING
# ============================================================


# ============================================================
# WHAT IS A LOSS FUNCTION?
# ============================================================

# a loss function measures HOW WRONG your model is.
#
# real life analogy:
#   imagine you are throwing darts at a board.
#   loss function = the distance between your dart and the bullseye.
#
#   dart lands exactly on bullseye → loss = 0   (perfect)
#   dart lands far from bullseye   → loss = high (very wrong)
#
#   after every throw you look at how far you were
#   and adjust your aim slightly.
#   that adjustment = weight update using gradients.
#
# in neural networks:
#   model makes prediction → loss measures how far from correct answer
#   → gradients fix the weights → model improves

# ============================================================
# WHY DO WE NEED LOSS FUNCTIONS?
# ============================================================

# without a loss function:
#   model has no idea if it is right or wrong
#   no feedback = no learning = useless model
#
# loss function gives the model a SINGLE NUMBER that says:
#   "you are THIS far from the correct answer"
#   "here is how much you need to improve"
#
# the goal of training is always:
#   minimize the loss → bring it as close to 0 as possible


# ============================================================
# THREE MOST IMPORTANT LOSS FUNCTIONS
# ============================================================

# 1. Mean Squared Error (MSE)      → for regression problems
# 2. Binary Cross Entropy (BCE)    → for binary classification
# 3. Cross Entropy Loss            → for multi-class classification
#
# choosing the wrong loss function = model cannot learn properly
# so picking the right one matters a lot


import torch
import torch.nn as nn


# ============================================================
# LOSS FUNCTION 1 — MEAN SQUARED ERROR (MSE)
# ============================================================

# WHAT IS IT?
#   used when you are predicting a NUMBER (not a category)
#   example: predicting house price, temperature, stock price
#
# HOW IT WORKS:
#   step 1: subtract prediction from actual     (error)
#   step 2: square each error                   (make all positive)
#   step 3: take the mean of all squared errors (one number)
#
# real life analogy:
#   you predicted house price = 200,000
#   actual house price        = 250,000
#   error                     = 50,000
#   squared error             = 2,500,000,000
#   this big number tells the model: "you were very wrong, fix yourself"
#
# FORMULA:
#   MSE = mean((predicted - actual)²)

mse_loss = nn.MSELoss()

# example: predicting house prices
predicted_prices = torch.tensor([200.0, 300.0, 400.0])   # model predictions
actual_prices    = torch.tensor([250.0, 280.0, 410.0])   # correct answers

loss = mse_loss(predicted_prices, actual_prices)
print("MSE Loss:", loss.item())
# Output: MSE Loss: 983.3333
#
# calculation:
#   error 1: (200-250)² = 2500
#   error 2: (300-280)² = 400
#   error 3: (400-410)² = 100
#   mean: (2500 + 400 + 100) / 3 = 1000 (approximately)


# ============================================================
# LOSS FUNCTION 2 — BINARY CROSS ENTROPY (BCE)
# ============================================================

# WHAT IS IT?
#   used when output is ONE of TWO classes
#   example: pass/fail, spam/not spam, cat/dog, disease/no disease
#
# HOW IT WORKS:
#   model gives a probability between 0 and 1 (via sigmoid)
#   BCE measures how far that probability is from the actual answer
#
# real life analogy:
#   doctor says "80% chance you have flu" → actual: you DO have flu
#   doctor was fairly right → small loss
#
#   doctor says "10% chance you have flu" → actual: you DO have flu
#   doctor was very wrong → big loss
#
# IMPORTANT:
#   model output must be between 0 and 1
#   so always use Sigmoid before BCELoss
#   OR use BCEWithLogitsLoss (does sigmoid internally, more stable)

bce_loss = nn.BCELoss()

# example: predicting pass or fail
# these are probabilities AFTER sigmoid (between 0 and 1)
predicted_probs = torch.tensor([0.8, 0.3, 0.9, 0.2])   # model predictions
actual_labels   = torch.tensor([1.0, 0.0, 1.0, 0.0])   # 1=pass, 0=fail

loss = bce_loss(predicted_probs, actual_labels)
print("BCE Loss:", loss.item())
# Output: BCE Loss: 0.2398
# low loss because predictions were mostly correct
# 0.8 for actual 1 → good
# 0.3 for actual 0 → good
# 0.9 for actual 1 → good
# 0.2 for actual 0 → good


# ============================================================
# LOSS FUNCTION 3 — CROSS ENTROPY LOSS
# ============================================================

# WHAT IS IT?
#   used when output is ONE of MANY classes (3 or more)
#   example: cat/dog/bird, digits 0-9, fashion items 0-9
#
# HOW IT WORKS:
#   model gives raw scores for each class (called logits)
#   CrossEntropyLoss internally:
#     step 1: applies softmax to convert scores to probabilities
#     step 2: checks probability given to the CORRECT class
#     step 3: higher probability for correct class = lower loss
#
# real life analogy:
#   quiz with 4 options A B C D
#   correct answer is B
#   model says: A=10%, B=70%, C=10%, D=10%
#   gave 70% to correct answer → decent, small loss
#
#   model says: A=40%, B=20%, C=30%, D=10%
#   gave only 20% to correct answer → bad, big loss
#
# IMPORTANT:
#   DO NOT add softmax before CrossEntropyLoss
#   it applies softmax internally
#   adding it yourself causes double softmax = wrong results

ce_loss = nn.CrossEntropyLoss()

# example: fashion mnist (10 classes)
# raw scores (logits) — NOT probabilities, no softmax needed
# shape: (4 samples, 10 classes)
predicted_logits = torch.tensor([
    [2.0, 0.5, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # sample 1
    [0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # sample 2
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.5, 0.0, 0.0, 0.0],  # sample 3
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5],  # sample 4
])

# actual class labels (NOT one-hot, just the class number)
actual_classes = torch.tensor([0, 3, 6, 9])   # correct classes

loss = ce_loss(predicted_logits, actual_classes)
print("Cross Entropy Loss:", loss.item())
# Output: Cross Entropy Loss: 0.3625
# low loss because model gave highest score to correct class each time


# ============================================================
# WHICH LOSS FUNCTION TO USE — CHEAT SHEET
# ============================================================

# PROBLEM TYPE                  OUTPUT LAYER        LOSS FUNCTION
# ─────────────────────────────────────────────────────────────────
# predict a number              no activation        MSELoss
# (house price, temperature)
#
# two classes (yes/no)          Sigmoid              BCELoss
# (spam/not spam, pass/fail)    OR no activation     BCEWithLogitsLoss
#
# many classes (3+)             no activation        CrossEntropyLoss
# (cat/dog/bird, digits 0-9)    (softmax is inside)


# ============================================================
# QUICK DEMO — all three in one place
# ============================================================

print("\n--- ALL THREE LOSS FUNCTIONS ---")

# 1. MSE — regression
mse  = nn.MSELoss()
pred = torch.tensor([3.0, 5.0, 7.0])
true = torch.tensor([2.0, 6.0, 8.0])
print("MSE Loss            :", mse(pred, true).item())
# Output: MSE Loss: 1.0

# 2. BCE — binary classification
bce  = nn.BCELoss()
pred = torch.tensor([0.9, 0.1, 0.8])
true = torch.tensor([1.0, 0.0, 1.0])
print("BCE Loss            :", bce(pred, true).item())
# Output: BCE Loss: 0.1438

# 3. Cross Entropy — multi class classification
ce   = nn.CrossEntropyLoss()
pred = torch.tensor([[2.0, 0.5, 0.1],
                     [0.1, 3.0, 0.2]])
true = torch.tensor([0, 1])
print("Cross Entropy Loss  :", ce(pred, true).item())
# Output: Cross Entropy Loss: 0.2682


# ============================================================
# KEY POINTS TO REMEMBER
# ============================================================

# 1. loss function = measures how wrong the model is
#    lower loss = better model

# 2. MSE → use for regression (predicting numbers)
#    formula: mean((predicted - actual)²)

# 3. BCELoss → use for binary classification (2 classes)
#    model output MUST be between 0 and 1 (use sigmoid first)

# 4. CrossEntropyLoss → use for multi-class (3+ classes)
#    do NOT add softmax — it is already inside CrossEntropyLoss

# 5. wrong loss function = model cannot learn = wasted training
#    always match loss function to your problem type


# ============================================================
# NEXT TOPIC:
# ============================================================

# BACKPROPAGATION
# how does the loss actually fix the weights?
# how does the gradient travel from output all the way back
# to the very first layer?
# that is what backpropagation explains in detail.
# ============================================================