import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = r".\output\10t-10n-DOS2019-LUCID.h5"

DATASET_PATH = "adaptation_dataset.npz"

OUTPUT_MODEL = r".\output\10t-10n-DOS2019-LUCID-adapted.h5"

BATCH_SIZE = 16

EPOCHS = 15

LEARNING_RATE = 0.00001

SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

np.random.seed(SEED)
tf.random.set_seed(SEED)


print("=" * 75)
print("LUCID MODEL FINE-TUNING")
print("=" * 75)


# ============================================================
# LOAD ADAPTATION DATA
# ============================================================

print("\nLoading adaptation dataset...")

data = np.load(
    DATASET_PATH
)

X = np.array(
    data["X"],
    dtype=np.float32
)

Y = np.array(
    data["Y"],
    dtype=np.float32
)

print("X shape:", X.shape)
print("Y shape:", Y.shape)

print(
    "Benign:",
    np.sum(Y == 0)
)

print(
    "DDoS:",
    np.sum(Y == 1)
)


# ============================================================
# ADD CHANNEL DIMENSION
# ============================================================

if len(X.shape) == 3:

    X = np.expand_dims(
        X,
        axis=3
    )

print(
    "Model input shape:",
    X.shape
)


# ============================================================
# SHUFFLE
# ============================================================

rng = np.random.default_rng(
    SEED
)

indices = np.arange(
    len(X)
)

rng.shuffle(
    indices
)

X = X[
    indices
]

Y = Y[
    indices
]


# ============================================================
# TRAIN / VALIDATION SPLIT
# ============================================================

split = int(
    len(X) * 0.85
)

X_train = X[:split]

Y_train = Y[:split]

X_val = X[split:]

Y_val = Y[split:]


print("\nTraining samples:", len(X_train))

print(
    "Validation samples:",
    len(X_val)
)


# ============================================================
# LOAD ORIGINAL MODEL
# ============================================================

print("\nLoading original LUCID model...")

model = load_model(
    MODEL_PATH
)

print("Original model loaded.")

print(
    "Input:",
    model.input_shape
)

print(
    "Output:",
    model.output_shape
)


# ============================================================
# FREEZE EARLY LAYERS
# ============================================================

print("\nConfiguring fine-tuning...")

for layer in model.layers:

    layer.trainable = False


# Unfreeze only the final few layers.

trainable_count = 0

for layer in model.layers[-3:]:

    layer.trainable = True

    trainable_count += 1


print(
    "Trainable final layers:",
    trainable_count
)


# ============================================================
# COMPILE
# ============================================================

optimizer = tf.keras.optimizers.Adam(
    learning_rate=LEARNING_RATE
)

model.compile(
    optimizer=optimizer,
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


# ============================================================
# CALLBACKS
# ============================================================

checkpoint = ModelCheckpoint(
    OUTPUT_MODEL,
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True,
    verbose=1
)


# ============================================================
# TRAIN
# ============================================================

print("\n")
print("=" * 75)
print("STARTING FINE-TUNING")
print("=" * 75)

history = model.fit(
    X_train,
    Y_train,
    validation_data=(
        X_val,
        Y_val
    ),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[
        checkpoint,
        early_stopping
    ],
    verbose=1
)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

model.save(
    OUTPUT_MODEL
)


# ============================================================
# VALIDATION RESULTS
# ============================================================

print("\n")
print("=" * 75)
print("ADAPTATION VALIDATION RESULTS")
print("=" * 75)

probabilities = model.predict(
    X_val,
    batch_size=BATCH_SIZE,
    verbose=0
).reshape(-1)

predictions = (
    probabilities >= 0.5
).astype(int)

Y_val_int = Y_val.astype(int)


accuracy = accuracy_score(
    Y_val_int,
    predictions
)

precision = precision_score(
    Y_val_int,
    predictions,
    zero_division=0
)

recall = recall_score(
    Y_val_int,
    predictions,
    zero_division=0
)

f1 = f1_score(
    Y_val_int,
    predictions,
    zero_division=0
)

tn, fp, fn, tp = confusion_matrix(
    Y_val_int,
    predictions,
    labels=[0, 1]
).ravel()

fpr = (
    fp / (fp + tn)
    if (fp + tn) > 0
    else 0
)

tnr = (
    tn / (tn + fp)
    if (tn + fp) > 0
    else 0
)


print(
    f"Accuracy  : {accuracy * 100:.2f}%"
)

print(
    f"Precision : {precision * 100:.2f}%"
)

print(
    f"Recall    : {recall * 100:.2f}%"
)

print(
    f"F1 Score  : {f1 * 100:.2f}%"
)

print(
    f"FPR       : {fpr * 100:.2f}%"
)

print(
    f"TNR       : {tnr * 100:.2f}%"
)


print("\nConfusion Matrix:")

print(
    "TN:",
    tn
)

print(
    "FP:",
    fp
)

print(
    "FN:",
    fn
)

print(
    "TP:",
    tp
)


# ============================================================
# COMPLETE
# ============================================================

print("\n")
print("=" * 75)
print("FINE-TUNING COMPLETED")
print("=" * 75)

print(
    "\nAdapted model saved to:"
)

print(
    OUTPUT_MODEL
)