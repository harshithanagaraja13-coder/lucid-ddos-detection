import os
import numpy as np
import tensorflow as tf

from tensorflow.keras.models import load_model
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

DATASET = r".\targeted_adaptation_dataset.npz"

ORIGINAL_MODEL = (
    r".\output\10t-10n-DOS2019-LUCID.h5"
)

OUTPUT_MODEL = (
    r".\output\10t-10n-DOS2019-LUCID-targeted.h5"
)

EPOCHS = 30

BATCH_SIZE = 16

LEARNING_RATE = 1e-4


np.random.seed(SEED)
tf.random.set_seed(SEED)


print("=" * 80)
print("TARGETED LUCID FINE-TUNING")
print("=" * 80)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading targeted adaptation dataset...")

data = np.load(
    DATASET,
    allow_pickle=True
)

X = np.asarray(
    data["X"],
    dtype=np.float32
)

Y = np.asarray(
    data["Y"],
    dtype=np.float32
)

print("X:", X.shape)
print("Y:", Y.shape)

print(
    "BENIGN:",
    np.sum(Y == 0)
)

print(
    "DDOS:",
    np.sum(Y == 1)
)


# ============================================================
# ADD CHANNEL DIMENSION
# ============================================================

if X.ndim == 3:

    X = X.reshape(
        X.shape[0],
        X.shape[1],
        X.shape[2],
        1
    )


print(
    "Model input:",
    X.shape
)


# ============================================================
# TRAIN / VALIDATION SPLIT
# ============================================================

X_train, X_val, Y_train, Y_val = train_test_split(
    X,
    Y,
    test_size=0.25,
    random_state=SEED,
    stratify=Y
)


print("\nTraining samples:", len(X_train))
print("Validation samples:", len(X_val))

print(
    "Training benign:",
    np.sum(Y_train == 0)
)

print(
    "Training DDoS:",
    np.sum(Y_train == 1)
)

print(
    "Validation benign:",
    np.sum(Y_val == 0)
)

print(
    "Validation DDoS:",
    np.sum(Y_val == 1)
)


# ============================================================
# LOAD ORIGINAL MODEL
# ============================================================

print("\nLoading original LUCID model...")

model = load_model(
    ORIGINAL_MODEL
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
# SHOW LAYERS
# ============================================================

print("\nMODEL LAYERS")
print("-" * 80)

for i, layer in enumerate(model.layers):

    print(
        "{:>3} | {:<35} | trainable={}".format(
            i,
            layer.name,
            layer.trainable
        )
    )


# ============================================================
# FREEZE EARLY LAYERS
# ============================================================

print("\nConfiguring targeted fine-tuning...")

for layer in model.layers:

    layer.trainable = False


# Train the final 4 layers.
#
# This is deliberately more than the previous experiment,
# but still avoids changing the entire feature extractor.

trainable_layers = 4

for layer in model.layers[-trainable_layers:]:

    layer.trainable = True


print(
    "\nTrainable final layers:",
    trainable_layers
)

print("\nTRAINABLE LAYERS")
print("-" * 80)

for i, layer in enumerate(model.layers):

    if layer.trainable:

        print(
            i,
            layer.name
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
# SAVE INITIAL WEIGHTS
# ============================================================

initial_weights = []

for layer in model.layers:

    weights = layer.get_weights()

    if len(weights) > 0:

        initial_weights.append(
            [
                np.copy(w)
                for w in weights
            ]
        )

    else:

        initial_weights.append([])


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
    patience=7,
    restore_best_weights=True,
    verbose=1
)


reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=1e-6,
    verbose=1
)


# ============================================================
# TRAIN
# ============================================================

print("\n")
print("=" * 80)
print("STARTING TARGETED FINE-TUNING")
print("=" * 80)

history = model.fit(
    X_train,
    Y_train,
    validation_data=(
        X_val,
        Y_val
    ),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    shuffle=True,
    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr
    ],
    verbose=1
)


# ============================================================
# WEIGHT CHANGE ANALYSIS
# ============================================================

print("\n")
print("=" * 80)
print("WEIGHT CHANGE ANALYSIS")
print("=" * 80)

total_changed = 0

for i, layer in enumerate(model.layers):

    old_weights = initial_weights[i]
    new_weights = layer.get_weights()

    if len(old_weights) == 0:

        continue

    layer_change = 0.0

    for old, new in zip(
        old_weights,
        new_weights
    ):

        layer_change += np.mean(
            np.abs(new - old)
        )

    if layer_change > 0:

        total_changed += 1

        print(
            "Layer {:>3} {:<35} change={:.10f}".format(
                i,
                layer.name,
                layer_change
            )
        )


print(
    "\nLayers with changed weights:",
    total_changed
)


# ============================================================
# LOAD BEST MODEL
# ============================================================

print("\nLoading best targeted model...")

best_model = load_model(
    OUTPUT_MODEL
)

print("Best model loaded.")


# ============================================================
# VALIDATION PREDICTIONS
# ============================================================

print("\nRunning validation predictions...")

prob = best_model.predict(
    X_val,
    verbose=0
).reshape(-1)

pred = (
    prob >= 0.5
).astype(int)


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    Y_val,
    pred
)

precision = precision_score(
    Y_val,
    pred,
    zero_division=0
)

recall = recall_score(
    Y_val,
    pred,
    zero_division=0
)

f1 = f1_score(
    Y_val,
    pred,
    zero_division=0
)

cm = confusion_matrix(
    Y_val,
    pred,
    labels=[0, 1]
)

TN, FP, FN, TP = cm.ravel()

fpr = FP / (FP + TN) if (FP + TN) else 0

tnr = TN / (TN + FP) if (TN + FP) else 0

fnr = FN / (FN + TP) if (FN + TP) else 0


# ============================================================
# RESULTS
# ============================================================

print("\n")
print("=" * 80)
print("TARGETED ADAPTATION VALIDATION RESULTS")
print("=" * 80)

print(
    "Accuracy  : {:.2f}%".format(
        accuracy * 100
    )
)

print(
    "Precision : {:.2f}%".format(
        precision * 100
    )
)

print(
    "Recall    : {:.2f}%".format(
        recall * 100
    )
)

print(
    "F1 Score  : {:.2f}%".format(
        f1 * 100
    )
)

print(
    "FPR       : {:.2f}%".format(
        fpr * 100
    )
)

print(
    "TNR       : {:.2f}%".format(
        tnr * 100
    )
)

print(
    "FNR       : {:.2f}%".format(
        fnr * 100
    )
)

print("\nConfusion Matrix:")

print(
    "TN:",
    TN
)

print(
    "FP:",
    FP
)

print(
    "FN:",
    FN
)

print(
    "TP:",
    TP
)


# ============================================================
# FINAL
# ============================================================

print("\n")
print("=" * 80)
print("TARGETED FINE-TUNING COMPLETED")
print("=" * 80)

print(
    "\nSaved model:"
)

print(
    OUTPUT_MODEL
)

print("\n")