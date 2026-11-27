import h5py
import numpy as np

from tensorflow.keras.models import load_model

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

DATASET_PATH = (
    r".\sample-dataset\preprocessed"
    r"\10t-10n-DOS2019-dataset-test.hdf5"
)

MODEL_PATH = (
    r".\output\10t-10n-DOS2019-LUCID.h5"
)


# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 70)
print("LUCID SHORT-FLOW ANALYSIS")
print("=" * 70)

print("\nLoading dataset...")

with h5py.File(DATASET_PATH, "r") as f:

    X = np.array(
        f["set_x"][:],
        dtype=np.float32
    )

    Y = np.array(
        f["set_y"][:],
        dtype=np.int32
    )


print("Dataset:", X.shape)
print("Labels:", Y.shape)


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading model...")

model = load_model(
    MODEL_PATH
)

print("Model loaded.")

print(
    "Model input:",
    model.input_shape
)


# ============================================================
# DETERMINE FRAGMENT LENGTH
# ============================================================

lengths = np.count_nonzero(
    np.sum(X, axis=2),
    axis=1
)


# ============================================================
# SELECT 2-PACKET SAMPLES
# ============================================================

mask = (
    lengths == 2
)

X_short = X[mask]

Y_short = Y[mask]

length_short = lengths[mask]


print("\n")
print("=" * 70)
print("2-PACKET DATASET")
print("=" * 70)

print(
    "Number of samples:",
    len(X_short)
)

print(
    "Benign:",
    np.sum(Y_short == 0)
)

print(
    "DDoS:",
    np.sum(Y_short == 1)
)


# ============================================================
# PREDICT
# ============================================================

print("\nRunning predictions...")

predictions = model.predict(
    X_short,
    batch_size=2048,
    verbose=0
)

probabilities = np.squeeze(
    predictions
)

Y_pred = (
    probabilities > 0.5
).astype(np.int32)


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    Y_short,
    Y_pred
)

precision = precision_score(
    Y_short,
    Y_pred,
    zero_division=0
)

recall = recall_score(
    Y_short,
    Y_pred,
    zero_division=0
)

f1 = f1_score(
    Y_short,
    Y_pred,
    zero_division=0
)


print("\n")
print("=" * 70)
print("2-PACKET PERFORMANCE")
print("=" * 70)

print(
    f"Accuracy : {accuracy * 100:.2f}%"
)

print(
    f"Precision: {precision * 100:.2f}%"
)

print(
    f"Recall   : {recall * 100:.2f}%"
)

print(
    f"F1 Score : {f1 * 100:.2f}%"
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

tn, fp, fn, tp = (
    confusion_matrix(
        Y_short,
        Y_pred,
        labels=[0, 1]
    ).ravel()
)


print("\n")
print("=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)


# ============================================================
# PROBABILITY STATISTICS
# ============================================================

print("\n")
print("=" * 70)
print("PROBABILITY STATISTICS")
print("=" * 70)


benign_probabilities = (
    probabilities[Y_short == 0]
)

ddos_probabilities = (
    probabilities[Y_short == 1]
)


if len(benign_probabilities) > 0:

    print("\nBenign 2-packet samples:")

    print(
        "Min:",
        f"{np.min(benign_probabilities):.6f}"
    )

    print(
        "Max:",
        f"{np.max(benign_probabilities):.6f}"
    )

    print(
        "Mean:",
        f"{np.mean(benign_probabilities):.6f}"
    )


print("\nDDoS 2-packet samples:")

print(
    "Min:",
    f"{np.min(ddos_probabilities):.6f}"
)

print(
    "Max:",
    f"{np.max(ddos_probabilities):.6f}"
)

print(
    "Mean:",
    f"{np.mean(ddos_probabilities):.6f}"
)


# ============================================================
# FALSE POSITIVE DETAILS
# ============================================================

false_positive_indices = np.where(
    (Y_short == 0) &
    (Y_pred == 1)
)[0]


false_negative_indices = np.where(
    (Y_short == 1) &
    (Y_pred == 0)
)[0]


print("\n")
print("=" * 70)
print("ERROR ANALYSIS")
print("=" * 70)

print(
    "False positives:",
    len(false_positive_indices)
)

print(
    "False negatives:",
    len(false_negative_indices)
)


# ============================================================
# SHOW BENIGN PREDICTIONS
# ============================================================

print("\n")
print("BENIGN 2-PACKET PREDICTIONS")

for i in range(
    len(benign_probabilities)
):

    print(
        f"Sample {i:03d} | "
        f"Probability: "
        f"{benign_probabilities[i]:.6f} | "
        f"Prediction: "
        f"{'DDOS' if benign_probabilities[i] > 0.5 else 'BENIGN'}"
    )


# ============================================================
# SHOW DDoS PREDICTIONS
# ============================================================

print("\n")
print("DDOS 2-PACKET PROBABILITY SUMMARY")

print(
    "DDoS samples predicted as DDoS:",
    np.sum(
        ddos_probabilities > 0.5
    )
)

print(
    "DDoS samples predicted as benign:",
    np.sum(
        ddos_probabilities <= 0.5
    )
)


# ============================================================
# COMPLETE
# ============================================================

print("\n")
print("=" * 70)
print("SHORT-FLOW ANALYSIS COMPLETED")
print("=" * 70)