import os
import joblib
import numpy as np
import tensorflow as tf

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

FRESH_DATA = r".\fresh_live_samples.npz"

LUCID_MODEL = r".\output\10t-10n-DOS2019-LUCID.h5"

SHORT_MODEL = r".\output\short_flow_detector.pkl"


# ============================================================
# FLOW LENGTH
# ============================================================

def get_flow_lengths(X):
    return np.count_nonzero(
        np.sum(X, axis=2),
        axis=1
    )


# ============================================================
# SHORT-FLOW FEATURE EXTRACTION
# MUST MATCH train_short_flow_detector.py
# ============================================================

def extract_features(X):

    features = []

    for sample in X:

        packet_mask = np.any(sample != 0, axis=1)

        packets = sample[packet_mask]

        if len(packets) == 0:
            packets = np.zeros((1, 11))

        p1 = packets[0]

        if len(packets) >= 2:
            p2 = packets[1]
        else:
            p2 = np.zeros(11)

        plast = packets[-1]

        mean = np.mean(
            packets,
            axis=0
        )

        std = np.std(
            packets,
            axis=0
        )

        diff = p2 - p1

        row_features = np.concatenate([
            p1,
            p2,
            plast,
            mean,
            std,
            diff
        ])

        features.append(row_features)

    return np.asarray(
        features,
        dtype=np.float32
    )


# ============================================================
# METRICS
# ============================================================

def print_metrics(title, y_true, predictions):

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    accuracy = accuracy_score(
        y_true,
        predictions
    )

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0
    )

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

    fnr = (
        fn / (fn + tp)
        if (fn + tp) > 0
        else 0
    )

    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)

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

    print("TN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "tnr": tnr,
        "fnr": fnr,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }


# ============================================================
# START
# ============================================================

print("=" * 78)
print("HYBRID LUCID — FRESH BENIGN EVALUATION")
print("=" * 78)


# ============================================================
# LOAD FRESH DATA
# ============================================================

print("\nLoading fresh live traffic...")

data = np.load(
    FRESH_DATA,
    allow_pickle=True
)

X = data["X"]

keys = (
    data["keys"]
    if "keys" in data
    else None
)

print(
    "Fresh samples:",
    X.shape
)

if keys is not None:
    print(
        "Flow keys:",
        keys.shape
    )


# ============================================================
# FLOW LENGTHS
# ============================================================

lengths = get_flow_lengths(X)

print("\nFresh flow length distribution:")

unique_lengths = sorted(
    np.unique(lengths)
)

for length in unique_lengths:

    count = np.sum(
        lengths == length
    )

    print(
        "Length {:2d}: {:3d} samples".format(
            length,
            count
        )
    )


# ============================================================
# LOAD ORIGINAL LUCID
# ============================================================

print("\nLoading original LUCID model...")

lucid_model = tf.keras.models.load_model(
    LUCID_MODEL,
    compile=False
)

print("Original model loaded.")


# ============================================================
# LOAD SHORT-FLOW DETECTOR
# ============================================================

print("\nLoading short-flow detector...")

artifact = joblib.load(
    SHORT_MODEL
)

short_detector = artifact["model"]

short_threshold = artifact.get(
    "threshold",
    0.50
)

short_max_length = artifact.get(
    "max_flow_length",
    2
)

print("Short-flow detector loaded.")

print(
    "Short-flow threshold:",
    short_threshold
)

print(
    "Short-flow maximum length:",
    short_max_length
)


# ============================================================
# PREPARE OUTPUT
# ============================================================

final_probabilities = np.zeros(
    len(X),
    dtype=np.float32
)

final_predictions = np.zeros(
    len(X),
    dtype=np.int32
)


# ============================================================
# SPLIT SHORT / LONG
# ============================================================

short_mask = lengths <= short_max_length

long_mask = lengths > short_max_length

short_indices = np.where(
    short_mask
)[0]

long_indices = np.where(
    long_mask
)[0]


print("\n" + "=" * 78)
print("HYBRID ROUTING")
print("=" * 78)

print(
    "Short-flow samples (1-{} packets): {}".format(
        short_max_length,
        len(short_indices)
    )
)

print(
    "Long-flow samples (3+ packets):",
    len(long_indices)
)


# ============================================================
# SHORT-FLOW RANDOM FOREST
# ============================================================

if len(short_indices) > 0:

    print(
        "\nRunning short-flow Random Forest..."
    )

    X_short = X[
        short_indices
    ]

    X_short_features = extract_features(
        X_short
    )

    short_probabilities = short_detector.predict_proba(
        X_short_features
    )[:, 1]

    short_predictions = (
        short_probabilities >= short_threshold
    ).astype(np.int32)

    final_probabilities[
        short_indices
    ] = short_probabilities

    final_predictions[
        short_indices
    ] = short_predictions


# ============================================================
# LONG-FLOW LUCID CNN
# ============================================================

if len(long_indices) > 0:

    print(
        "\nRunning original LUCID CNN..."
    )

    X_long = X[
        long_indices
    ]

    X_long_input = X_long[
        ..., np.newaxis
    ]

    long_probabilities = lucid_model.predict(
        X_long_input,
        verbose=0
    ).reshape(-1)

    long_predictions = (
        long_probabilities >= 0.50
    ).astype(np.int32)

    final_probabilities[
        long_indices
    ] = long_probabilities

    final_predictions[
        long_indices
    ] = long_predictions


# ============================================================
# OVERALL FRESH BENIGN RESULT
# ============================================================

# All fresh traffic is BENIGN.
y_true = np.zeros(
    len(X),
    dtype=np.int32
)

overall = print_metrics(
    "HYBRID LUCID — FRESH BENIGN",
    y_true,
    final_predictions
)


# ============================================================
# ORIGINAL MODEL FOR COMPARISON
# ============================================================

print("\nRunning original LUCID on ALL fresh traffic...")

X_input = X[
    ..., np.newaxis
]

original_probabilities = lucid_model.predict(
    X_input,
    verbose=0
).reshape(-1)

original_predictions = (
    original_probabilities >= 0.50
).astype(np.int32)

original = print_metrics(
    "ORIGINAL LUCID — FRESH BENIGN",
    y_true,
    original_predictions
)


# ============================================================
# IMPROVEMENT
# ============================================================

print("\n" + "=" * 78)
print("FRESH BENIGN IMPROVEMENT")
print("=" * 78)

print(
    "Original FPR : {:.2f}%".format(
        original["fpr"] * 100
    )
)

print(
    "Hybrid FPR   : {:.2f}%".format(
        overall["fpr"] * 100
    )
)

improvement = (
    original["fpr"] -
    overall["fpr"]
)

print(
    "Improvement   : {:.2f} percentage points".format(
        improvement * 100
    )
)

if original["fpr"] > 0:

    relative = (
        improvement /
        original["fpr"]
    ) * 100

    print(
        "Relative      : {:.2f}%".format(
            relative
        )
    )


# ============================================================
# RESULTS BY FLOW LENGTH
# ============================================================

print("\n" + "=" * 78)
print("HYBRID RESULTS BY FLOW LENGTH")
print("=" * 78)

print(
    "{:<8} {:<10} {:<10} {:<10} {:<10} {:<12}".format(
        "Length",
        "Samples",
        "Benign",
        "DDoS",
        "FPR",
        "Mean Prob"
    )
)

print("-" * 78)

for length in unique_lengths:

    mask = (
        lengths == length
    )

    sample_count = np.sum(mask)

    predictions = final_predictions[
        mask
    ]

    probabilities = final_probabilities[
        mask
    ]

    fp = np.sum(
        predictions == 1
    )

    fpr = (
        fp / sample_count
        if sample_count > 0
        else 0
    )

    benign = np.sum(
        predictions == 0
    )

    ddos = np.sum(
        predictions == 1
    )

    mean_prob = np.mean(
        probabilities
    )

    print(
        "{:<8} {:<10} {:<10} {:<10} {:<10.2f} {:<12.6f}".format(
            length,
            sample_count,
            benign,
            ddos,
            fpr * 100,
            mean_prob
        )
    )


# ============================================================
# SHORT FLOW RESULTS
# ============================================================

short_mask = lengths <= short_max_length

if np.any(short_mask):

    print("\n" + "=" * 78)
    print("SHORT-FLOW HYBRID RESULTS")
    print("=" * 78)

    short_predictions = final_predictions[
        short_mask
    ]

    short_probabilities = final_probabilities[
        short_mask
    ]

    short_lengths = lengths[
        short_mask
    ]

    print(
        "Samples:",
        len(short_predictions)
    )

    print(
        "Predicted benign:",
        np.sum(short_predictions == 0)
    )

    print(
        "Predicted DDoS:",
        np.sum(short_predictions == 1)
    )

    print(
        "False-positive rate: {:.2f}%".format(
            np.mean(short_predictions) * 100
        )
    )

    print(
        "Mean probability: {:.6f}".format(
            np.mean(short_probabilities)
        )
    )

    print(
        "Max probability: {:.6f}".format(
            np.max(short_probabilities)
        )
    )


# ============================================================
# MOST DDoS-LIKE FRESH FLOWS
# ============================================================

print("\n" + "=" * 78)
print("MOST DDoS-LIKE FRESH BENIGN FLOWS")
print("=" * 78)

top_n = min(
    20,
    len(X)
)

ranking = np.argsort(
    final_probabilities
)[::-1]

for rank, idx in enumerate(
    ranking[:top_n],
    start=1
):

    flow_key = (
        keys[idx]
        if keys is not None
        else "N/A"
    )

    print(
        "{:02d}. Probability: {:.6f} | Length:{} | Index: {} | Flow: {}".format(
            rank,
            final_probabilities[idx],
            lengths[idx],
            idx,
            flow_key
        )
    )


# ============================================================
# SAVE RESULTS
# ============================================================

np.savez(
    "fresh_hybrid_results.npz",
    probabilities=final_probabilities,
    predictions=final_predictions,
    lengths=lengths,
    keys=keys
    if keys is not None
    else np.array([])
)

print("\n" + "=" * 78)
print("RESULTS SAVED")
print("=" * 78)

print(
    "File: fresh_hybrid_results.npz"
)

print("\n" + "=" * 78)
print("FRESH HYBRID EVALUATION COMPLETED")
print("=" * 78)