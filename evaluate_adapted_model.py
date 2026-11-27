import numpy as np
import h5py
from tensorflow.keras.models import load_model
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ============================================================
# FILES
# ============================================================

LIVE_TEST = r".\live_benign_test.npz"

DOS2019_TEST = (
    r".\sample-dataset\preprocessed"
    r"\10t-10n-DOS2019-dataset-test.hdf5"
)

ORIGINAL_MODEL = r".\output\10t-10n-DOS2019-LUCID.h5"

ADAPTED_MODEL = r".\output\10t-10n-DOS2019-LUCID-adapted.h5"


FEATURES = [
    "timestamp",
    "packet_length",
    "highest_layer",
    "IP_flags",
    "protocols",
    "TCP_length",
    "TCP_ack",
    "TCP_flags",
    "TCP_window_size",
    "UDP_length",
    "ICMP_type"
]


# ============================================================
# LOAD HDF5
# ============================================================

def load_hdf5(path):

    f = h5py.File(path, "r")

    X = np.array(f["set_x"][:])
    Y = np.array(f["set_y"][:])

    f.close()

    return X, Y


# ============================================================
# PREPARE MODEL INPUT
# ============================================================

def prepare_X(X):

    X = np.asarray(X, dtype=np.float32)

    if X.ndim == 3:
        X = np.expand_dims(X, axis=3)

    return X


# ============================================================
# PREDICT
# ============================================================

def predict(model, X):

    X = prepare_X(X)

    probabilities = model.predict(
        X,
        batch_size=256,
        verbose=0
    )

    probabilities = np.asarray(probabilities).reshape(-1)

    return probabilities


# ============================================================
# FLOW LENGTH
# ============================================================

def get_lengths(X):

    return np.count_nonzero(
        np.sum(X, axis=2),
        axis=1
    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(Y, probabilities, threshold=0.5):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        Y,
        predictions,
        labels=[0, 1]
    ).ravel()

    accuracy = accuracy_score(
        Y,
        predictions
    )

    precision = precision_score(
        Y,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        Y,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        Y,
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
# PRINT METRICS
# ============================================================

def print_metrics(name, metrics):

    print()
    print("=" * 70)
    print(name)
    print("=" * 70)

    print(
        "Accuracy  : {:.2f}%".format(
            metrics["accuracy"] * 100
        )
    )

    print(
        "Precision : {:.2f}%".format(
            metrics["precision"] * 100
        )
    )

    print(
        "Recall    : {:.2f}%".format(
            metrics["recall"] * 100
        )
    )

    print(
        "F1 Score  : {:.2f}%".format(
            metrics["f1"] * 100
        )
    )

    print(
        "FPR       : {:.2f}%".format(
            metrics["fpr"] * 100
        )
    )

    print(
        "TNR       : {:.2f}%".format(
            metrics["tnr"] * 100
        )
    )

    print(
        "FNR       : {:.2f}%".format(
            metrics["fnr"] * 100
        )
    )

    print()

    print("TN:", metrics["tn"])
    print("FP:", metrics["fp"])
    print("FN:", metrics["fn"])
    print("TP:", metrics["tp"])


# ============================================================
# FLOW LENGTH ANALYSIS
# ============================================================

def analyze_by_length(
    name,
    Y,
    probabilities,
    lengths,
    threshold
):

    print()
    print("=" * 70)
    print(name)
    print("=" * 70)

    print(
        "{:<8} {:<10} {:<10} {:<10} {:<12}".format(
            "Length",
            "Samples",
            "Benign",
            "DDoS",
            "FPR"
        )
    )

    print("-" * 55)

    predictions = (
        probabilities >= threshold
    ).astype(int)

    for length in sorted(np.unique(lengths)):

        mask = lengths == length

        y = Y[mask]
        p = predictions[mask]

        benign = np.sum(y == 0)
        ddos = np.sum(y == 1)

        fp = np.sum(
            (y == 0) &
            (p == 1)
        )

        tn = np.sum(
            (y == 0) &
            (p == 0)
        )

        if benign > 0:
            fpr = fp / (fp + tn)
        else:
            fpr = 0

        print(
            "{:<8} {:<10} {:<10} {:<10} {:<11.2f}%".format(
                length,
                len(y),
                benign,
                ddos,
                fpr * 100
            )
        )


# ============================================================
# THRESHOLD ANALYSIS
# ============================================================

def threshold_analysis(
    name,
    Y,
    probabilities
):

    print()
    print("=" * 80)
    print(name)
    print("=" * 80)

    print(
        "{:<10} {:<10} {:<10} {:<10} {:<10} {:<10}".format(
            "Threshold",
            "Accuracy",
            "Precision",
            "Recall",
            "F1",
            "FPR"
        )
    )

    print("-" * 70)

    thresholds = [
        0.50,
        0.60,
        0.70,
        0.80,
        0.85,
        0.90,
        0.95
    ]

    for threshold in thresholds:

        m = calculate_metrics(
            Y,
            probabilities,
            threshold
        )

        print(
            "{:<10.2f} {:<9.2f}% {:<9.2f}% {:<9.2f}% {:<9.2f}% {:<9.2f}%".format(
                threshold,
                m["accuracy"] * 100,
                m["precision"] * 100,
                m["recall"] * 100,
                m["f1"] * 100,
                m["fpr"] * 100
            )
        )


# ============================================================
# MAIN
# ============================================================

print("=" * 80)
print("ORIGINAL vs ADAPTED MODEL")
print("REAL BENIGN + DOS2019 EVALUATION")
print("=" * 80)


# ============================================================
# LOAD REAL BENIGN TEST
# ============================================================

print("\nLoading held-out real benign traffic...")

live_data = np.load(
    LIVE_TEST,
    allow_pickle=True
)

X_live = live_data["X"]

print(
    "Real benign samples:",
    X_live.shape
)


# ============================================================
# LOAD DOS2019 TEST
# ============================================================

print("\nLoading DOS2019 test dataset...")

X_dos, Y_dos = load_hdf5(
    DOS2019_TEST
)

print(
    "DOS2019 samples:",
    X_dos.shape
)

print(
    "DOS2019 labels:",
    np.unique(
        Y_dos,
        return_counts=True
    )
)


# ============================================================
# CREATE COMBINED EVALUATION SET
# ============================================================

# Real live traffic is BENIGN = 0

Y_live = np.zeros(
    len(X_live),
    dtype=np.int32
)


X_combined = np.concatenate(
    [
        X_dos,
        X_live
    ],
    axis=0
)

Y_combined = np.concatenate(
    [
        Y_dos,
        Y_live
    ],
    axis=0
)


print("\nCombined evaluation dataset:")
print(
    "Samples:",
    X_combined.shape
)

print(
    "Labels:",
    np.unique(
        Y_combined,
        return_counts=True
    )
)


# ============================================================
# LOAD MODELS
# ============================================================

print("\nLoading original model...")

original_model = load_model(
    ORIGINAL_MODEL
)

print("Original model loaded.")


print("\nLoading adapted model...")

adapted_model = load_model(
    ADAPTED_MODEL
)

print("Adapted model loaded.")


# ============================================================
# PREDICTIONS
# ============================================================

print("\nRunning original model...")

original_prob = predict(
    original_model,
    X_combined
)


print("Running adapted model...")

adapted_prob = predict(
    adapted_model,
    X_combined
)


# ============================================================
# ORIGINAL MODEL
# ============================================================

original_metrics = calculate_metrics(
    Y_combined,
    original_prob,
    0.5
)

print_metrics(
    "ORIGINAL MODEL - THRESHOLD 0.50",
    original_metrics
)


# ============================================================
# ADAPTED MODEL
# ============================================================

adapted_metrics = calculate_metrics(
    Y_combined,
    adapted_prob,
    0.5
)

print_metrics(
    "ADAPTED MODEL - THRESHOLD 0.50",
    adapted_metrics
)


# ============================================================
# REAL BENIGN ONLY
# ============================================================

print()
print("=" * 80)
print("HELD-OUT REAL BENIGN ONLY")
print("=" * 80)


original_live_prob = original_prob[
    len(X_dos):
]

adapted_live_prob = adapted_prob[
    len(X_dos):
]


Y_live_eval = np.zeros(
    len(X_live),
    dtype=np.int32
)


original_live_metrics = calculate_metrics(
    Y_live_eval,
    original_live_prob,
    0.5
)

adapted_live_metrics = calculate_metrics(
    Y_live_eval,
    adapted_live_prob,
    0.5
)


print_metrics(
    "ORIGINAL MODEL - REAL BENIGN",
    original_live_metrics
)


print_metrics(
    "ADAPTED MODEL - REAL BENIGN",
    adapted_live_metrics
)


# ============================================================
# DOS2019 ONLY
# ============================================================

print()
print("=" * 80)
print("DOS2019 TEST ONLY")
print("=" * 80)


original_dos_prob = original_prob[
    :len(X_dos)
]

adapted_dos_prob = adapted_prob[
    :len(X_dos)
]


original_dos_metrics = calculate_metrics(
    Y_dos,
    original_dos_prob,
    0.5
)

adapted_dos_metrics = calculate_metrics(
    Y_dos,
    adapted_dos_prob,
    0.5
)


print_metrics(
    "ORIGINAL MODEL - DOS2019",
    original_dos_metrics
)


print_metrics(
    "ADAPTED MODEL - DOS2019",
    adapted_dos_metrics
)


# ============================================================
# FLOW LENGTHS
# ============================================================

combined_lengths = get_lengths(
    X_combined
)


analyze_by_length(
    "ORIGINAL MODEL - BY FLOW LENGTH",
    Y_combined,
    original_prob,
    combined_lengths,
    0.5
)


analyze_by_length(
    "ADAPTED MODEL - BY FLOW LENGTH",
    Y_combined,
    adapted_prob,
    combined_lengths,
    0.5
)


# ============================================================
# THRESHOLD ANALYSIS
# ============================================================

threshold_analysis(
    "ORIGINAL MODEL - THRESHOLD ANALYSIS",
    Y_combined,
    original_prob
)


threshold_analysis(
    "ADAPTED MODEL - THRESHOLD ANALYSIS",
    Y_combined,
    adapted_prob
)


# ============================================================
# REAL BENIGN THRESHOLD ANALYSIS
# ============================================================

threshold_analysis(
    "ORIGINAL MODEL - REAL BENIGN THRESHOLDS",
    Y_live_eval,
    original_live_prob
)


threshold_analysis(
    "ADAPTED MODEL - REAL BENIGN THRESHOLDS",
    Y_live_eval,
    adapted_live_prob
)


print()
print("=" * 80)
print("EVALUATION COMPLETED")
print("=" * 80)