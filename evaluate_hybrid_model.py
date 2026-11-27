import os
import numpy as np
import h5py
import joblib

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

ORIGINAL_MODEL = r".\output\10t-10n-DOS2019-LUCID.h5"
SHORT_MODEL = r".\output\short_flow_detector.pkl"

LIVE_TEST = r".\live_benign_test.npz"

DOS2019_TEST = (
    r".\sample-dataset\preprocessed"
    r"\10t-10n-DOS2019-dataset-test.hdf5"
)

LUCID_THRESHOLD = 0.50
SHORT_THRESHOLD = 0.50


FEATURE_NAMES = [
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

    with h5py.File(path, "r") as f:
        X = np.array(f["set_x"][:])
        Y = np.array(f["set_y"][:])

    return X, Y


# ============================================================
# FLOW LENGTH
# ============================================================

def get_flow_lengths(X):

    return np.count_nonzero(
        np.sum(X, axis=2),
        axis=1
    )


# ============================================================
# SHORT-FLOW FEATURES
# ============================================================

def extract_short_features(X):

    result = []

    for sample in X:

        mask = np.any(
            sample != 0,
            axis=1
        )

        packets = sample[mask]

        if len(packets) == 0:
            packets = np.zeros(
                (1, 11)
            )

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

        row = np.concatenate([
            p1,
            p2,
            plast,
            mean,
            std,
            diff
        ])

        result.append(row)

    return np.asarray(result)


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    y_true,
    probabilities,
    threshold=0.50
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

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

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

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
        "tp": tp,
        "predictions": predictions
    }


# ============================================================
# PRINT METRICS
# ============================================================

def print_metrics(
    title,
    metrics
):

    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)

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

    print("\nConfusion Matrix:")
    print("TN:", metrics["tn"])
    print("FP:", metrics["fp"])
    print("FN:", metrics["fn"])
    print("TP:", metrics["tp"])


# ============================================================
# ORIGINAL LUCID PREDICTIONS
# ============================================================

def original_lucid_predict(
    model,
    X
):

    X_input = X.reshape(
        (
            X.shape[0],
            X.shape[1],
            X.shape[2],
            1
        )
    )

    probabilities = model.predict(
        X_input,
        verbose=0
    ).reshape(-1)

    return probabilities


# ============================================================
# HYBRID PREDICTION
# ============================================================

def hybrid_predict(
    X,
    original_model,
    short_model
):

    lengths = get_flow_lengths(X)

    probabilities = np.zeros(
        len(X),
        dtype=float
    )

    # --------------------------------------------------------
    # SHORT FLOWS: 1-2 packets
    # --------------------------------------------------------

    short_mask = lengths <= 2

    if np.any(short_mask):

        X_short = X[
            short_mask
        ]

        short_features = extract_short_features(
            X_short
        )

        short_prob = short_model.predict_proba(
            short_features
        )[:, 1]

        probabilities[
            short_mask
        ] = short_prob

    # --------------------------------------------------------
    # NORMAL FLOWS: 3+ packets
    # --------------------------------------------------------

    normal_mask = lengths >= 3

    if np.any(normal_mask):

        X_normal = X[
            normal_mask
        ]

        normal_prob = original_lucid_predict(
            original_model,
            X_normal
        )

        probabilities[
            normal_mask
        ] = normal_prob

    predictions = (
        probabilities >= SHORT_THRESHOLD
    ).astype(int)

    return (
        probabilities,
        predictions,
        lengths
    )


# ============================================================
# MAIN
# ============================================================

print("=" * 78)
print("HYBRID LUCID EVALUATION")
print("=" * 78)

print(
    "\nArchitecture:"
)

print(
    "1-2 packets  -> Short-flow Random Forest"
)

print(
    "3+ packets   -> Original LUCID CNN"
)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading DOS2019 test dataset...")

X_dos, Y_dos = load_hdf5(
    DOS2019_TEST
)

print(
    "DOS2019:",
    X_dos.shape
)

print(
    "Labels:",
    np.unique(
        Y_dos,
        return_counts=True
    )
)


print("\nLoading held-out real benign data...")

live = np.load(
    LIVE_TEST,
    allow_pickle=True
)

X_live = live["X"]

Y_live = np.zeros(
    len(X_live),
    dtype=int
)

print(
    "Real benign:",
    X_live.shape
)


# ============================================================
# COMBINED DATASET
# ============================================================

X_combined = np.concatenate([
    X_live,
    X_dos
])

Y_combined = np.concatenate([
    Y_live,
    Y_dos
])

print(
    "\nCombined:",
    X_combined.shape
)

print(
    "Combined labels:",
    np.unique(
        Y_combined,
        return_counts=True
    )
)


# ============================================================
# LOAD MODELS
# ============================================================

print("\nLoading original LUCID model...")

original_model = load_model(
    ORIGINAL_MODEL
)

print(
    "Original model loaded."
)


print("\nLoading short-flow detector...")

short_artifact = joblib.load(
    SHORT_MODEL
)

short_model = short_artifact["model"]

print(
    "Short-flow detector loaded."
)


# ============================================================
# ORIGINAL MODEL
# ============================================================

print("\nRunning ORIGINAL LUCID...")

original_prob = original_lucid_predict(
    original_model,
    X_combined
)

original_metrics = calculate_metrics(
    Y_combined,
    original_prob,
    LUCID_THRESHOLD
)

print_metrics(
    "ORIGINAL LUCID — COMBINED",
    original_metrics
)


# ============================================================
# HYBRID MODEL
# ============================================================

print("\nRunning HYBRID LUCID...")

hybrid_prob, hybrid_pred, lengths = hybrid_predict(
    X_combined,
    original_model,
    short_model
)

hybrid_metrics = calculate_metrics(
    Y_combined,
    hybrid_prob,
    SHORT_THRESHOLD
)

print_metrics(
    "HYBRID LUCID — COMBINED",
    hybrid_metrics
)


# ============================================================
# REAL BENIGN ONLY
# ============================================================

print(
    "\n" + "=" * 78
)

print(
    "HELD-OUT REAL BENIGN COMPARISON"
)

print(
    "=" * 78
)

original_live_prob = original_prob[
    :len(X_live)
]

hybrid_live_prob = hybrid_prob[
    :len(X_live)
]

original_live_metrics = calculate_metrics(
    Y_live,
    original_live_prob,
    LUCID_THRESHOLD
)

hybrid_live_metrics = calculate_metrics(
    Y_live,
    hybrid_live_prob,
    SHORT_THRESHOLD
)

print_metrics(
    "ORIGINAL LUCID — REAL BENIGN",
    original_live_metrics
)

print_metrics(
    "HYBRID LUCID — REAL BENIGN",
    hybrid_live_metrics
)


# ============================================================
# DOS2019 ONLY
# ============================================================

print(
    "\n" + "=" * 78
)

print(
    "DOS2019 TEST COMPARISON"
)

print(
    "=" * 78
)

original_dos_prob = original_prob[
    len(X_live):
]

hybrid_dos_prob = hybrid_prob[
    len(X_live):
]

original_dos_metrics = calculate_metrics(
    Y_dos,
    original_dos_prob,
    LUCID_THRESHOLD
)

hybrid_dos_metrics = calculate_metrics(
    Y_dos,
    hybrid_dos_prob,
    SHORT_THRESHOLD
)

print_metrics(
    "ORIGINAL LUCID — DOS2019",
    original_dos_metrics
)

print_metrics(
    "HYBRID LUCID — DOS2019",
    hybrid_dos_metrics
)


# ============================================================
# BY FLOW LENGTH
# ============================================================

print(
    "\n" + "=" * 78
)

print(
    "HYBRID RESULTS BY FLOW LENGTH"
)

print(
    "=" * 78
)

print(
    "{:<8}{:<10}{:<10}{:<10}{:<12}".format(
        "Length",
        "Samples",
        "Benign",
        "DDoS",
        "FPR"
    )
)

for length in sorted(
    np.unique(lengths)
):

    mask = (
        lengths == length
    )

    y = Y_combined[
        mask
    ]

    pred = hybrid_pred[
        mask
    ]

    benign_mask = (
        y == 0
    )

    if np.sum(benign_mask) > 0:

        fp = np.sum(
            pred[benign_mask] == 1
        )

        benign_count = np.sum(
            benign_mask
        )

        fpr = (
            fp / benign_count
        )

    else:

        fpr = 0

    print(
        "{:<8}{:<10}{:<10}{:<10}{:<12.2f}%".format(
            int(length),
            len(y),
            np.sum(y == 0),
            np.sum(y == 1),
            fpr * 100
        )
    )


# ============================================================
# SHORT-FLOW COMPARISON
# ============================================================

short_mask = (
    lengths <= 2
)

print(
    "\n" + "=" * 78
)

print(
    "SHORT-FLOW ORIGINAL vs HYBRID"
)

print(
    "=" * 78
)

short_y = Y_combined[
    short_mask
]

original_short_prob = original_prob[
    short_mask
]

hybrid_short_prob = hybrid_prob[
    short_mask
]

original_short_metrics = calculate_metrics(
    short_y,
    original_short_prob,
    LUCID_THRESHOLD
)

hybrid_short_metrics = calculate_metrics(
    short_y,
    hybrid_short_prob,
    SHORT_THRESHOLD
)

print_metrics(
    "ORIGINAL LUCID — SHORT FLOWS",
    original_short_metrics
)

print_metrics(
    "HYBRID — SHORT FLOWS",
    hybrid_short_metrics
)


# ============================================================
# IMPROVEMENT SUMMARY
# ============================================================

print(
    "\n" + "=" * 78
)

print(
    "IMPROVEMENT SUMMARY"
)

print(
    "=" * 78
)

orig_fpr = (
    original_live_metrics["fpr"]
    * 100
)

hyb_fpr = (
    hybrid_live_metrics["fpr"]
    * 100
)

orig_recall = (
    original_dos_metrics["recall"]
    * 100
)

hyb_recall = (
    hybrid_dos_metrics["recall"]
    * 100
)

print(
    "Real benign FPR:"
)

print(
    "Original : {:.2f}%".format(
        orig_fpr
    )
)

print(
    "Hybrid   : {:.2f}%".format(
        hyb_fpr
    )
)

print(
    "Improvement: {:.2f} percentage points".format(
        orig_fpr - hyb_fpr
    )
)

print(
    "\nDOS2019 DDoS recall:"
)

print(
    "Original : {:.2f}%".format(
        orig_recall
    )
)

print(
    "Hybrid   : {:.2f}%".format(
        hyb_recall
    )
)

print(
    "Change: {:.2f} percentage points".format(
        hyb_recall - orig_recall
    )
)


# ============================================================
# FINAL
# ============================================================

print(
    "\n" + "=" * 78
)

print(
    "HYBRID EVALUATION COMPLETED"
)

print(
    "=" * 78
)