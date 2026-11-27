import os
import numpy as np
import joblib
import h5py

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ============================================================
# CONFIG
# ============================================================

MODEL_PATH = r".\output\short_flow_detector.pkl"

LIVE_TEST = r".\live_benign_test.npz"

DOS2019_TEST = (
    r".\sample-dataset\preprocessed"
    r"\10t-10n-DOS2019-dataset-test.hdf5"
)

THRESHOLD = 0.50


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
# FEATURE EXTRACTION
# ============================================================

def extract_features(X):

    result = []

    for sample in X:

        mask = np.any(sample != 0, axis=1)

        packets = sample[mask]

        if len(packets) == 0:
            packets = np.zeros((1, 11))

        p1 = packets[0]

        if len(packets) >= 2:
            p2 = packets[1]
        else:
            p2 = np.zeros(11)

        plast = packets[-1]

        mean = np.mean(packets, axis=0)

        std = np.std(packets, axis=0)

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

def print_metrics(name, y_true, probabilities):

    predictions = (
        probabilities >= THRESHOLD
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

    print("\n" + "=" * 78)
    print(name)
    print("=" * 78)

    print(
        "Samples   :",
        len(y_true)
    )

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

    print("\nConfusion Matrix:")
    print("TN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)

    return predictions


# ============================================================
# MAIN
# ============================================================

print("=" * 78)
print("SHORT-FLOW DETECTOR — UNSEEN DATA EVALUATION")
print("=" * 78)


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading short-flow detector...")

artifact = joblib.load(
    MODEL_PATH
)

model = artifact["model"]

print("Model loaded.")

print(
    "Stored threshold:",
    artifact.get("threshold", 0.50)
)


# ============================================================
# LOAD LIVE TEST
# ============================================================

print("\nLoading held-out real benign traffic...")

live = np.load(
    LIVE_TEST,
    allow_pickle=True
)

X_live = live["X"]

print(
    "Live test:",
    X_live.shape
)


# ============================================================
# SELECT ONLY 1-2 PACKET FLOWS
# ============================================================

live_lengths = get_flow_lengths(
    X_live
)

live_mask = live_lengths <= 2

X_live_short = X_live[
    live_mask
]

print(
    "1-2 packet live flows:",
    len(X_live_short)
)

print(
    "1 packet:",
    np.sum(live_lengths[live_mask] == 1)
)

print(
    "2 packets:",
    np.sum(live_lengths[live_mask] == 2)
)


# ============================================================
# LIVE FEATURES
# ============================================================

X_live_features = extract_features(
    X_live_short
)

live_prob = model.predict_proba(
    X_live_features
)[:, 1]

y_live = np.zeros(
    len(X_live_short),
    dtype=int
)


# ============================================================
# LIVE BENIGN RESULTS
# ============================================================

live_pred = print_metrics(
    "UNSEEN REAL BENIGN — 1-2 PACKET FLOWS",
    y_live,
    live_prob
)


# ============================================================
# LIVE PROBABILITY ANALYSIS
# ============================================================

print("\n" + "=" * 78)
print("REAL BENIGN PROBABILITY DISTRIBUTION")
print("=" * 78)

print(
    "Min probability : {:.6f}".format(
        np.min(live_prob)
    )
)

print(
    "Max probability : {:.6f}".format(
        np.max(live_prob)
    )
)

print(
    "Mean probability: {:.6f}".format(
        np.mean(live_prob)
    )
)

print(
    "Median          : {:.6f}".format(
        np.median(live_prob)
    )
)

print(
    "Predicted benign:",
    np.sum(live_pred == 0)
)

print(
    "Predicted DDoS  :",
    np.sum(live_pred == 1)
)


# ============================================================
# BY FLOW LENGTH
# ============================================================

print("\n" + "=" * 78)
print("REAL BENIGN RESULTS BY FLOW LENGTH")
print("=" * 78)

print(
    "{:<8}{:<10}{:<12}{:<12}{:<12}".format(
        "Length",
        "Samples",
        "Benign",
        "DDoS",
        "FPR"
    )
)

for length in sorted(
    np.unique(
        live_lengths[live_mask]
    )
):

    mask = (
        live_lengths[live_mask]
        == length
    )

    probs = live_prob[mask]

    preds = (
        probs >= THRESHOLD
    ).astype(int)

    samples = len(probs)

    fp = np.sum(preds == 1)

    fpr = (
        fp / samples
        if samples > 0
        else 0
    )

    print(
        "{:<8}{:<10}{:<12}{:<12}{:<12.2f}%".format(
            int(length),
            samples,
            samples - fp,
            fp,
            fpr * 100
        )
    )


# ============================================================
# DOS2019 TEST
# ============================================================

print("\n" + "=" * 78)
print("DOS2019 TEST — 1-2 PACKET FLOWS")
print("=" * 78)

X_dos, Y_dos = load_hdf5(
    DOS2019_TEST
)

dos_lengths = get_flow_lengths(
    X_dos
)

dos_mask = dos_lengths <= 2

X_dos_short = X_dos[
    dos_mask
]

Y_dos_short = Y_dos[
    dos_mask
]

print(
    "DOS2019 short flows:",
    len(X_dos_short)
)

print(
    "Benign:",
    np.sum(Y_dos_short == 0)
)

print(
    "DDoS:",
    np.sum(Y_dos_short == 1)
)


# ============================================================
# DOS FEATURES
# ============================================================

X_dos_features = extract_features(
    X_dos_short
)

dos_prob = model.predict_proba(
    X_dos_features
)[:, 1]


# ============================================================
# DOS RESULTS
# ============================================================

dos_pred = print_metrics(
    "DOS2019 TEST — 1-2 PACKET FLOWS",
    Y_dos_short,
    dos_prob
)


# ============================================================
# COMBINED REALISTIC TEST
# ============================================================

print("\n" + "=" * 78)
print("COMBINED UNSEEN/TEST EVALUATION")
print("=" * 78)

X_combined = np.concatenate([
    X_live_short,
    X_dos_short
])

Y_combined = np.concatenate([
    y_live,
    Y_dos_short
])

combined_features = extract_features(
    X_combined
)

combined_prob = model.predict_proba(
    combined_features
)[:, 1]

print_metrics(
    "REAL BENIGN + DOS2019 SHORT FLOWS",
    Y_combined,
    combined_prob
)


# ============================================================
# TOP REAL BENIGN FALSE POSITIVES
# ============================================================

print("\n" + "=" * 78)
print("MOST DDoS-LIKE UNSEEN REAL BENIGN FLOWS")
print("=" * 78)

indices = np.argsort(
    live_prob
)[::-1]

for rank, idx in enumerate(
    indices[:20],
    start=1
):

    print(
        "{:02d}. Probability: {:.6f} | Length: {} | Index: {}".format(
            rank,
            live_prob[idx],
            int(live_lengths[live_mask][idx]),
            idx
        )
    )


print("\n" + "=" * 78)
print("EVALUATION COMPLETED")
print("=" * 78)