
import os
import pickle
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
# CONFIGURATION
# ============================================================

SHORT_MODEL = r".\output\short_flow_detector.pkl"
MEDIUM_MODEL = r".\output\medium_flow_detector.pkl"
LUCID_MODEL = r".\output\10t-10n-DOS2019-LUCID.h5"

DOS2019_TEST = (
    r".\sample-dataset\preprocessed"
    r"\10t-10n-DOS2019-dataset-test.hdf5"
)

LIVE_BENIGN = r".\live_benign_test.npz"

THRESHOLD = 0.5


# ============================================================
# FEATURE NAMES
# ============================================================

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
# FLOW LENGTH
# ============================================================

def get_flow_length(X):
    """
    Determine the number of real packets in each padded flow.
    """

    return np.count_nonzero(
        np.sum(np.abs(X), axis=2),
        axis=1
    )


# ============================================================
# SHORT-FLOW FEATURE EXTRACTION
# ============================================================

def extract_short_features(X):
    """
    Extract EXACTLY the 66 features used by
    train_short_flow_detector.py.

    6 groups x 11 features = 66

    Groups:
        P1
        P2
        PLAST
        MEAN
        STD
        DIFF
    """

    features = []
    names = []

    # --------------------------------------------------------
    # P1
    # --------------------------------------------------------

    for j, fname in enumerate(FEATURE_NAMES):

        features.append(X[:, 0, j])
        names.append("P1_" + fname)

    # --------------------------------------------------------
    # P2
    # --------------------------------------------------------

    for j, fname in enumerate(FEATURE_NAMES):

        features.append(X[:, 1, j])
        names.append("P2_" + fname)

    # --------------------------------------------------------
    # LAST
    #
    # For 1-2 packet flows, the training representation
    # uses the last real packet.
    #
    # Since the input is padded to 10 packets, determine
    # the actual last packet for every sample.
    # --------------------------------------------------------

    lengths = get_flow_length(X)

    last_indices = np.clip(lengths - 1, 0, X.shape[1] - 1)

    last_x = np.zeros(
        (X.shape[0], X.shape[2]),
        dtype=X.dtype
    )

    for i, idx in enumerate(last_indices):

        last_x[i] = X[i, idx]

    for j, fname in enumerate(FEATURE_NAMES):

        features.append(last_x[:, j])
        names.append("PLAST_" + fname)

    # --------------------------------------------------------
    # MEAN
    # --------------------------------------------------------

    mean_x = np.mean(
        X[:, :2, :],
        axis=1
    )

    for j, fname in enumerate(FEATURE_NAMES):

        features.append(mean_x[:, j])
        names.append("MEAN_" + fname)

    # --------------------------------------------------------
    # STD
    # --------------------------------------------------------

    std_x = np.std(
        X[:, :2, :],
        axis=1
    )

    for j, fname in enumerate(FEATURE_NAMES):

        features.append(std_x[:, j])
        names.append("STD_" + fname)

    # --------------------------------------------------------
    # DIFFERENCE P1 -> P2
    # --------------------------------------------------------

    diff = X[:, 1, :] - X[:, 0, :]

    for j, fname in enumerate(FEATURE_NAMES):

        features.append(diff[:, j])
        names.append("DIFF_" + fname)

    result = np.column_stack(features)

    return result, names


# ============================================================
# MEDIUM-FLOW FEATURE EXTRACTION
# ============================================================

def extract_medium_features(X):
    """
    Extract EXACTLY the 88 features used by
    train_medium_flow_detector.py.

    8 groups x 11 features = 88

    Groups:
        P1
        P2
        P3
        PLAST
        MEAN
        STD
        DIFF12
        DIFF23
    """

    features = []
    names = []

    # --------------------------------------------------------
    # P1, P2, P3, LAST
    # --------------------------------------------------------

    positions = [
        ("P1", 0),
        ("P2", 1),
        ("P3", 2),
        ("PLAST", 3)
    ]

    for prefix, idx in positions:

        for j, fname in enumerate(FEATURE_NAMES):

            features.append(X[:, idx, j])
            names.append(prefix + "_" + fname)

    # --------------------------------------------------------
    # MEAN
    # --------------------------------------------------------

    mean_x = np.mean(
        X[:, :4, :],
        axis=1
    )

    for j, fname in enumerate(FEATURE_NAMES):

        features.append(mean_x[:, j])
        names.append("MEAN_" + fname)

    # --------------------------------------------------------
    # STD
    # --------------------------------------------------------

    std_x = np.std(
        X[:, :4, :],
        axis=1
    )

    for j, fname in enumerate(FEATURE_NAMES):

        features.append(std_x[:, j])
        names.append("STD_" + fname)

    # --------------------------------------------------------
    # DIFF P1 -> P2
    # --------------------------------------------------------

    diff12 = X[:, 1, :] - X[:, 0, :]

    for j, fname in enumerate(FEATURE_NAMES):

        features.append(diff12[:, j])
        names.append("DIFF12_" + fname)

    # --------------------------------------------------------
    # DIFF P2 -> P3
    # --------------------------------------------------------

    diff23 = X[:, 2, :] - X[:, 1, :]

    for j, fname in enumerate(FEATURE_NAMES):

        features.append(diff23[:, j])
        names.append("DIFF23_" + fname)

    result = np.column_stack(features)

    return result, names


# ============================================================
# MODEL LOADING
# ============================================================

print("=" * 80)
print("FINAL 3-STAGE HYBRID LUCID EVALUATION")
print("=" * 80)

print("\nArchitecture:")
print("  1-2 packets -> Short-flow Random Forest (66 features)")
print("  3-4 packets -> Medium-flow Random Forest (88 features)")
print("  5+ packets  -> Original LUCID CNN")


# ============================================================
# LOAD SHORT MODEL
# ============================================================

print("\nLoading short-flow detector...")

with open(SHORT_MODEL, "rb") as f:

    short_obj = pickle.load(f)


if isinstance(short_obj, dict):

    short_model = short_obj["model"]

    short_threshold = short_obj.get(
        "threshold",
        THRESHOLD
    )

    stored_short_features = short_obj.get(
        "feature_count",
        None
    )

else:

    short_model = short_obj
    short_threshold = THRESHOLD
    stored_short_features = None


print("Short detector loaded.")
print("Threshold:", short_threshold)

print(
    "Classifier expects:",
    short_model.n_features_in_,
    "features"
)

if stored_short_features is not None:

    print(
        "Stored feature count:",
        stored_short_features
    )

if short_model.n_features_in_ != 66:

    raise RuntimeError(
        "Short model must expect 66 features, "
        "but expects {}".format(
            short_model.n_features_in_
        )
    )


# ============================================================
# LOAD MEDIUM MODEL
# ============================================================

print("\nLoading medium-flow detector...")

with open(MEDIUM_MODEL, "rb") as f:

    medium_obj = pickle.load(f)


if isinstance(medium_obj, dict):

    medium_model = medium_obj["model"]

    medium_threshold = medium_obj.get(
        "threshold",
        THRESHOLD
    )

    stored_medium_features = medium_obj.get(
        "feature_count",
        None
    )

else:

    medium_model = medium_obj
    medium_threshold = THRESHOLD
    stored_medium_features = None


print("Medium detector loaded.")
print("Threshold:", medium_threshold)

print(
    "Classifier expects:",
    medium_model.n_features_in_,
    "features"
)

if stored_medium_features is not None:

    print(
        "Stored feature count:",
        stored_medium_features
    )

if medium_model.n_features_in_ != 88:

    raise RuntimeError(
        "Medium model must expect 88 features, "
        "but expects {}".format(
            medium_model.n_features_in_
        )
    )


# ============================================================
# LOAD LUCID CNN
# ============================================================

print("\nLoading original LUCID CNN...")

lucid_model = load_model(
    LUCID_MODEL,
    compile=False
)

print("LUCID model loaded.")
print("Input:", lucid_model.input_shape)
print("Output:", lucid_model.output_shape)


# ============================================================
# LOAD DOS2019 TEST
# ============================================================

print("\nLoading DOS2019 test dataset...")

with h5py.File(DOS2019_TEST, "r") as f:

    X_dos = np.array(
        f["set_x"][:]
    )

    y_dos = np.array(
        f["set_y"][:]
    )


print("DOS2019:", X_dos.shape)

print(
    "Labels:",
    np.unique(
        y_dos,
        return_counts=True
    )
)


# ============================================================
# LOAD HELD-OUT REAL BENIGN
# ============================================================

print("\nLoading held-out real benign traffic...")

live = np.load(
    LIVE_BENIGN,
    allow_pickle=True
)

X_live = live["X"]

print(
    "Real benign:",
    X_live.shape
)


# ============================================================
# COMBINE
# ============================================================

X = np.concatenate(
    [
        X_live,
        X_dos
    ],
    axis=0
)

y = np.concatenate(
    [
        np.zeros(
            len(X_live),
            dtype=int
        ),
        y_dos.astype(int)
    ]
)


print("\nCombined evaluation dataset:")

print(
    "Samples:",
    X.shape
)

print(
    "Labels:",
    np.unique(
        y,
        return_counts=True
    )
)


# ============================================================
# FLOW LENGTHS
# ============================================================

lengths = get_flow_length(X)

print("\nFlow length distribution:")

for length in sorted(
    np.unique(lengths)
):

    print(
        "Length {:2d}: {:4d}".format(
            int(length),
            int(
                np.sum(
                    lengths == length
                )
            )
        )
    )


# ============================================================
# FINAL HYBRID PREDICTION
# ============================================================

print("\n" + "=" * 80)
print("RUNNING FINAL HYBRID")
print("=" * 80)

pred = np.zeros(
    len(X),
    dtype=int
)

prob = np.zeros(
    len(X),
    dtype=float
)


# ============================================================
# STAGE 1 — 1-2 PACKETS
# ============================================================

short_mask = lengths <= 2

print(
    "\nShort-flow samples (1-2):",
    int(
        np.sum(short_mask)
    )
)


if np.any(short_mask):

    X_short = X[short_mask]

    short_features, short_names = (
        extract_short_features(
            X_short
        )
    )

    print(
        "Short feature matrix:",
        short_features.shape
    )

    if short_features.shape[1] != 66:

        raise RuntimeError(
            "SHORT FEATURE MISMATCH: "
            "expected 66, got {}".format(
                short_features.shape[1]
            )
        )

    short_prob = (
        short_model.predict_proba(
            short_features
        )[:, 1]
    )

    short_pred = (
        short_prob >= short_threshold
    ).astype(int)

    pred[short_mask] = short_pred
    prob[short_mask] = short_prob


# ============================================================
# STAGE 2 — 3-4 PACKETS
# ============================================================

medium_mask = (
    (lengths >= 3) &
    (lengths <= 4)
)

print(
    "Medium-flow samples (3-4):",
    int(
        np.sum(medium_mask)
    )
)


if np.any(medium_mask):

    X_medium = X[medium_mask]

    medium_features, medium_names = (
        extract_medium_features(
            X_medium
        )
    )

    print(
        "Medium feature matrix:",
        medium_features.shape
    )

    if medium_features.shape[1] != 88:

        raise RuntimeError(
            "MEDIUM FEATURE MISMATCH: "
            "expected 88, got {}".format(
                medium_features.shape[1]
            )
        )

    medium_prob = (
        medium_model.predict_proba(
            medium_features
        )[:, 1]
    )

    medium_pred = (
        medium_prob >= medium_threshold
    ).astype(int)

    pred[medium_mask] = medium_pred
    prob[medium_mask] = medium_prob


# ============================================================
# STAGE 3 — 5+ PACKETS
# ============================================================

long_mask = lengths >= 5

print(
    "Long-flow samples (5+):",
    int(
        np.sum(long_mask)
    )
)


if np.any(long_mask):

    X_long = X[long_mask]

    X_long_cnn = X_long.reshape(
        X_long.shape[0],
        X_long.shape[1],
        X_long.shape[2],
        1
    )

    lucid_prob = lucid_model.predict(
        X_long_cnn,
        verbose=0
    ).reshape(-1)

    lucid_pred = (
        lucid_prob >= THRESHOLD
    ).astype(int)

    pred[long_mask] = lucid_pred
    prob[long_mask] = lucid_prob


# ============================================================
# METRICS
# ============================================================

def print_metrics(
    title,
    y_true,
    y_pred
):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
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

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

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
# OVERALL
# ============================================================

overall = print_metrics(
    "FINAL 3-STAGE HYBRID - COMBINED",
    y,
    pred
)


# ============================================================
# REAL BENIGN
# ============================================================

live_pred = pred[
    :len(X_live)
]

live_metrics = print_metrics(
    "FINAL HYBRID - HELD-OUT REAL BENIGN",
    np.zeros(
        len(X_live),
        dtype=int
    ),
    live_pred
)


# ============================================================
# DOS2019
# ============================================================

dos_pred = pred[
    len(X_live):
]

dos_metrics = print_metrics(
    "FINAL HYBRID - DOS2019 TEST",
    y_dos,
    dos_pred
)


# ============================================================
# RESULTS BY FLOW LENGTH
# ============================================================

print("\n" + "=" * 80)
print("FINAL HYBRID RESULTS BY FLOW LENGTH")
print("=" * 80)

print(
    "{:<8}{:<10}{:<10}{:<10}{:<10}".format(
        "Length",
        "Samples",
        "Benign",
        "DDoS",
        "FPR"
    )
)

print("-" * 60)

for length in sorted(
    np.unique(lengths)
):

    mask = lengths == length

    yt = y[mask]
    yp = pred[mask]

    tn, fp, fn, tp = (
        confusion_matrix(
            yt,
            yp,
            labels=[0, 1]
        ).ravel()
    )

    fpr = (
        fp / (fp + tn) * 100
        if (fp + tn) > 0
        else 0
    )

    benign = np.sum(
        yt == 0
    )

    ddos = np.sum(
        yt == 1
    )

    print(
        "{:<8}{:<10}{:<10}{:<10}{:<10.2f}".format(
            int(length),
            int(np.sum(mask)),
            int(benign),
            int(ddos),
            fpr
        )
    )


# ============================================================
# STAGE PERFORMANCE
# ============================================================

print("\n" + "=" * 80)
print("STAGE PERFORMANCE")
print("=" * 80)


# ------------------------------------------------------------
# SHORT
# ------------------------------------------------------------

if np.any(short_mask):

    short_metrics = print_metrics(
        "STAGE 1 - SHORT FLOW RF",
        y[short_mask],
        pred[short_mask]
    )


# ------------------------------------------------------------
# MEDIUM
# ------------------------------------------------------------

if np.any(medium_mask):

    medium_metrics = print_metrics(
        "STAGE 2 - MEDIUM FLOW RF",
        y[medium_mask],
        pred[medium_mask]
    )


# ------------------------------------------------------------
# LONG
# ------------------------------------------------------------

if np.any(long_mask):

    long_metrics = print_metrics(
        "STAGE 3 - LUCID CNN",
        y[long_mask],
        pred[long_mask]
    )


# ============================================================
# ROUTING SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("ROUTING SUMMARY")
print("=" * 80)

print(
    "1-2 packet flows -> Short RF   :",
    int(np.sum(short_mask))
)

print(
    "3-4 packet flows -> Medium RF  :",
    int(np.sum(medium_mask))
)

print(
    "5+ packet flows  -> LUCID CNN  :",
    int(np.sum(long_mask))
)


# ============================================================
# SAVE RESULTS
# ============================================================

np.savez(
    "final_hybrid_results.npz",
    predictions=pred,
    probabilities=prob,
    labels=y,
    flow_lengths=lengths
)


print("\n" + "=" * 80)
print("RESULTS SAVED")
print("=" * 80)

print(
    "File: final_hybrid_results.npz"
)

print("\n" + "=" * 80)
print("FINAL 3-STAGE HYBRID EVALUATION COMPLETED")
print("=" * 80)

