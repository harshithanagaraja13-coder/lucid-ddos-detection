import os
import pickle
import numpy as np
import h5py

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ============================================================
# PATHS
# ============================================================

MODEL_PATH = r".\output\medium_flow_detector.pkl"

DOS2019_TEST = (
    r".\sample-dataset\preprocessed"
    r"\10t-10n-DOS2019-dataset-test.hdf5"
)

LIVE_TEST = r".\live_benign_test.npz"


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

N_FEATURES = len(FEATURE_NAMES)


# ============================================================
# PRINT HEADER
# ============================================================

print("=" * 78)
print("LUCID 3–4 PACKET FLOW DETECTOR")
print("UNSEEN DATA EVALUATION")
print("=" * 78)


# ============================================================
# CHECK FILES
# ============================================================

if not os.path.exists(MODEL_PATH):

    print("\nERROR: Model file not found:")
    print(MODEL_PATH)
    raise SystemExit


if not os.path.exists(DOS2019_TEST):

    print("\nERROR: DOS2019 test dataset not found:")
    print(DOS2019_TEST)
    raise SystemExit


if not os.path.exists(LIVE_TEST):

    print("\nERROR: Live benign test dataset not found:")
    print(LIVE_TEST)
    raise SystemExit


# ============================================================
# FLOW LENGTH
# ============================================================

def get_flow_length(X):

    return np.count_nonzero(
        np.sum(X, axis=2),
        axis=1
    )


# ============================================================
# FEATURE EXTRACTION
#
# MUST PRODUCE 88 FEATURES
#
# 8 x 11 = 88
#
# P1       = 11
# P2       = 11
# P3       = 11
# LAST     = 11
# MEAN     = 11
# STD      = 11
# DIFF12   = 11
# DIFF23   = 11
# ============================================================

def extract_features(X):

    all_features = []

    for sample in X:

        # ----------------------------------------------------
        # Determine actual flow length
        # ----------------------------------------------------

        row_activity = np.sum(
            np.abs(sample),
            axis=1
        )

        active_rows = np.where(
            row_activity > 0
        )[0]

        if len(active_rows) == 0:

            rows = sample[:1]

        else:

            rows = sample[
                :len(active_rows)
            ]

        # ----------------------------------------------------
        # Safety
        # ----------------------------------------------------

        if len(rows) < 3:

            # This function is only used for 3–4 packet flows.
            # Still keep safe behavior.
            padded = np.zeros(
                (3, N_FEATURES),
                dtype=np.float32
            )

            padded[:len(rows)] = rows

            rows = padded

        # ----------------------------------------------------
        # First 3 packets
        # ----------------------------------------------------

        p1 = rows[0]
        p2 = rows[1]
        p3 = rows[2]

        # ----------------------------------------------------
        # Last real packet
        # ----------------------------------------------------

        last = rows[-1]

        # ----------------------------------------------------
        # 8 groups × 11 features = 88
        # ----------------------------------------------------

        feature_vector = np.concatenate(
            [
                p1,
                p2,
                p3,
                last,
                np.mean(
                    rows,
                    axis=0
                ),
                np.std(
                    rows,
                    axis=0
                ),
                p2 - p1,
                p3 - p2
            ]
        )

        # ----------------------------------------------------
        # Verify feature count
        # ----------------------------------------------------

        if len(feature_vector) != 88:

            raise RuntimeError(
                "Feature extraction produced "
                f"{len(feature_vector)} features. "
                "Expected 88."
            )

        all_features.append(
            feature_vector
        )

    return np.asarray(
        all_features,
        dtype=np.float32
    )


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading medium-flow detector...")

with open(
    MODEL_PATH,
    "rb"
) as f:

    saved_object = pickle.load(f)


print(
    "Saved object type:",
    type(saved_object).__name__
)


# ============================================================
# EXTRACT CLASSIFIER FROM SAVED OBJECT
# ============================================================

detector = None
stored_threshold = 0.5
stored_features = None


if isinstance(
    saved_object,
    dict
):

    print(
        "Model is stored as a dictionary."
    )

    print(
        "Dictionary keys:",
        list(saved_object.keys())
    )

    # --------------------------------------------------------
    # Get threshold if present
    # --------------------------------------------------------

    for key in [
        "threshold",
        "decision_threshold"
    ]:

        if key in saved_object:

            try:

                stored_threshold = float(
                    saved_object[key]
                )

            except Exception:

                pass

            break

    # --------------------------------------------------------
    # Get feature names if present
    # --------------------------------------------------------

    for key in [
        "feature_names",
        "features",
        "feature_columns"
    ]:

        if key in saved_object:

            stored_features = (
                saved_object[key]
            )

            break

    # --------------------------------------------------------
    # Find classifier
    # --------------------------------------------------------

    preferred_keys = [
        "model",
        "classifier",
        "rf",
        "random_forest",
        "detector"
    ]

    for key in preferred_keys:

        if key in saved_object:

            candidate = saved_object[key]

            if hasattr(
                candidate,
                "predict_proba"
            ):

                detector = candidate

                print(
                    "Classifier found under key:",
                    key
                )

                break

    # --------------------------------------------------------
    # Automatic fallback
    # --------------------------------------------------------

    if detector is None:

        for key, value in saved_object.items():

            if hasattr(
                value,
                "predict_proba"
            ):

                detector = value

                print(
                    "Classifier automatically found "
                    "under key:",
                    key
                )

                break

else:

    # --------------------------------------------------------
    # Direct classifier
    # --------------------------------------------------------

    if hasattr(
        saved_object,
        "predict_proba"
    ):

        detector = saved_object


# ============================================================
# VERIFY CLASSIFIER
# ============================================================

if detector is None:

    print(
        "\nERROR: Could not find a classifier "
        "with predict_proba()."
    )

    print(
        "Saved object:",
        repr(saved_object)
    )

    raise SystemExit


print(
    "Classifier type:",
    type(detector).__name__
)

print(
    "Stored threshold:",
    stored_threshold
)


# ============================================================
# CHECK MODEL FEATURE COUNT
# ============================================================

if hasattr(
    detector,
    "n_features_in_"
):

    print(
        "Model expects features:",
        detector.n_features_in_
    )

    if detector.n_features_in_ != 88:

        print(
            "\nWARNING:"
        )

        print(
            "Detector expects",
            detector.n_features_in_,
            "features."
        )

        print(
            "This evaluation code produces 88 features."
        )


if stored_features is not None:

    try:

        print(
            "Stored feature count:",
            len(stored_features)
        )

    except Exception:

        pass


print("Model loaded.")


# ============================================================
# LOAD DOS2019 TEST
# ============================================================

print("\nLoading DOS2019 test dataset...")

with h5py.File(
    DOS2019_TEST,
    "r"
) as f:

    X_dos = np.asarray(
        f["set_x"][:],
        dtype=np.float32
    )

    y_dos = np.asarray(
        f["set_y"][:],
        dtype=np.int32
    )


print(
    "DOS2019:",
    X_dos.shape
)

print(
    "Labels:",
    np.unique(
        y_dos,
        return_counts=True
    )
)


# ============================================================
# LOAD REAL BENIGN
# ============================================================

print("\nLoading held-out real benign traffic...")

live_data = np.load(
    LIVE_TEST,
    allow_pickle=True
)

X_live = np.asarray(
    live_data["X"],
    dtype=np.float32
)

print(
    "Live benign:",
    X_live.shape
)


# ============================================================
# FLOW LENGTHS
# ============================================================

L_dos = get_flow_length(
    X_dos
)

L_live = get_flow_length(
    X_live
)


# ============================================================
# SELECT 3–4 PACKET FLOWS
# ============================================================

dos_medium_mask = (
    (L_dos >= 3) &
    (L_dos <= 4)
)

live_medium_mask = (
    (L_live >= 3) &
    (L_live <= 4)
)


X_dos_medium = X_dos[
    dos_medium_mask
]

y_dos_medium = y_dos[
    dos_medium_mask
]

X_live_medium = X_live[
    live_medium_mask
]


print("\n" + "=" * 78)
print("FLOW SELECTION")
print("=" * 78)

print(
    "DOS2019 3–4 packet flows:",
    len(X_dos_medium)
)

print(
    "DOS2019 benign:",
    int(np.sum(y_dos_medium == 0))
)

print(
    "DOS2019 DDoS:",
    int(np.sum(y_dos_medium == 1))
)

print(
    "Real benign 3–4 packet flows:",
    len(X_live_medium)
)

print(
    "Real benign 3 packets:",
    int(np.sum(L_live == 3))
)

print(
    "Real benign 4 packets:",
    int(np.sum(L_live == 4))
)


# ============================================================
# METRICS FUNCTION
# ============================================================

def calculate_metrics(
    y_true,
    y_pred
):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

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


def print_metrics(
    title,
    y_true,
    y_pred
):

    result = calculate_metrics(
        y_true,
        y_pred
    )

    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)

    print(
        f"Accuracy  : "
        f"{result['accuracy'] * 100:.2f}%"
    )

    print(
        f"Precision : "
        f"{result['precision'] * 100:.2f}%"
    )

    print(
        f"Recall    : "
        f"{result['recall'] * 100:.2f}%"
    )

    print(
        f"F1 Score  : "
        f"{result['f1'] * 100:.2f}%"
    )

    print(
        f"FPR       : "
        f"{result['fpr'] * 100:.2f}%"
    )

    print(
        f"TNR       : "
        f"{result['tnr'] * 100:.2f}%"
    )

    print(
        f"FNR       : "
        f"{result['fnr'] * 100:.2f}%"
    )

    print("\nConfusion Matrix:")

    print(
        "TN:",
        result["tn"]
    )

    print(
        "FP:",
        result["fp"]
    )

    print(
        "FN:",
        result["fn"]
    )

    print(
        "TP:",
        result["tp"]
    )

    return result


# ============================================================
# REAL BENIGN EVALUATION
# ============================================================

live_prob = None
live_pred = None


if len(X_live_medium) > 0:

    print("\n" + "=" * 78)
    print("REAL BENIGN — 3–4 PACKET FLOWS")
    print("=" * 78)

    live_features = extract_features(
        X_live_medium
    )

    print(
        "Feature matrix:",
        live_features.shape
    )

    live_prob = detector.predict_proba(
        live_features
    )[:, 1]

    live_pred = (
        live_prob >= stored_threshold
    ).astype(int)

    y_live = np.zeros(
        len(live_pred),
        dtype=np.int32
    )

    live_metrics = print_metrics(
        "REAL BENIGN — MEDIUM FLOW DETECTOR",
        y_live,
        live_pred
    )

    print("\nProbability distribution:")

    print(
        f"Min probability : "
        f"{live_prob.min():.6f}"
    )

    print(
        f"Max probability : "
        f"{live_prob.max():.6f}"
    )

    print(
        f"Mean probability: "
        f"{live_prob.mean():.6f}"
    )

    print(
        f"Median          : "
        f"{np.median(live_prob):.6f}"
    )

    print(
        "Predicted benign:",
        int(np.sum(live_pred == 0))
    )

    print(
        "Predicted DDoS:",
        int(np.sum(live_pred == 1))
    )


# ============================================================
# DOS2019 EVALUATION
# ============================================================

print("\n" + "=" * 78)
print("DOS2019 TEST — 3–4 PACKET FLOWS")
print("=" * 78)

dos_features = extract_features(
    X_dos_medium
)

print(
    "Feature matrix:",
    dos_features.shape
)

dos_prob = detector.predict_proba(
    dos_features
)[:, 1]

dos_pred = (
    dos_prob >= stored_threshold
).astype(int)


dos_metrics = print_metrics(
    "DOS2019 — MEDIUM FLOW DETECTOR",
    y_dos_medium,
    dos_pred
)


# ============================================================
# DOS2019 PROBABILITIES
# ============================================================

print("\nDOS2019 probability distribution:")

print(
    f"Min probability : "
    f"{dos_prob.min():.6f}"
)

print(
    f"Max probability : "
    f"{dos_prob.max():.6f}"
)

print(
    f"Mean probability: "
    f"{dos_prob.mean():.6f}"
)


# ============================================================
# COMBINED EVALUATION
# ============================================================

combined_metrics = None


if len(X_live_medium) > 0:

    print("\n" + "=" * 78)
    print("COMBINED UNSEEN / TEST EVALUATION")
    print("=" * 78)

    combined_y = np.concatenate(
        [
            np.zeros(
                len(X_live_medium),
                dtype=np.int32
            ),
            y_dos_medium
        ]
    )

    combined_prob = np.concatenate(
        [
            live_prob,
            dos_prob
        ]
    )

    combined_pred = (
        combined_prob >= stored_threshold
    ).astype(int)

    combined_metrics = print_metrics(
        "REAL BENIGN + DOS2019 — MEDIUM FLOWS",
        combined_y,
        combined_pred
    )


# ============================================================
# RESULTS BY FLOW LENGTH
# ============================================================

print("\n" + "=" * 78)
print("DOS2019 RESULTS BY FLOW LENGTH")
print("=" * 78)

print(
    "Length   Samples   Benign   DDoS   FPR"
)

print("-" * 78)


for length in [3, 4]:

    mask = (
        L_dos == length
    )

    if np.sum(mask) == 0:
        continue

    X_len = X_dos[
        mask
    ]

    y_len = y_dos[
        mask
    ]

    features_len = extract_features(
        X_len
    )

    prob_len = detector.predict_proba(
        features_len
    )[:, 1]

    pred_len = (
        prob_len >= stored_threshold
    ).astype(int)

    cm = confusion_matrix(
        y_len,
        pred_len,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    fpr = (
        fp / (fp + tn) * 100
        if (fp + tn) > 0
        else 0
    )

    print(
        f"{length:<9}"
        f"{len(y_len):<10}"
        f"{int(np.sum(y_len == 0)):<9}"
        f"{int(np.sum(y_len == 1)):<7}"
        f"{fpr:.2f}%"
    )


# ============================================================
# REAL BENIGN BY FLOW LENGTH
# ============================================================

print("\n" + "=" * 78)
print("REAL BENIGN RESULTS BY FLOW LENGTH")
print("=" * 78)

print(
    "Length   Samples   FP   FPR   Mean Prob"
)

print("-" * 78)


for length in [3, 4]:

    mask = (
        L_live == length
    )

    if np.sum(mask) == 0:
        continue

    X_len = X_live[
        mask
    ]

    features_len = extract_features(
        X_len
    )

    prob_len = detector.predict_proba(
        features_len
    )[:, 1]

    pred_len = (
        prob_len >= stored_threshold
    ).astype(int)

    fp = int(
        np.sum(pred_len == 1)
    )

    fpr = (
        fp / len(pred_len) * 100
    )

    print(
        f"{length:<9}"
        f"{len(pred_len):<10}"
        f"{fp:<5}"
        f"{fpr:<7.2f}"
        f"{prob_len.mean():.6f}"
    )


# ============================================================
# MOST DDOS-LIKE LIVE BENIGN
# ============================================================

if (
    live_prob is not None and
    len(live_prob) > 0
):

    print("\n" + "=" * 78)
    print("MOST DDoS-LIKE REAL BENIGN FLOWS")
    print("=" * 78)

    order = np.argsort(
        live_prob
    )[::-1]

    live_lengths = L_live[
        live_medium_mask
    ]

    for rank, idx in enumerate(
        order[:20],
        start=1
    ):

        print(
            f"{rank:02d}. "
            f"Probability: "
            f"{live_prob[idx]:.6f} | "
            f"Length: "
            f"{live_lengths[idx]} | "
            f"Index: {idx}"
        )


# ============================================================
# COMPARISON WITH ORIGINAL LUCID SHORT/MEDIUM PROBLEM
# ============================================================

print("\n" + "=" * 78)
print("INTERPRETATION")
print("=" * 78)

if live_metrics is not None:

    print(
        f"Real benign FPR: "
        f"{live_metrics['fpr'] * 100:.2f}%"
    )

print(
    f"DOS2019 DDoS recall: "
    f"{dos_metrics['recall'] * 100:.2f}%"
)

print(
    f"DOS2019 FPR: "
    f"{dos_metrics['fpr'] * 100:.2f}%"
)

if combined_metrics is not None:

    print(
        f"Combined FPR: "
        f"{combined_metrics['fpr'] * 100:.2f}%"
    )

    print(
        f"Combined F1: "
        f"{combined_metrics['f1'] * 100:.2f}%"
    )


# ============================================================
# SAVE RESULTS
# ============================================================

results = {
    "dos_probability": dos_prob,
    "dos_prediction": dos_pred,
    "dos_labels": y_dos_medium
}

if live_prob is not None:

    results[
        "live_probability"
    ] = live_prob

    results[
        "live_prediction"
    ] = live_pred


np.savez(
    "medium_flow_evaluation_results.npz",
    **results
)


print("\n" + "=" * 78)
print("RESULTS SAVED")
print("=" * 78)

print(
    "File: medium_flow_evaluation_results.npz"
)


# ============================================================
# COMPLETED
# ============================================================

print("\n" + "=" * 78)
print("MEDIUM-FLOW EVALUATION COMPLETED")
print("=" * 78)