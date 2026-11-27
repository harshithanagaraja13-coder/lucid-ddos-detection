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

from tensorflow.keras.models import load_model


# ============================================================
# CONFIGURATION
# ============================================================

SHORT_MODEL = r".\output\short_flow_detector.pkl"
MEDIUM_MODEL = r".\output\medium_flow_detector.pkl"
TEN_MODEL = r".\output\10packet_detector.pkl"

LUCID_MODEL = r".\output\10t-10n-DOS2019-LUCID.h5"

DOS2019_TEST = (
    r".\sample-dataset\preprocessed"
    r"\10t-10n-DOS2019-dataset-test.hdf5"
)

# CORRECT FILE
LIVE_BENIGN = r".\live_benign_test.npz"

CNN_THRESHOLD = 0.5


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

    return np.count_nonzero(
        np.sum(
            np.abs(X),
            axis=2
        ),
        axis=1
    )


# ============================================================
# SHORT-FLOW FEATURES
# 1-2 PACKETS
# 66 FEATURES
# ============================================================

def extract_short_features(X):

    if X.shape[1] < 2:

        raise ValueError(
            "Expected at least 2 packet positions."
        )

    features = []
    names = []

    # --------------------------------------------------------
    # P1
    # --------------------------------------------------------

    for j, name in enumerate(FEATURE_NAMES):

        features.append(
            X[:, 0, j]
        )

        names.append(
            "P1_" + name
        )

    # --------------------------------------------------------
    # P2
    # --------------------------------------------------------

    for j, name in enumerate(FEATURE_NAMES):

        features.append(
            X[:, 1, j]
        )

        names.append(
            "P2_" + name
        )

    # --------------------------------------------------------
    # LAST
    # For 1-2 packet detector the last packet is P2
    # --------------------------------------------------------

    for j, name in enumerate(FEATURE_NAMES):

        features.append(
            X[:, 1, j]
        )

        names.append(
            "PLAST_" + name
        )

    # --------------------------------------------------------
    # MEAN
    # --------------------------------------------------------

    mean_x = np.mean(
        X[:, :2, :],
        axis=1
    )

    for j, name in enumerate(FEATURE_NAMES):

        features.append(
            mean_x[:, j]
        )

        names.append(
            "MEAN_" + name
        )

    # --------------------------------------------------------
    # STD
    # --------------------------------------------------------

    std_x = np.std(
        X[:, :2, :],
        axis=1
    )

    for j, name in enumerate(FEATURE_NAMES):

        features.append(
            std_x[:, j]
        )

        names.append(
            "STD_" + name
        )

    # --------------------------------------------------------
    # P1 -> P2 DIFFERENCE
    # --------------------------------------------------------

    diff = (
        X[:, 1, :] -
        X[:, 0, :]
    )

    for j, name in enumerate(FEATURE_NAMES):

        features.append(
            diff[:, j]
        )

        names.append(
            "DIFF_" + name
        )

    result = np.column_stack(
        features
    ).astype(
        np.float32
    )

    return result, names


# ============================================================
# MEDIUM-FLOW FEATURES
# 3-4 PACKETS
# 88 FEATURES
# ============================================================

def extract_medium_features(X):

    all_features = []

    for flow in X:

        packets = flow[:4]

        p1 = packets[0]
        p2 = packets[1]
        p3 = packets[2]

        plast = packets[-1]

        features = []

        # ----------------------------------------------------
        # P1
        # P2
        # P3
        # LAST
        # ----------------------------------------------------

        for packet in [
            p1,
            p2,
            p3,
            plast
        ]:

            for value in packet:

                features.append(
                    value
                )

        # ----------------------------------------------------
        # MEAN
        # ----------------------------------------------------

        mean_values = np.mean(
            packets,
            axis=0
        )

        for value in mean_values:

            features.append(
                value
            )

        # ----------------------------------------------------
        # STD
        # ----------------------------------------------------

        std_values = np.std(
            packets,
            axis=0
        )

        for value in std_values:

            features.append(
                value
            )

        # ----------------------------------------------------
        # DIFF 1 -> 2
        # ----------------------------------------------------

        diff12 = (
            p2 -
            p1
        )

        for value in diff12:

            features.append(
                value
            )

        # ----------------------------------------------------
        # DIFF 2 -> 3
        # ----------------------------------------------------

        diff23 = (
            p3 -
            p2
        )

        for value in diff23:

            features.append(
                value
            )

        all_features.append(
            features
        )

    return np.asarray(
        all_features,
        dtype=np.float32
    )


# ============================================================
# 10-PACKET FEATURES
# MUST MATCH train_10packet_detector.py
# 242 FEATURES
#
# 10 * 11 packet features = 110
# MEAN                    = 11
# STD                     = 11
# 9 differences           = 99
# TOTAL                   = 231
#
# The training script uses additional aggregate features.
# We reconstruct the exact 242-dimensional representation
# based on the stored feature names in the model package.
# ============================================================

def extract_10packet_features(X, feature_names):

    all_features = []

    for flow in X:

        packets = flow[:10]

        features = []

        # ----------------------------------------------------
        # Individual packets
        # ----------------------------------------------------

        for packet_index in range(10):

            packet = packets[
                packet_index
            ]

            for value in packet:

                features.append(
                    value
                )

        # ----------------------------------------------------
        # LAST
        # ----------------------------------------------------

        for value in packets[-1]:

            features.append(
                value
            )

        # ----------------------------------------------------
        # MEAN
        # ----------------------------------------------------

        mean_values = np.mean(
            packets,
            axis=0
        )

        for value in mean_values:

            features.append(
                value
            )

        # ----------------------------------------------------
        # STD
        # ----------------------------------------------------

        std_values = np.std(
            packets,
            axis=0
        )

        for value in std_values:

            features.append(
                value
            )

        # ----------------------------------------------------
        # Consecutive differences
        # ----------------------------------------------------

        for i in range(9):

            diff = (
                packets[i + 1] -
                packets[i]
            )

            for value in diff:

                features.append(
                    value
                )

        # ----------------------------------------------------
        # Use stored feature names to select/reconstruct
        # expected representation.
        # ----------------------------------------------------

        # The model package is authoritative.
        # Build a name -> value mapping.

        value_map = {}

        # P1 ... P10
        for packet_index in range(10):

            prefix = "P{}".format(
                packet_index + 1
            )

            for j, name in enumerate(
                FEATURE_NAMES
            ):

                value_map[
                    prefix + "_" + name
                ] = packets[
                    packet_index,
                    j
                ]

        # LAST
        for j, name in enumerate(
            FEATURE_NAMES
        ):

            value_map[
                "PLAST_" + name
            ] = packets[
                -1,
                j
            ]

        # MEAN
        for j, name in enumerate(
            FEATURE_NAMES
        ):

            value_map[
                "MEAN_" + name
            ] = mean_values[j]

        # STD
        for j, name in enumerate(
            FEATURE_NAMES
        ):

            value_map[
                "STD_" + name
            ] = std_values[j]

        # DIFF1_2 etc.
        for i in range(9):

            diff = (
                packets[i + 1] -
                packets[i]
            )

            for j, name in enumerate(
                FEATURE_NAMES
            ):

                value_map[
                    "DIFF{}_{}_{}".format(
                        i + 1,
                        i + 2,
                        name
                    )
                ] = diff[j]

        # ----------------------------------------------------
        # Retrieve exactly the features expected by model
        # ----------------------------------------------------

        row = []

        missing = []

        for name in feature_names:

            if name in value_map:

                row.append(
                    value_map[name]
                )

            else:

                missing.append(
                    name
                )

        if len(missing) > 0:

            raise ValueError(
                "Cannot reconstruct 10-packet features.\n"
                "Missing features:\n{}"
                .format(
                    "\n".join(
                        missing
                    )
                )
            )

        all_features.append(
            row
        )

    result = np.asarray(
        all_features,
        dtype=np.float32
    )

    return result


# ============================================================
# LOAD PICKLE MODEL
# ============================================================

def load_detector(path, name):

    print(
        "\nLoading {} detector..."
        .format(name)
    )

    with open(
        path,
        "rb"
    ) as f:

        obj = pickle.load(f)

    print(
        "{} detector classifier: {}"
        .format(
            name,
            type(
                obj["model"]
            )
        )
    )

    print(
        "{} detector features: {}"
        .format(
            name,
            obj["feature_count"]
        )
    )

    print(
        "{} detector threshold: {}"
        .format(
            name,
            obj["threshold"]
        )
    )

    return obj


# ============================================================
# METRICS
# ============================================================

def print_metrics(
    title,
    y_true,
    y_pred
):

    print(
        "\n" + "=" * 70
    )

    print(
        title
    )

    print(
        "=" * 70
    )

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

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    fpr = (
        fp /
        (fp + tn)
        if (fp + tn) > 0
        else 0
    )

    tnr = (
        tn /
        (tn + fp)
        if (tn + fp) > 0
        else 0
    )

    fnr = (
        fn /
        (fn + tp)
        if (fn + tp) > 0
        else 0
    )

    print(
        "Accuracy  : {:.2f}%"
        .format(
            accuracy * 100
        )
    )

    print(
        "Precision : {:.2f}%"
        .format(
            precision * 100
        )
    )

    print(
        "Recall    : {:.2f}%"
        .format(
            recall * 100
        )
    )

    print(
        "F1 Score  : {:.2f}%"
        .format(
            f1 * 100
        )
    )

    print(
        "FPR       : {:.2f}%"
        .format(
            fpr * 100
        )
    )

    print(
        "TNR       : {:.2f}%"
        .format(
            tnr * 100
        )
    )

    print(
        "FNR       : {:.2f}%"
        .format(
            fnr * 100
        )
    )

    print(
        "\nConfusion Matrix:"
    )

    print(
        "TN:",
        int(tn)
    )

    print(
        "FP:",
        int(fp)
    )

    print(
        "FN:",
        int(fn)
    )

    print(
        "TP:",
        int(tp)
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
# HEADER
# ============================================================

print("=" * 80)
print("FINAL 4-STAGE HYBRID LUCID EVALUATION")
print("=" * 80)

print(
    """
Architecture:

1-2 packets  -> Short-flow Random Forest
3-4 packets  -> Medium-flow Random Forest
5-9 packets  -> Original LUCID CNN
10 packets   -> Dedicated 10-packet Random Forest
"""
)


# ============================================================
# LOAD MODELS
# ============================================================

short_obj = load_detector(
    SHORT_MODEL,
    "Short"
)

medium_obj = load_detector(
    MEDIUM_MODEL,
    "Medium"
)

ten_obj = load_detector(
    TEN_MODEL,
    "10-packet"
)

short_model = short_obj["model"]
short_threshold = short_obj["threshold"]

medium_model = medium_obj["model"]
medium_threshold = medium_obj["threshold"]

ten_model = ten_obj["model"]
ten_threshold = ten_obj["threshold"]

ten_feature_names = ten_obj[
    "feature_names"
]


# ============================================================
# LOAD LUCID
# ============================================================

print(
    "\nLoading LUCID CNN..."
)

lucid_model = load_model(
    LUCID_MODEL,
    compile=False
)

print(
    "LUCID CNN loaded."
)

print(
    "Input:",
    lucid_model.input_shape
)

print(
    "Output:",
    lucid_model.output_shape
)


# ============================================================
# LOAD DOS2019 TEST
# ============================================================

print(
    "\nLoading DOS2019 test dataset..."
)

with h5py.File(
    DOS2019_TEST,
    "r"
) as f:

    X_dos = np.asarray(
        f["set_x"][:],
        dtype=np.float32
    )

    y_dos = np.asarray(
        f["set_y"][:]
    ).reshape(-1)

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
# LOAD REAL BENIGN NPZ
# ============================================================

print(
    "\nLoading held-out real benign traffic..."
)

if not os.path.exists(
    LIVE_BENIGN
):

    raise FileNotFoundError(
        "Real benign file not found: {}"
        .format(
            LIVE_BENIGN
        )
    )

live_data = np.load(
    LIVE_BENIGN,
    allow_pickle=True
)

if "X" not in live_data:

    raise KeyError(
        "live_benign_test.npz does not contain 'X'."
    )

X_live = np.asarray(
    live_data["X"],
    dtype=np.float32
)

y_live = np.zeros(
    len(X_live),
    dtype=int
)

print(
    "Real benign:",
    X_live.shape
)

if "keys" in live_data:

    print(
        "Flow keys:",
        live_data["keys"].shape
    )


# ============================================================
# COMBINE
# ============================================================

X = np.concatenate(
    [
        X_dos,
        X_live
    ],
    axis=0
)

y = np.concatenate(
    [
        y_dos,
        y_live
    ],
    axis=0
)


print(
    "\nCombined evaluation dataset:"
)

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

lengths = get_flow_length(
    X
)

unique_lengths = np.unique(
    lengths
)

print(
    "\nFlow length distribution:"
)

for length in unique_lengths:

    print(
        "Length {:2d}: {:4d}"
        .format(
            int(length),
            int(
                np.sum(
                    lengths == length
                )
            )
        )
    )


# ============================================================
# INITIALIZE FINAL ARRAYS
# ============================================================

final_predictions = np.zeros(
    len(X),
    dtype=int
)

final_probabilities = np.zeros(
    len(X),
    dtype=np.float32
)

stage_numbers = np.zeros(
    len(X),
    dtype=int
)


# ============================================================
# STAGE 1
# ============================================================

mask_short = (
    (lengths >= 1) &
    (lengths <= 2)
)

short_indices = np.where(
    mask_short
)[0]

print(
    "\n" + "=" * 80
)

print(
    "STAGE 1 — SHORT FLOWS"
)

print(
    "=" * 80
)

print(
    "Samples:",
    len(short_indices)
)

if len(short_indices) > 0:

    X_short = X[
        short_indices
    ]

    short_features, _ = (
        extract_short_features(
            X_short
        )
    )

    print(
        "Features:",
        short_features.shape
    )

    if short_features.shape[1] != 66:

        raise ValueError(
            "Short feature count mismatch: {}"
            .format(
                short_features.shape[1]
            )
        )

    short_prob = (
        short_model
        .predict_proba(
            short_features
        )[:, 1]
    )

    short_pred = (
        short_prob >=
        short_threshold
    ).astype(int)

    final_predictions[
        short_indices
    ] = short_pred

    final_probabilities[
        short_indices
    ] = short_prob

    stage_numbers[
        short_indices
    ] = 1


# ============================================================
# STAGE 2
# ============================================================

mask_medium = (
    (lengths >= 3) &
    (lengths <= 4)
)

medium_indices = np.where(
    mask_medium
)[0]

print(
    "\n" + "=" * 80
)

print(
    "STAGE 2 — MEDIUM FLOWS"
)

print(
    "=" * 80
)

print(
    "Samples:",
    len(medium_indices)
)

if len(medium_indices) > 0:

    X_medium = X[
        medium_indices
    ]

    medium_features = (
        extract_medium_features(
            X_medium
        )
    )

    print(
        "Features:",
        medium_features.shape
    )

    if medium_features.shape[1] != 88:

        raise ValueError(
            "Medium feature count mismatch: {}"
            .format(
                medium_features.shape[1]
            )
        )

    medium_prob = (
        medium_model
        .predict_proba(
            medium_features
        )[:, 1]
    )

    medium_pred = (
        medium_prob >=
        medium_threshold
    ).astype(int)

    final_predictions[
        medium_indices
    ] = medium_pred

    final_probabilities[
        medium_indices
    ] = medium_prob

    stage_numbers[
        medium_indices
    ] = 2


# ============================================================
# STAGE 3
# 5-9 PACKETS
# ============================================================

mask_long = (
    (lengths >= 5) &
    (lengths <= 9)
)

long_indices = np.where(
    mask_long
)[0]

print(
    "\n" + "=" * 80
)

print(
    "STAGE 3 — LUCID CNN"
)

print(
    "=" * 80
)

print(
    "Samples:",
    len(long_indices)
)

if len(long_indices) > 0:

    X_long = X[
        long_indices
    ]

    X_cnn = X_long.reshape(
        X_long.shape[0],
        X_long.shape[1],
        X_long.shape[2],
        1
    )

    lucid_prob = (
        lucid_model
        .predict(
            X_cnn,
            verbose=0
        )
        .reshape(-1)
    )

    lucid_pred = (
        lucid_prob >=
        CNN_THRESHOLD
    ).astype(int)

    final_predictions[
        long_indices
    ] = lucid_pred

    final_probabilities[
        long_indices
    ] = lucid_prob

    stage_numbers[
        long_indices
    ] = 3


# ============================================================
# STAGE 4
# EXACTLY 10 PACKETS
# ============================================================

mask_ten = (
    lengths == 10
)

ten_indices = np.where(
    mask_ten
)[0]

print(
    "\n" + "=" * 80
)

print(
    "STAGE 4 — 10-PACKET RANDOM FOREST"
)

print(
    "=" * 80
)

print(
    "Samples:",
    len(ten_indices)
)

if len(ten_indices) > 0:

    X_ten = X[
        ten_indices
    ]

    ten_features = (
        extract_10packet_features(
            X_ten,
            ten_feature_names
        )
    )

    print(
        "Features:",
        ten_features.shape
    )

    expected = (
        ten_obj[
            "feature_count"
        ]
    )

    if ten_features.shape[1] != expected:

        raise ValueError(
            "10-packet feature mismatch: "
            "{} generated, {} expected"
            .format(
                ten_features.shape[1],
                expected
            )
        )

    ten_prob = (
        ten_model
        .predict_proba(
            ten_features
        )[:, 1]
    )

    ten_pred = (
        ten_prob >=
        ten_threshold
    ).astype(int)

    final_predictions[
        ten_indices
    ] = ten_pred

    final_probabilities[
        ten_indices
    ] = ten_prob

    stage_numbers[
        ten_indices
    ] = 4


# ============================================================
# VERIFY ROUTING
# ============================================================

if np.any(
    stage_numbers == 0
):

    bad = np.where(
        stage_numbers == 0
    )[0]

    raise ValueError(
        "Some flows were not routed. "
        "Indices: {}"
        .format(
            bad.tolist()
        )
    )


# ============================================================
# FINAL COMBINED RESULTS
# ============================================================

combined_metrics = print_metrics(
    "FINAL 4-STAGE HYBRID — COMBINED",
    y,
    final_predictions
)


# ============================================================
# REAL BENIGN RESULTS
# ============================================================

live_start = len(
    X_dos
)

live_end = (
    live_start +
    len(X_live)
)

live_pred = (
    final_predictions[
        live_start:live_end
    ]
)

live_prob = (
    final_probabilities[
        live_start:live_end
    ]
)

print_metrics(
    "FINAL 4-STAGE — REAL BENIGN",
    y_live,
    live_pred
)


# ============================================================
# DOS2019 RESULTS
# ============================================================

dos_pred = (
    final_predictions[
        :len(X_dos)
    ]
)

dos_prob = (
    final_probabilities[
        :len(X_dos)
    ]
)

dos_metrics = print_metrics(
    "FINAL 4-STAGE — DOS2019 TEST",
    y_dos,
    dos_pred
)


# ============================================================
# RESULTS BY FLOW LENGTH
# ============================================================

print(
    "\n" + "=" * 80
)

print(
    "RESULTS BY FLOW LENGTH"
)

print(
    "=" * 80
)

print(
    "Length  Samples  Benign  DDoS  FP   FN   Recall"
)

print(
    "-" * 65
)

for length in unique_lengths:

    mask = (
        lengths == length
    )

    true = y[
        mask
    ]

    pred = final_predictions[
        mask
    ]

    benign = np.sum(
        true == 0
    )

    ddos = np.sum(
        true == 1
    )

    fp = np.sum(
        (true == 0) &
        (pred == 1)
    )

    fn = np.sum(
        (true == 1) &
        (pred == 0)
    )

    tp = np.sum(
        (true == 1) &
        (pred == 1)
    )

    recall = (
        tp / ddos
        if ddos > 0
        else 0
    )

    print(
        "{:5d} {:8d} {:7d} {:5d} {:4d} {:4d} {:7.2f}%"
        .format(
            int(length),
            int(np.sum(mask)),
            int(benign),
            int(ddos),
            int(fp),
            int(fn),
            recall * 100
        )
    )


# ============================================================
# STAGE PERFORMANCE
# ============================================================

print(
    "\n" + "=" * 80
)

print(
    "STAGE PERFORMANCE"
)

print(
    "=" * 80
)


def stage_report(
    stage_number,
    title
):

    mask = (
        stage_numbers ==
        stage_number
    )

    if np.sum(mask) == 0:

        print(
            "\n{}: NO SAMPLES"
            .format(
                title
            )
        )

        return

    print_metrics(
        title,
        y[mask],
        final_predictions[mask]
    )


stage_report(
    1,
    "STAGE 1 — SHORT FLOW RF"
)

stage_report(
    2,
    "STAGE 2 — MEDIUM FLOW RF"
)

stage_report(
    3,
    "STAGE 3 — LUCID CNN"
)

stage_report(
    4,
    "STAGE 4 — 10-PACKET RF"
)


# ============================================================
# ROUTING SUMMARY
# ============================================================

print(
    "\n" + "=" * 80
)

print(
    "ROUTING SUMMARY"
)

print(
    "=" * 80
)

print(
    "1-2 packet flows -> Short RF :",
    len(short_indices)
)

print(
    "3-4 packet flows -> Medium RF:",
    len(medium_indices)
)

print(
    "5-9 packet flows -> LUCID CNN:",
    len(long_indices)
)

print(
    "10 packet flows  -> 10-packet RF:",
    len(ten_indices)
)


# ============================================================
# FALSE NEGATIVES
# ============================================================

fn_mask = (
    (y == 1) &
    (final_predictions == 0)
)

fn_indices = np.where(
    fn_mask
)[0]

print(
    "\n" + "=" * 80
)

print(
    "FINAL HYBRID FALSE NEGATIVES"
)

print(
    "=" * 80
)

print(
    "Missed DDoS flows:",
    len(fn_indices)
)

for idx in fn_indices:

    print(
        "Index {:4d} | Length {:2d} | Probability {:.6f}"
        .format(
            int(idx),
            int(lengths[idx]),
            float(
                final_probabilities[idx]
            )
        )
    )


# ============================================================
# FALSE POSITIVES
# ============================================================

fp_mask = (
    (y == 0) &
    (final_predictions == 1)
)

fp_indices = np.where(
    fp_mask
)[0]

print(
    "\n" + "=" * 80
)

print(
    "FINAL HYBRID FALSE POSITIVES"
)

print(
    "=" * 80
)

print(
    "False positives:",
    len(fp_indices)
)

for idx in fp_indices:

    print(
        "Index {:4d} | Length {:2d} | Probability {:.6f}"
        .format(
            int(idx),
            int(lengths[idx]),
            float(
                final_probabilities[idx]
            )
        )
    )


# ============================================================
# SAVE RESULTS
# ============================================================

np.savez(
    "final_4stage_hybrid_results.npz",
    y=y,
    predictions=final_predictions,
    probabilities=final_probabilities,
    flow_lengths=lengths,
    stage_numbers=stage_numbers,
    dos_predictions=dos_pred,
    dos_probabilities=dos_prob,
    live_predictions=live_pred,
    live_probabilities=live_prob
)

print(
    "\n" + "=" * 80
)

print(
    "RESULTS SAVED"
)

print(
    "=" * 80
)

print(
    "File: final_4stage_hybrid_results.npz"
)

print(
    "\n" + "=" * 80
)

print(
    "FINAL 4-STAGE HYBRID EVALUATION COMPLETED"
)

print(
    "=" * 80
)