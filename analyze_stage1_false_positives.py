import os
import pickle
import numpy as np
import h5py


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = r".\output\short_flow_detector.pkl"

DOS2019_TEST = (
    r".\sample-dataset\preprocessed"
    r"\10t-10n-DOS2019-dataset-test.hdf5"
)

REAL_BENIGN = r".\live_benign_test.npz"

FALSE_POSITIVE_INDICES = [340, 341]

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

def get_flow_lengths(X):

    return np.count_nonzero(
        np.sum(np.abs(X), axis=2),
        axis=1
    )


# ============================================================
# SHORT-FLOW FEATURE EXTRACTION
# EXACTLY MATCHES TRAINING SCRIPT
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
    # For 1-2 packet flows, training uses packet 2.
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
    )

    return result, names


# ============================================================
# HEADER
# ============================================================

print("=" * 80)
print("STAGE 1 FALSE-POSITIVE ANALYSIS")
print("=" * 80)


# ============================================================
# CHECK FILES
# ============================================================

print("\nChecking files...")

for path in [
    MODEL_PATH,
    DOS2019_TEST,
    REAL_BENIGN
]:

    print(
        "{} -> {}".format(
            path,
            "FOUND" if os.path.exists(path)
            else "NOT FOUND"
        )
    )


# ============================================================
# LOAD MODEL
# ============================================================

print("\n" + "=" * 80)
print("LOADING SHORT-FLOW DETECTOR")
print("=" * 80)

with open(
    MODEL_PATH,
    "rb"
) as f:

    obj = pickle.load(f)


print(
    "Saved object type:",
    type(obj)
)


if isinstance(obj, dict):

    model = obj["model"]

    threshold = obj.get(
        "threshold",
        THRESHOLD
    )

    stored_feature_count = obj.get(
        "feature_count",
        None
    )

else:

    model = obj
    threshold = THRESHOLD
    stored_feature_count = None


print(
    "Classifier:",
    type(model)
)

print(
    "Threshold:",
    threshold
)

print(
    "Model expects:",
    model.n_features_in_,
    "features"
)

if stored_feature_count is not None:

    print(
        "Stored feature count:",
        stored_feature_count
    )


# ============================================================
# LOAD DOS2019 TEST
# ============================================================

print("\n" + "=" * 80)
print("LOADING DOS2019 TEST DATA")
print("=" * 80)

with h5py.File(
    DOS2019_TEST,
    "r"
) as f:

    X_dos = np.array(
        f["set_x"][:]
    )

    y_dos = np.array(
        f["set_y"][:]
    )


print(
    "DOS2019 X:",
    X_dos.shape
)

print(
    "DOS2019 labels:",
    np.unique(
        y_dos,
        return_counts=True
    )
)


# ============================================================
# FLOW LENGTHS
# ============================================================

lengths_dos = get_flow_lengths(
    X_dos
)


short_mask = (
    (lengths_dos >= 1) &
    (lengths_dos <= 2)
)


X_short_dos = X_dos[
    short_mask
]

y_short_dos = y_dos[
    short_mask
]

original_indices = np.where(
    short_mask
)[0]

lengths_short = lengths_dos[
    short_mask
]


print("\nDOS2019 short flows:")

print(
    "Total:",
    len(X_short_dos)
)

print(
    "Benign:",
    np.sum(y_short_dos == 0)
)

print(
    "DDoS:",
    np.sum(y_short_dos == 1)
)


# ============================================================
# EXTRACT DOS FEATURES
# ============================================================

X_dos_features, feature_names = (
    extract_short_features(
        X_short_dos
    )
)


print(
    "\nDOS2019 feature matrix:",
    X_dos_features.shape
)


# ============================================================
# DOS2019 PREDICTIONS
# ============================================================

dos_probabilities = (
    model.predict_proba(
        X_dos_features
    )[:, 1]
)


dos_predictions = (
    dos_probabilities >= threshold
).astype(int)


# ============================================================
# FIND DOS2019 FALSE POSITIVES
# ============================================================

dos_fp_mask = (
    (y_short_dos == 0) &
    (dos_predictions == 1)
)


dos_fp_indices = np.where(
    dos_fp_mask
)[0]


print("\n" + "=" * 80)
print("DOS2019 SHORT-FLOW PERFORMANCE")
print("=" * 80)

tn = np.sum(
    (y_short_dos == 0) &
    (dos_predictions == 0)
)

fp = np.sum(
    (y_short_dos == 0) &
    (dos_predictions == 1)
)

fn = np.sum(
    (y_short_dos == 1) &
    (dos_predictions == 0)
)

tp = np.sum(
    (y_short_dos == 1) &
    (dos_predictions == 1)
)


print("TN:", int(tn))
print("FP:", int(fp))
print("FN:", int(fn))
print("TP:", int(tp))


# ============================================================
# LOAD REAL BENIGN
# ============================================================

print("\n" + "=" * 80)
print("LOADING REAL BENIGN TRAFFIC")
print("=" * 80)

if not os.path.exists(
    REAL_BENIGN
):

    print(
        "Real benign file not found."
    )

    X_real = None
    real_keys = None

else:

    data = np.load(
        REAL_BENIGN,
        allow_pickle=True
    )

    X_real = data["X"]

    real_keys = data["keys"]

    print(
        "Real benign X:",
        X_real.shape
    )

    print(
        "Real benign keys:",
        real_keys.shape
    )


# ============================================================
# REAL BENIGN SHORT FLOWS
# ============================================================

if X_real is not None:

    lengths_real = get_flow_lengths(
        X_real
    )

    real_short_mask = (
        (lengths_real >= 1) &
        (lengths_real <= 2)
    )

    X_real_short = X_real[
        real_short_mask
    ]

    keys_real_short = real_keys[
        real_short_mask
    ]

    lengths_real_short = lengths_real[
        real_short_mask
    ]

    print(
        "\nReal benign short flows:",
        len(X_real_short)
    )

    print(
        "1 packet:",
        np.sum(lengths_real_short == 1)
    )

    print(
        "2 packets:",
        np.sum(lengths_real_short == 2)
    )

    if len(X_real_short) > 0:

        X_real_features, _ = (
            extract_short_features(
                X_real_short
            )
        )

        real_probabilities = (
            model.predict_proba(
                X_real_features
            )[:, 1]
        )

        real_predictions = (
            real_probabilities >= threshold
        ).astype(int)

        real_fp_indices = np.where(
            real_predictions == 1
        )[0]

    else:

        X_real_features = np.empty(
            (0, 66)
        )

        real_probabilities = np.array([])

        real_predictions = np.array([])

        real_fp_indices = np.array(
            [],
            dtype=int
        )


    print("\n" + "=" * 80)
    print("REAL BENIGN SHORT-FLOW PERFORMANCE")
    print("=" * 80)

    real_fp = np.sum(
        real_predictions == 1
    )

    real_tn = np.sum(
        real_predictions == 0
    )

    total_real = len(
        real_predictions
    )

    print(
        "Total:",
        total_real
    )

    print(
        "Predicted benign:",
        int(real_tn)
    )

    print(
        "Predicted DDoS:",
        int(real_fp)
    )

    if total_real > 0:

        print(
            "FPR: {:.2f}%".format(
                100.0 *
                real_fp /
                total_real
            )
        )


# ============================================================
# ANALYZE THE TWO FINAL FALSE POSITIVES
# ============================================================

print("\n" + "=" * 80)
print("ANALYZING FINAL HYBRID FALSE POSITIVES")
print("=" * 80)

print(
    "Target original dataset indices:",
    FALSE_POSITIVE_INDICES
)


for target_index in FALSE_POSITIVE_INDICES:

    print("\n" + "-" * 80)

    print(
        "FALSE POSITIVE ORIGINAL INDEX:",
        target_index
    )

    if target_index < 0 or target_index >= len(X_dos):

        print(
            "ERROR: Index outside DOS2019 test dataset."
        )

        continue


    flow = X_dos[
        target_index
    ]

    label = y_dos[
        target_index
    ]

    length = lengths_dos[
        target_index
    ]


    # Only Stage-1 flows
    if length > 2:

        print(
            "WARNING: This flow is not a 1-2 packet flow."
        )

        print(
            "Flow length:",
            length
        )

        continue


    # Extract one-flow features
    flow_features, _ = (
        extract_short_features(
            flow.reshape(
                1,
                flow.shape[0],
                flow.shape[1]
            )
        )
    )


    probability = (
        model.predict_proba(
            flow_features
        )[0, 1]
    )


    prediction = int(
        probability >= threshold
    )


    print(
        "Flow length:",
        length
    )

    print(
        "Actual label:",
        "DDOS" if label == 1
        else "BENIGN"
    )

    print(
        "Probability:",
        "{:.6f}".format(
            probability
        )
    )

    print(
        "Prediction:",
        "DDOS" if prediction == 1
        else "BENIGN"
    )


    # --------------------------------------------------------
    # PACKET FEATURES
    # --------------------------------------------------------

    print("\nPacket features:")

    for p in range(
        min(length, 2)
    ):

        print(
            "\nPacket {}:".format(
                p + 1
            )
        )

        for j, name in enumerate(
            FEATURE_NAMES
        ):

            print(
                "  {:<20s}: {:.10f}".format(
                    name,
                    flow[p, j]
                )
            )


    # --------------------------------------------------------
    # ENGINEERED FEATURES
    # --------------------------------------------------------

    print("\nEngineered features:")

    for i, name in enumerate(
        feature_names
    ):

        print(
            "  {:<35s}: {:.10f}".format(
                name,
                flow_features[0, i]
            )
        )


    # --------------------------------------------------------
    # TOP CONTRIBUTING RF FEATURES
    # --------------------------------------------------------

    importances = (
        model.feature_importances_
    )

    ranking = np.argsort(
        importances
    )[::-1]


    print(
        "\nTop 20 RF features:"
    )

    for rank, idx in enumerate(
        ranking[:20],
        start=1
    ):

        print(
            "{:02d}. {:<35s} "
            "importance={:.6f} "
            "value={:.10f}".format(
                rank,
                feature_names[idx],
                importances[idx],
                flow_features[0, idx]
            )
        )


# ============================================================
# COMPARE WITH DOS2019 BENIGN
# ============================================================

print("\n" + "=" * 80)
print("COMPARISON WITH DOS2019 BENIGN SHORT FLOWS")
print("=" * 80)


benign_mask = (
    y_short_dos == 0
)


benign_probabilities = (
    dos_probabilities[
        benign_mask
    ]
)


if len(benign_probabilities) > 0:

    print(
        "Benign samples:",
        len(benign_probabilities)
    )

    print(
        "Mean probability:",
        "{:.6f}".format(
            np.mean(
                benign_probabilities
            )
        )
    )

    print(
        "Median probability:",
        "{:.6f}".format(
            np.median(
                benign_probabilities
            )
        )
    )

    print(
        "Maximum probability:",
        "{:.6f}".format(
            np.max(
                benign_probabilities
            )
        )
    )

    print(
        "False positives:",
        len(dos_fp_indices)
    )


# ============================================================
# HIGHEST-PROBABILITY BENIGN DOS2019 FLOWS
# ============================================================

print("\n" + "=" * 80)
print("MOST DDoS-LIKE DOS2019 BENIGN SHORT FLOWS")
print("=" * 80)


benign_positions = np.where(
    benign_mask
)[0]


sorted_benign = benign_positions[
    np.argsort(
        dos_probabilities[
            benign_positions
        ]
    )[::-1]
]


for rank, pos in enumerate(
    sorted_benign[:20],
    start=1
):

    original_index = (
        original_indices[pos]
    )

    print(
        "{:02d}. Original index: {:3d} | "
        "Length: {} | "
        "Probability: {:.6f}".format(
            rank,
            original_index,
            lengths_short[pos],
            dos_probabilities[pos]
        )
    )


# ============================================================
# REAL BENIGN MOST DDOS-LIKE
# ============================================================

if X_real is not None and len(
    real_probabilities
) > 0:

    print("\n" + "=" * 80)
    print("MOST DDoS-LIKE REAL BENIGN SHORT FLOWS")
    print("=" * 80)


    sorted_real = np.argsort(
        real_probabilities
    )[::-1]


    for rank, pos in enumerate(
        sorted_real[:20],
        start=1
    ):

        key = keys_real_short[
            pos
        ]

        print(
            "{:02d}. Probability: {:.6f} | "
            "Length: {} | "
            "Key: {}".format(
                rank,
                real_probabilities[pos],
                lengths_real_short[pos],
                key
            )
        )


# ============================================================
# FINAL INTERPRETATION
# ============================================================

print("\n" + "=" * 80)
print("INTERPRETATION")
print("=" * 80)

print("""
This analysis examines the Stage-1 1-2 packet
Random Forest false positives.

Important points:

1. The detector uses exactly 66 engineered features.

2. The two final false positives from the
   4-stage hybrid are inspected individually.

3. Their packet-level features are displayed.

4. Their engineered features are displayed.

5. Random Forest feature importance is displayed
   to identify the strongest learned features.

6. DOS2019 benign probability distribution is
   compared with the false positives.

7. Real benign short-flow predictions are also
   reported when live_benign_test.npz is available.

Do not retrain the detector yet.

Use these results to decide whether Stage 1
needs further modification.
""")


# ============================================================
# SAVE ANALYSIS
# ============================================================

output_file = (
    "stage1_false_positive_analysis.npz"
)


save_data = {
    "dos_short_probabilities":
        dos_probabilities,

    "dos_short_predictions":
        dos_predictions,

    "dos_short_labels":
        y_short_dos,

    "dos_short_lengths":
        lengths_short,

    "dos_short_original_indices":
        original_indices,

    "dos_false_positive_positions":
        dos_fp_indices,
}


if X_real is not None:

    save_data[
        "real_short_probabilities"
    ] = real_probabilities

    save_data[
        "real_short_predictions"
    ] = real_predictions

    save_data[
        "real_short_lengths"
    ] = lengths_real_short


np.savez(
    output_file,
    **save_data
)


print("\n" + "=" * 80)
print("RESULTS SAVED")
print("=" * 80)

print(
    "File:",
    output_file
)

print("\nAnalysis completed.")