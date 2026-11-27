import os
import pickle
import numpy as np
import h5py

from sklearn.ensemble import RandomForestClassifier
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

DOS2019_TRAIN = (
    r".\sample-dataset\preprocessed"
    r"\10t-10n-DOS2019-dataset-train.hdf5"
)

LIVE_BENIGN = r".\live_benign_adaptation.npz"

OUTPUT_DIR = r".\output"

OUTPUT_MODEL = (
    r".\output\10packet_detector.pkl"
)

RANDOM_STATE = 42

THRESHOLD = 0.5

TARGET_LENGTH = 10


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
# PRINT HEADER
# ============================================================

print("=" * 78)
print("LUCID 10-PACKET FLOW DETECTOR TRAINING")
print("=" * 78)


# ============================================================
# FLOW LENGTH
# ============================================================

def get_flow_length(X):

    return np.count_nonzero(
        np.sum(np.abs(X), axis=2),
        axis=1
    )


# ============================================================
# LOAD HDF5
# ============================================================

def load_hdf5(path):

    with h5py.File(path, "r") as f:

        X = np.array(
            f["set_x"][:]
        )

        y = np.array(
            f["set_y"][:]
        )

    return X, y


# ============================================================
# 10-PACKET FEATURE EXTRACTION
# ============================================================

def extract_10packet_features(X):

    """
    Extract features from exactly 10-packet flows.

    Feature groups:

    1. P1 ... P10
    2. LAST
    3. MEAN
    4. STD
    5. consecutive differences P1->P2 ... P9->P10

    11 base features are used.

    Total:

        10 * 11 = 110
        LAST      = 11
        MEAN      = 11
        STD       = 11
        DIFF      = 9 * 11 = 99

        Total = 242 features
    """

    if X.shape[1] < 10:

        raise ValueError(
            "Expected at least 10 packet positions."
        )

    all_features = []

    for flow in X:

        packets = flow[:10]

        features = []

        # ----------------------------------------------------
        # P1 ... P10
        # ----------------------------------------------------

        for packet in packets:

            for value in packet:

                features.append(value)

        # ----------------------------------------------------
        # LAST
        # ----------------------------------------------------

        last_packet = packets[-1]

        for value in last_packet:

            features.append(value)

        # ----------------------------------------------------
        # MEAN
        # ----------------------------------------------------

        mean_values = np.mean(
            packets,
            axis=0
        )

        for value in mean_values:

            features.append(value)

        # ----------------------------------------------------
        # STD
        # ----------------------------------------------------

        std_values = np.std(
            packets,
            axis=0
        )

        for value in std_values:

            features.append(value)

        # ----------------------------------------------------
        # CONSECUTIVE DIFFERENCES
        # ----------------------------------------------------

        for i in range(9):

            diff = (
                packets[i + 1] -
                packets[i]
            )

            for value in diff:

                features.append(value)

        all_features.append(features)

    return np.asarray(
        all_features,
        dtype=np.float32
    )


# ============================================================
# FEATURE NAMES
# ============================================================

def build_feature_names():

    names = []

    # --------------------------------------------------------
    # P1 ... P10
    # --------------------------------------------------------

    for packet_number in range(1, 11):

        for name in FEATURE_NAMES:

            names.append(
                "P{}_{}".format(
                    packet_number,
                    name
                )
            )

    # --------------------------------------------------------
    # LAST
    # --------------------------------------------------------

    for name in FEATURE_NAMES:

        names.append(
            "PLAST_" + name
        )

    # --------------------------------------------------------
    # MEAN
    # --------------------------------------------------------

    for name in FEATURE_NAMES:

        names.append(
            "MEAN_" + name
        )

    # --------------------------------------------------------
    # STD
    # --------------------------------------------------------

    for name in FEATURE_NAMES:

        names.append(
            "STD_" + name
        )

    # --------------------------------------------------------
    # DIFFERENCES
    # --------------------------------------------------------

    for i in range(1, 10):

        for name in FEATURE_NAMES:

            names.append(
                "DIFF{}_{}_".format(
                    i,
                    i + 1
                ) + name
            )

    return names


# ============================================================
# LOAD DOS2019
# ============================================================

print("\nLoading DOS2019 training data...")

X_dos, y_dos = load_hdf5(
    DOS2019_TRAIN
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
# FLOW LENGTH
# ============================================================

lengths_dos = get_flow_length(
    X_dos
)

mask_10_dos = (
    lengths_dos == TARGET_LENGTH
)

X_dos_10 = X_dos[
    mask_10_dos
]

y_dos_10 = y_dos[
    mask_10_dos
]


print("\nDOS2019 EXACTLY 10-PACKET FLOWS")

print(
    "Total:",
    len(X_dos_10)
)

print(
    "Benign:",
    int(np.sum(y_dos_10 == 0))
)

print(
    "DDoS:",
    int(np.sum(y_dos_10 == 1))
)


# ============================================================
# LOAD REAL BENIGN
# ============================================================

print("\nLoading real benign adaptation data...")

live_data = np.load(
    LIVE_BENIGN,
    allow_pickle=True
)

X_live = live_data["X"]


print(
    "Real benign:",
    X_live.shape
)


# ============================================================
# REAL BENIGN 10-PACKET FLOWS
# ============================================================

lengths_live = get_flow_length(
    X_live
)

mask_10_live = (
    lengths_live == TARGET_LENGTH
)

X_live_10 = X_live[
    mask_10_live
]


print("\nREAL BENIGN EXACTLY 10-PACKET FLOWS")

print(
    "Available:",
    len(X_live_10)
)


# ============================================================
# SELECT BALANCED DATA
# ============================================================

# We use the number of real benign 10-packet
# flows as the target for benign and DDoS
# samples.

n_live = len(X_live_10)

if n_live == 0:

    raise RuntimeError(
        "No real benign 10-packet flows available."
    )


n_dos_benign = min(
    n_live,
    int(np.sum(y_dos_10 == 0))
)

n_dos_ddos = min(
    n_live,
    int(np.sum(y_dos_10 == 1))
)


print("\nSELECTION")

print(
    "Real benign selected:",
    n_live
)

print(
    "DOS2019 benign selected:",
    n_dos_benign
)

print(
    "DOS2019 DDoS selected:",
    n_dos_ddos
)


# ============================================================
# DETERMINISTIC SELECTION
# ============================================================

rng = np.random.RandomState(
    RANDOM_STATE
)


# Real benign

live_indices = rng.choice(
    len(X_live_10),
    size=n_live,
    replace=False
)

X_live_selected = X_live_10[
    live_indices
]


# DOS2019 benign

dos_benign_indices = np.where(
    y_dos_10 == 0
)[0]

dos_benign_indices = rng.choice(
    dos_benign_indices,
    size=n_dos_benign,
    replace=False
)

X_dos_benign = X_dos_10[
    dos_benign_indices
]


# DOS2019 DDoS

dos_ddos_indices = np.where(
    y_dos_10 == 1
)[0]

dos_ddos_indices = rng.choice(
    dos_ddos_indices,
    size=n_dos_ddos,
    replace=False
)

X_dos_ddos = X_dos_10[
    dos_ddos_indices
]


# ============================================================
# BUILD DATASET
# ============================================================

X_final = np.concatenate(
    [
        X_live_selected,
        X_dos_benign,
        X_dos_ddos
    ],
    axis=0
)


y_final = np.concatenate(
    [
        np.zeros(
            len(X_live_selected),
            dtype=np.int64
        ),

        np.zeros(
            len(X_dos_benign),
            dtype=np.int64
        ),

        np.ones(
            len(X_dos_ddos),
            dtype=np.int64
        )
    ]
)


print("\n" + "=" * 78)
print("10-PACKET TRAINING DATASET")
print("=" * 78)

print(
    "Final X:",
    X_final.shape
)

print(
    "Final Y:",
    y_final.shape
)

print(
    "BENIGN:",
    int(np.sum(y_final == 0))
)

print(
    "DDOS:",
    int(np.sum(y_final == 1))
)


print("\nComposition:")

print(
    "Real benign:",
    len(X_live_selected)
)

print(
    "DOS2019 benign:",
    len(X_dos_benign)
)

print(
    "DOS2019 DDoS:",
    len(X_dos_ddos)
)


# ============================================================
# SHUFFLE
# ============================================================

shuffle_indices = rng.permutation(
    len(X_final)
)

X_final = X_final[
    shuffle_indices
]

y_final = y_final[
    shuffle_indices
]


# ============================================================
# FEATURE EXTRACTION
# ============================================================

print(
    "\nExtracting 10-packet features..."
)

X_features = extract_10packet_features(
    X_final
)

feature_names = build_feature_names()


print(
    "Feature matrix:",
    X_features.shape
)

print(
    "Features per sample:",
    X_features.shape[1]
)


EXPECTED_FEATURES = 242

if X_features.shape[1] != EXPECTED_FEATURES:

    raise RuntimeError(
        "Expected {} features, got {}".format(
            EXPECTED_FEATURES,
            X_features.shape[1]
        )
    )


# ============================================================
# TRAIN / VALIDATION SPLIT
# ============================================================

X_train, X_val, y_train, y_val = (
    train_test_split(
        X_features,
        y_final,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_final
    )
)


print(
    "\nTraining samples:",
    len(X_train)
)

print(
    "Validation samples:",
    len(X_val)
)


# ============================================================
# RANDOM FOREST
# ============================================================

print("\n" + "=" * 78)
print("TRAINING RANDOM FOREST")
print("=" * 78)


model = RandomForestClassifier(
    n_estimators=500,
    random_state=RANDOM_STATE,
    class_weight="balanced",
    max_features="sqrt",
    n_jobs=-1
)


model.fit(
    X_train,
    y_train
)


# ============================================================
# VALIDATION
# ============================================================

print("\nRunning validation...")

probabilities = model.predict_proba(
    X_val
)[:, 1]


predictions = (
    probabilities >= THRESHOLD
).astype(int)


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    y_val,
    predictions
)

precision = precision_score(
    y_val,
    predictions,
    zero_division=0
)

recall = recall_score(
    y_val,
    predictions,
    zero_division=0
)

f1 = f1_score(
    y_val,
    predictions,
    zero_division=0
)


tn, fp, fn, tp = confusion_matrix(
    y_val,
    predictions,
    labels=[0, 1]
).ravel()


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


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 78)
print("10-PACKET DETECTOR VALIDATION")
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


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 78)
print("TOP FEATURE IMPORTANCE")
print("=" * 78)


importance = model.feature_importances_

sorted_indices = np.argsort(
    importance
)[::-1]


for rank, idx in enumerate(
    sorted_indices[:40],
    start=1
):

    print(
        "{:02d}. {:35s} {:.6f}".format(
            rank,
            feature_names[idx],
            importance[idx]
        )
    )


# ============================================================
# SAVE MODEL
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


model_package = {

    "model": model,

    "threshold": THRESHOLD,

    "max_flow_length": TARGET_LENGTH,

    "min_flow_length": TARGET_LENGTH,

    "feature_names": feature_names,

    "feature_count": len(feature_names),

    "random_state": RANDOM_STATE,

    "target_length": TARGET_LENGTH

}


print("\n" + "=" * 78)
print("SAVING MODEL")
print("=" * 78)


with open(
    OUTPUT_MODEL,
    "wb"
) as f:

    pickle.dump(
        model_package,
        f,
        protocol=pickle.HIGHEST_PROTOCOL
    )


print(
    "File:",
    OUTPUT_MODEL
)


# ============================================================
# VERIFY
# ============================================================

print("\nVerifying saved model...")

with open(
    OUTPUT_MODEL,
    "rb"
) as f:

    test_package = pickle.load(
        f
    )


print(
    "Saved object type:",
    type(test_package)
)

print(
    "Keys:",
    list(
        test_package.keys()
    )
)

print(
    "Classifier:",
    type(
        test_package["model"]
    )
)

print(
    "Feature count:",
    test_package[
        "feature_count"
    ]
)


if (
    test_package[
        "feature_count"
    ]
    != EXPECTED_FEATURES
):

    raise RuntimeError(
        "Saved feature count mismatch."
    )


print("\n" + "=" * 78)
print("MODEL SAVED AND VERIFIED SUCCESSFULLY")
print("=" * 78)