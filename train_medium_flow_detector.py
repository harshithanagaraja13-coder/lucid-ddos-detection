import os
import pickle
import h5py
import numpy as np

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

TRAIN_FILE = (
    r".\sample-dataset\preprocessed"
    r"\10t-10n-DOS2019-dataset-train.hdf5"
)

LIVE_FILE = r".\live_benign_adaptation.npz"

OUTPUT_FILE = r".\output\medium_flow_detector.pkl"

RANDOM_STATE = 42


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

    # A packet row is considered present when it
    # contains at least one non-zero feature.

    lengths = np.count_nonzero(
        np.sum(X, axis=2),
        axis=1
    )

    return lengths


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(X):

    """
    Extract features from 3-4 packet flows.

    For every flow we use:

    - P1 features
    - P2 features
    - P3 features
    - Last packet features
    - Mean
    - Standard deviation
    - consecutive differences

    This follows the same general feature construction
    used in analyze_medium_flow_features.py.
    """

    all_features = []

    for flow in X:

        # ----------------------------------------------------
        # Keep only the first 4 packets.
        # ----------------------------------------------------

        packets = flow[:4]

        p1 = packets[0]
        p2 = packets[1]
        p3 = packets[2]

        plast = packets[-1]

        features = []

        # ----------------------------------------------------
        # Individual packet features
        # ----------------------------------------------------

        for prefix, packet in [
            ("P1", p1),
            ("P2", p2),
            ("P3", p3),
            ("PLAST", plast)
        ]:

            for i, value in enumerate(packet):

                features.append(value)

        # ----------------------------------------------------
        # Mean
        # ----------------------------------------------------

        mean_values = np.mean(
            packets,
            axis=0
        )

        for value in mean_values:

            features.append(value)

        # ----------------------------------------------------
        # Standard deviation
        # ----------------------------------------------------

        std_values = np.std(
            packets,
            axis=0
        )

        for value in std_values:

            features.append(value)

        # ----------------------------------------------------
        # Differences
        # ----------------------------------------------------

        diff12 = p2 - p1
        diff23 = p3 - p2

        for value in diff12:

            features.append(value)

        for value in diff23:

            features.append(value)

        all_features.append(features)

    return np.asarray(
        all_features,
        dtype=np.float32
    )


# ============================================================
# LOAD DOS2019
# ============================================================

print("=" * 78)
print("LUCID 3–4 PACKET FLOW DETECTOR TRAINING")
print("=" * 78)

print("\nLoading DOS2019 training dataset...")

with h5py.File(TRAIN_FILE, "r") as f:

    X_dos = np.asarray(
        f["set_x"][:],
        dtype=np.float32
    )

    Y_dos = np.asarray(
        f["set_y"][:]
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


# ============================================================
# SELECT 3–4 PACKET FLOWS
# ============================================================

dos_lengths = get_flow_lengths(
    X_dos
)

medium_mask = (
    (dos_lengths >= 3) &
    (dos_lengths <= 4)
)

X_dos_medium = X_dos[
    medium_mask
]

Y_dos_medium = Y_dos[
    medium_mask
]


print("\nDOS2019 3–4 PACKET FLOWS")

print(
    "Total:",
    len(X_dos_medium)
)

print(
    "Benign:",
    np.sum(Y_dos_medium == 0)
)

print(
    "DDoS:",
    np.sum(Y_dos_medium == 1)
)


# ============================================================
# LOAD REAL BENIGN
# ============================================================

print("\nLoading real benign adaptation data...")

live = np.load(
    LIVE_FILE,
    allow_pickle=True
)

X_live = np.asarray(
    live["X"],
    dtype=np.float32
)

print(
    "Real benign:",
    X_live.shape
)


live_lengths = get_flow_lengths(
    X_live
)

live_medium_mask = (
    (live_lengths >= 3) &
    (live_lengths <= 4)
)

X_live_medium = X_live[
    live_medium_mask
]


print("\nREAL BENIGN 3–4 PACKET FLOWS")

print(
    "Total:",
    len(X_live_medium)
)

print(
    "3 packets:",
    np.sum(live_lengths[live_medium_mask] == 3)
)

print(
    "4 packets:",
    np.sum(live_lengths[live_medium_mask] == 4)
)


# ============================================================
# BALANCE DATASET
# ============================================================

dos_benign = X_dos_medium[
    Y_dos_medium == 0
]

dos_ddos = X_dos_medium[
    Y_dos_medium == 1
]

real_benign = X_live_medium


print("\n" + "=" * 78)
print("BUILDING TRAINING DATASET")
print("=" * 78)


# Number of real benign samples available
n_real = len(real_benign)

if n_real == 0:

    raise RuntimeError(
        "No real benign 3–4 packet flows found."
    )


# We use all real benign samples.

# Select the same number of DOS2019 benign samples
# when possible.

n_dos_benign = min(
    len(dos_benign),
    n_real
)


# Select the same number of DDoS samples.

n_ddos = min(
    len(dos_ddos),
    n_real
)


rng = np.random.RandomState(
    RANDOM_STATE
)


dos_benign_idx = rng.choice(
    len(dos_benign),
    n_dos_benign,
    replace=False
)

dos_ddos_idx = rng.choice(
    len(dos_ddos),
    n_ddos,
    replace=False
)


X_dos_benign_selected = dos_benign[
    dos_benign_idx
]

X_dos_ddos_selected = dos_ddos[
    dos_ddos_idx
]


# ------------------------------------------------------------
# Combine:
#
# Real benign
# DOS2019 benign
# DOS2019 DDoS
# ------------------------------------------------------------

X_final = np.concatenate(
    [
        real_benign,
        X_dos_benign_selected,
        X_dos_ddos_selected
    ],
    axis=0
)

Y_final = np.concatenate(
    [
        np.zeros(
            len(real_benign),
            dtype=np.int32
        ),

        np.zeros(
            len(X_dos_benign_selected),
            dtype=np.int32
        ),

        np.ones(
            len(X_dos_ddos_selected),
            dtype=np.int32
        )
    ]
)


print("\nFinal dataset:")

print(
    "X:",
    X_final.shape
)

print(
    "Y:",
    Y_final.shape
)

print(
    "BENIGN:",
    np.sum(Y_final == 0)
)

print(
    "DDOS:",
    np.sum(Y_final == 1)
)

print("\nComposition:")

print(
    "Real benign:",
    len(real_benign)
)

print(
    "DOS2019 benign:",
    len(X_dos_benign_selected)
)

print(
    "DOS2019 DDoS:",
    len(X_dos_ddos_selected)
)


# ============================================================
# EXTRACT FEATURES
# ============================================================

print("\nExtracting 3–4 packet features...")

X_features = extract_features(
    X_final
)

print(
    "Feature matrix:",
    X_features.shape
)


# ============================================================
# TRAIN / VALIDATION SPLIT
# ============================================================

X_train, X_val, y_train, y_val = train_test_split(
    X_features,
    Y_final,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=Y_final
)


print("\nTraining samples:", len(X_train))
print("Validation samples:", len(X_val))


# ============================================================
# RANDOM FOREST
# ============================================================

print("\n" + "=" * 78)
print("TRAINING RANDOM FOREST")
print("=" * 78)


model = RandomForestClassifier(

    n_estimators=300,

    max_depth=None,

    min_samples_split=2,

    min_samples_leaf=1,

    class_weight="balanced",

    random_state=RANDOM_STATE,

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

y_pred = model.predict(
    X_val
)


accuracy = accuracy_score(
    y_val,
    y_pred
)

precision = precision_score(
    y_val,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_val,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_val,
    y_pred,
    zero_division=0
)


tn, fp, fn, tp = confusion_matrix(
    y_val,
    y_pred,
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


print("\n" + "=" * 78)
print("3–4 PACKET DETECTOR VALIDATION")
print("=" * 78)

print(
    f"Accuracy  : {accuracy * 100:.2f}%"
)

print(
    f"Precision : {precision * 100:.2f}%"
)

print(
    f"Recall    : {recall * 100:.2f}%"
)

print(
    f"F1 Score  : {f1 * 100:.2f}%"
)

print(
    f"FPR       : {fpr * 100:.2f}%"
)

print(
    f"TNR       : {tnr * 100:.2f}%"
)

print("\nConfusion Matrix:")

print(
    "TN:",
    tn
)

print(
    "FP:",
    fp
)

print(
    "FN:",
    fn
)

print(
    "TP:",
    tp
)


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 78)
print("TOP FEATURE IMPORTANCE")
print("=" * 78)


feature_names = []


# P1

for name in FEATURE_NAMES:

    feature_names.append(
        "P1_" + name
    )


# P2

for name in FEATURE_NAMES:

    feature_names.append(
        "P2_" + name
    )


# P3

for name in FEATURE_NAMES:

    feature_names.append(
        "P3_" + name
    )


# PLAST

for name in FEATURE_NAMES:

    feature_names.append(
        "PLAST_" + name
    )


# Mean

for name in FEATURE_NAMES:

    feature_names.append(
        "MEAN_" + name
    )


# STD

for name in FEATURE_NAMES:

    feature_names.append(
        "STD_" + name
    )


# DIFF12

for name in FEATURE_NAMES:

    feature_names.append(
        "DIFF12_" + name
    )


# DIFF23

for name in FEATURE_NAMES:

    feature_names.append(
        "DIFF23_" + name
    )


importances = model.feature_importances_

indices = np.argsort(
    importances
)[::-1]


for rank, idx in enumerate(
    indices[:30],
    start=1
):

    print(
        f"{rank:02d}. "
        f"{feature_names[idx]:30s} "
        f"{importances[idx]:.6f}"
    )


# ============================================================
# SAVE MODEL
# ============================================================

os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)


model_data = {

    "model": model,

    "threshold": 0.5,

    "max_flow_length": 4,

    "min_flow_length": 3,

    "feature_names": feature_names,

    "feature_count": X_features.shape[1],

    "random_state": RANDOM_STATE
}


with open(
    OUTPUT_FILE,
    "wb"
) as f:

    pickle.dump(
        model_data,
        f
    )


print("\n" + "=" * 78)
print("MODEL SAVED")
print("=" * 78)

print(
    "File:",
    OUTPUT_FILE
)

print(
    "Features:",
    X_features.shape[1]
)

print("\nTraining completed.")