import os
import pickle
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

DOS2019_TRAIN = (
    r".\sample-dataset\preprocessed"
    r"\10t-10n-DOS2019-dataset-train.hdf5"
)

LIVE_BENIGN = r".\live_benign_adaptation.npz"

OUTPUT_MODEL = r".\output\short_flow_detector.pkl"

RANDOM_STATE = 42
THRESHOLD = 0.5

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
    import h5py

    with h5py.File(path, "r") as f:
        X = np.array(f["set_x"][:])
        y = np.array(f["set_y"][:])

    return X, y


# ============================================================
# FLOW LENGTH
# ============================================================

def get_flow_length(X):
    return np.count_nonzero(
        np.sum(np.abs(X), axis=2),
        axis=1
    )


# ============================================================
# 1-2 PACKET FEATURE EXTRACTION
# ============================================================

def extract_short_features(X):

    n = X.shape[0]

    if X.shape[1] < 2:
        raise ValueError(
            "Expected 10 packet positions."
        )

    features = []
    names = []

    # --------------------------------------------------------
    # P1
    # --------------------------------------------------------

    for j, name in enumerate(FEATURE_NAMES):
        features.append(X[:, 0, j])
        names.append("P1_" + name)

    # --------------------------------------------------------
    # P2
    # --------------------------------------------------------

    for j, name in enumerate(FEATURE_NAMES):
        features.append(X[:, 1, j])
        names.append("P2_" + name)

    # --------------------------------------------------------
    # LAST
    # --------------------------------------------------------

    for j, name in enumerate(FEATURE_NAMES):
        features.append(X[:, 1, j])
        names.append("PLAST_" + name)

    # --------------------------------------------------------
    # MEAN
    # --------------------------------------------------------

    mean_x = np.mean(
        X[:, :2, :],
        axis=1
    )

    for j, name in enumerate(FEATURE_NAMES):
        features.append(mean_x[:, j])
        names.append("MEAN_" + name)

    # --------------------------------------------------------
    # STD
    # --------------------------------------------------------

    std_x = np.std(
        X[:, :2, :],
        axis=1
    )

    for j, name in enumerate(FEATURE_NAMES):
        features.append(std_x[:, j])
        names.append("STD_" + name)

    # --------------------------------------------------------
    # P1 -> P2 DIFFERENCE
    # --------------------------------------------------------

    diff = (
        X[:, 1, :] -
        X[:, 0, :]
    )

    for j, name in enumerate(FEATURE_NAMES):
        features.append(diff[:, j])
        names.append("DIFF_" + name)

    result = np.column_stack(features)

    return result, names


# ============================================================
# MAIN
# ============================================================

print("=" * 78)
print("LUCID SHORT-FLOW DETECTOR TRAINING")
print("=" * 78)


# ============================================================
# LOAD DOS2019
# ============================================================

print("\nLoading DOS2019 training data...")

X_dos, y_dos = load_hdf5(
    DOS2019_TRAIN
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
# SELECT DOS SHORT FLOWS
# ============================================================

dos_lengths = get_flow_length(
    X_dos
)

dos_short_mask = (
    dos_lengths <= 2
)

X_dos_short = X_dos[
    dos_short_mask
]

y_dos_short = y_dos[
    dos_short_mask
]

print("\nDOS2019 SHORT FLOWS")
print(
    "Total:",
    len(X_dos_short)
)

print(
    "Benign:",
    int(np.sum(y_dos_short == 0))
)

print(
    "DDoS:",
    int(np.sum(y_dos_short == 1))
)


# ============================================================
# LOAD REAL BENIGN
# ============================================================

print("\nLoading real benign adaptation data...")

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
# SELECT REAL BENIGN SHORT FLOWS
# ============================================================

live_lengths = get_flow_length(
    X_live
)

live_short_mask = (
    live_lengths <= 2
)

X_live_short = X_live[
    live_short_mask
]

print("\nREAL BENIGN SHORT FLOWS")
print(
    "Total:",
    len(X_live_short)
)

print(
    "1 packet:",
    int(np.sum(live_lengths[live_short_mask] == 1))
)

print(
    "2 packets:",
    int(np.sum(live_lengths[live_short_mask] == 2))
)


# ============================================================
# BALANCED DATASET
# ============================================================

# DOS2019 benign
dos_benign = X_dos_short[
    y_dos_short == 0
]

# DOS2019 DDoS
dos_ddos = X_dos_short[
    y_dos_short == 1
]

# ------------------------------------------------------------
# Use equal numbers
# ------------------------------------------------------------

n_benign_dos = len(dos_benign)
n_benign_live = len(X_live_short)
n_ddos = len(dos_ddos)

n = min(
    n_benign_dos,
    n_benign_live,
    n_ddos
)

rng = np.random.RandomState(
    RANDOM_STATE
)

dos_benign = dos_benign[
    rng.choice(
        len(dos_benign),
        n,
        replace=False
    )
]

live_benign = X_live_short[
    rng.choice(
        len(X_live_short),
        n,
        replace=False
    )
]

dos_ddos = dos_ddos[
    rng.choice(
        len(dos_ddos),
        n,
        replace=False
    )
]


# ------------------------------------------------------------
# Combine
# ------------------------------------------------------------

X_final = np.concatenate(
    [
        dos_benign,
        live_benign,
        dos_ddos
    ],
    axis=0
)

y_final = np.concatenate(
    [
        np.zeros(n, dtype=int),
        np.zeros(n, dtype=int),
        np.ones(n, dtype=int)
    ]
)


print("\n" + "=" * 78)
print("SHORT-FLOW TRAINING DATASET")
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


# ============================================================
# FEATURE EXTRACTION
# ============================================================

print("\nExtracting short-flow features...")

X_features, feature_names = (
    extract_short_features(
        X_final
    )
)

print(
    "Feature matrix:",
    X_features.shape
)

print(
    "Features per sample:",
    X_features.shape[1]
)


if X_features.shape[1] != 66:
    raise RuntimeError(
        "Expected 66 features, got {}".format(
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
    random_state=RANDOM_STATE,
    class_weight="balanced",
    n_jobs=-1,
    max_features="sqrt"
)

model.fit(
    X_train,
    y_train
)


# ============================================================
# VALIDATION
# ============================================================

print("\nRunning validation...")

prob = model.predict_proba(
    X_val
)[:, 1]

pred = (
    prob >= THRESHOLD
).astype(int)


# ============================================================
# METRICS
# ============================================================

tn, fp, fn, tp = confusion_matrix(
    y_val,
    pred,
    labels=[0, 1]
).ravel()

accuracy = accuracy_score(
    y_val,
    pred
)

precision = precision_score(
    y_val,
    pred,
    zero_division=0
)

recall = recall_score(
    y_val,
    pred,
    zero_division=0
)

f1 = f1_score(
    y_val,
    pred,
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


print("\n" + "=" * 78)
print("SHORT-FLOW DETECTOR VALIDATION")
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

print("\nConfusion Matrix:")
print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 78)
print("TOP FEATURE IMPORTANCE")
print("=" * 78)

importance = model.feature_importances_

order = np.argsort(
    importance
)[::-1]

for rank, idx in enumerate(
    order[:30],
    start=1
):

    print(
        "{:02d}. {:30s} {:.6f}".format(
            rank,
            feature_names[idx],
            importance[idx]
        )
    )


# ============================================================
# SAVE MODEL
# ============================================================

os.makedirs(
    os.path.dirname(
        OUTPUT_MODEL
    ),
    exist_ok=True
)

model_package = {
    "model": model,
    "threshold": THRESHOLD,
    "max_flow_length": 2,
    "min_flow_length": 1,
    "feature_names": feature_names,
    "feature_count": len(feature_names),
    "random_state": RANDOM_STATE
}


print("\nSaving model...")

with open(
    OUTPUT_MODEL,
    "wb"
) as f:

    pickle.dump(
        model_package,
        f,
        protocol=4
    )


print(
    "File:",
    OUTPUT_MODEL
)


# ============================================================
# IMMEDIATE VERIFICATION
# ============================================================

print("\nVerifying saved pickle...")

with open(
    OUTPUT_MODEL,
    "rb"
) as f:

    test_package = pickle.load(f)


print(
    "Saved object type:",
    type(test_package).__name__
)

print(
    "Dictionary keys:",
    list(test_package.keys())
)

print(
    "Classifier type:",
    type(
        test_package["model"]
    ).__name__
)

print(
    "Feature count:",
    test_package["feature_count"]
)

print(
    "Threshold:",
    test_package["threshold"]
)


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 78)
print("MODEL SAVED AND VERIFIED SUCCESSFULLY")
print("=" * 78)