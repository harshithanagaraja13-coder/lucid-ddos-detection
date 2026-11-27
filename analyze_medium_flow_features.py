import h5py
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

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


def get_flow_lengths(X):
    return np.count_nonzero(
        np.sum(X, axis=2),
        axis=1
    )


def load_dos2019():

    path = (
        r".\sample-dataset\preprocessed"
        r"\10t-10n-DOS2019-dataset-train.hdf5"
    )

    with h5py.File(path, "r") as f:

        X = np.array(
            f["set_x"][:],
            dtype=np.float32
        )

        Y = np.array(
            f["set_y"][:],
            dtype=np.int32
        )

    return X, Y


def load_live():

    data = np.load(
        r".\live_benign_adaptation.npz",
        allow_pickle=True
    )

    return np.array(
        data["X"],
        dtype=np.float32
    )


def stats(name, X):

    print("\n" + "=" * 80)
    print(name)
    print("=" * 80)

    print("Samples:", len(X))

    for i, feature in enumerate(FEATURE_NAMES):

        values = X[:, :, i]

        print(
            "{:<20} mean={:.8f} std={:.8f} "
            "min={:.8f} max={:.8f}".format(
                feature,
                np.mean(values),
                np.std(values),
                np.min(values),
                np.max(values)
            )
        )


def extract_medium_features(X):

    output = []

    for sample in X:

        mask = np.any(
            sample != 0,
            axis=1
        )

        packets = sample[mask]

        if len(packets) == 0:
            packets = np.zeros(
                (1, 11),
                dtype=np.float32
            )

        p1 = packets[0]

        p2 = (
            packets[1]
            if len(packets) >= 2
            else np.zeros(11)
        )

        p3 = (
            packets[2]
            if len(packets) >= 3
            else np.zeros(11)
        )

        plast = packets[-1]

        mean = np.mean(
            packets,
            axis=0
        )

        std = np.std(
            packets,
            axis=0
        )

        diff12 = p2 - p1
        diff23 = p3 - p2

        row = np.concatenate([
            p1,
            p2,
            p3,
            plast,
            mean,
            std,
            diff12,
            diff23
        ])

        output.append(row)

    return np.asarray(
        output,
        dtype=np.float32
    )


print("=" * 80)
print("3–4 PACKET FLOW FEATURE SEPARABILITY ANALYSIS")
print("=" * 80)


# ============================================================
# LOAD DOS2019
# ============================================================

print("\nLoading DOS2019 training dataset...")

X_dos, Y_dos = load_dos2019()

lengths_dos = get_flow_lengths(
    X_dos
)


# ============================================================
# SELECT 3–4 PACKET FLOWS
# ============================================================

medium_mask = (
    (lengths_dos >= 3) &
    (lengths_dos <= 4)
)

X_medium = X_dos[
    medium_mask
]

Y_medium = Y_dos[
    medium_mask
]

print(
    "\nDOS2019 3–4 packet flows:",
    X_medium.shape
)

print(
    "Benign:",
    np.sum(Y_medium == 0)
)

print(
    "DDoS:",
    np.sum(Y_medium == 1)
)


X_dos_benign = X_medium[
    Y_medium == 0
]

X_dos_ddos = X_medium[
    Y_medium == 1
]


# ============================================================
# LOAD LIVE BENIGN
# ============================================================

print("\nLoading real benign adaptation traffic...")

X_live = load_live()

lengths_live = get_flow_lengths(
    X_live
)

live_medium_mask = (
    (lengths_live >= 3) &
    (lengths_live <= 4)
)

X_live_medium = X_live[
    live_medium_mask
]

print(
    "Real benign 3–4 packet flows:",
    X_live_medium.shape
)

print(
    "3 packets:",
    np.sum(lengths_live == 3)
)

print(
    "4 packets:",
    np.sum(lengths_live == 4)
)


# ============================================================
# STATISTICS
# ============================================================

stats(
    "DOS2019 3–4 PACKET DDOS",
    X_dos_ddos
)

stats(
    "DOS2019 3–4 PACKET BENIGN",
    X_dos_benign
)

stats(
    "REAL LIVE 3–4 PACKET BENIGN",
    X_live_medium
)


# ============================================================
# MEAN COMPARISON
# ============================================================

print("\n" + "=" * 80)
print("MEAN FEATURE COMPARISON")
print("=" * 80)

print(
    "{:<20} {:>15} {:>15} {:>15}".format(
        "Feature",
        "DOS DDoS",
        "DOS Benign",
        "Live Benign"
    )
)

print("-" * 70)

for i, feature in enumerate(FEATURE_NAMES):

    ddos_mean = np.mean(
        X_dos_ddos[:, :, i]
    )

    dos_benign_mean = np.mean(
        X_dos_benign[:, :, i]
    )

    live_mean = np.mean(
        X_live_medium[:, :, i]
    )

    print(
        "{:<20} {:>15.8f} {:>15.8f} {:>15.8f}".format(
            feature,
            ddos_mean,
            dos_benign_mean,
            live_mean
        )
    )


# ============================================================
# LIVE BENIGN VS DDOS DIFFERENCE
# ============================================================

print("\n" + "=" * 80)
print("LIVE BENIGN vs DOS DDOS DIFFERENCE")
print("=" * 80)

differences = []

for i, feature in enumerate(FEATURE_NAMES):

    ddos_mean = np.mean(
        X_dos_ddos[:, :, i]
    )

    live_mean = np.mean(
        X_live_medium[:, :, i]
    )

    difference = abs(
        live_mean - ddos_mean
    )

    differences.append(
        (feature, difference)
    )

differences.sort(
    key=lambda x: x[1],
    reverse=True
)

print(
    "{:<8} {:<25} {:>20}".format(
        "Rank",
        "Feature",
        "Absolute Difference"
    )
)

print("-" * 60)

for rank, (feature, value) in enumerate(
    differences,
    start=1
):

    print(
        "{:<8} {:<25} {:>20.10f}".format(
            rank,
            feature,
            value
        )
    )


# ============================================================
# RANDOM FOREST SEPARABILITY
# ============================================================

print("\n" + "=" * 80)
print("3–4 PACKET CLASSIFIER SEPARABILITY TEST")
print("=" * 80)

# Use equal amounts of real benign and DDoS
n = min(
    len(X_live_medium),
    len(X_dos_ddos)
)

if n < 10:

    print(
        "\nNot enough real benign 3–4 packet samples."
    )

    print(
        "Analysis completed without classifier test."
    )

    raise SystemExit


rng = np.random.RandomState(42)

live_indices = rng.choice(
    len(X_live_medium),
    n,
    replace=False
)

ddos_indices = rng.choice(
    len(X_dos_ddos),
    n,
    replace=False
)

X_benign_selected = X_live_medium[
    live_indices
]

X_ddos_selected = X_dos_ddos[
    ddos_indices
]

X_classifier = np.concatenate([
    X_benign_selected,
    X_ddos_selected
])

Y_classifier = np.concatenate([
    np.zeros(n, dtype=np.int32),
    np.ones(n, dtype=np.int32)
])


features = extract_medium_features(
    X_classifier
)

print(
    "\nFeature matrix:",
    features.shape
)

X_train, X_val, y_train, y_val = train_test_split(
    features,
    Y_classifier,
    test_size=0.25,
    random_state=42,
    stratify=Y_classifier
)


print("\nTraining Random Forest...")

rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

rf.fit(
    X_train,
    y_train
)


pred = rf.predict(
    X_val
)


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


print("\n3–4 packet separability performance:")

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


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

feature_names = []

for prefix in [
    "P1",
    "P2",
    "P3",
    "PLAST",
    "MEAN",
    "STD",
    "DIFF12",
    "DIFF23"
]:

    for feature in FEATURE_NAMES:

        feature_names.append(
            prefix + "_" + feature
        )


importance = list(
    zip(
        feature_names,
        rf.feature_importances_
    )
)

importance.sort(
    key=lambda x: x[1],
    reverse=True
)

print("\n" + "=" * 80)
print("TOP FEATURE IMPORTANCE")
print("=" * 80)

print(
    "{:<8} {:<35} {:>15}".format(
        "Rank",
        "Feature",
        "Importance"
    )
)

print("-" * 65)

for rank, (name, value) in enumerate(
    importance[:30],
    start=1
):

    print(
        "{:<8} {:<35} {:>15.6f}".format(
            rank,
            name,
            value
        )
    )


print("\n" + "=" * 80)
print("ANALYSIS COMPLETED")
print("=" * 80)

print(
    "\nThis analysis determines whether a dedicated"
)

print(
    "3–4 packet detector is justified."
)