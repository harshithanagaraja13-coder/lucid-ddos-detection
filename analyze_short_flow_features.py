import h5py
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.inspection import permutation_importance

DOS2019 = r".\sample-dataset\preprocessed\10t-10n-DOS2019-dataset-train.hdf5"
LIVE_BENIGN = r".\live_benign_adaptation.npz"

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


def load_dos2019():

    with h5py.File(DOS2019, "r") as f:
        X = np.array(f["set_x"][:]).astype(np.float32)
        y = np.array(f["set_y"][:]).astype(np.int32)

    return X, y


def load_live():

    data = np.load(LIVE_BENIGN)

    if "X" in data:
        X = data["X"]
    elif "samples" in data:
        X = data["samples"]
    else:
        X = data[list(data.keys())[0]]

    return X.astype(np.float32)


def flow_lengths(X):

    return np.count_nonzero(
        np.sum(np.abs(X), axis=2),
        axis=1
    )


def extract_short_features(X):

    lengths = flow_lengths(X)

    # We specifically investigate 2-packet flows.
    result = []

    for sample in X:

        real_rows = sample[
            np.sum(np.abs(sample), axis=1) != 0
        ]

        # Keep first two real packets.
        if len(real_rows) >= 2:
            packets = real_rows[:2]

        elif len(real_rows) == 1:
            packets = np.vstack([
                real_rows[0],
                np.zeros(11)
            ])

        else:
            packets = np.zeros((2, 11))

        features = []

        # Packet 1 features
        features.extend(packets[0])

        # Packet 2 features
        features.extend(packets[1])

        # Flow-level differences
        features.extend(
            np.abs(packets[1] - packets[0])
        )

        # Flow-level means
        features.extend(
            np.mean(packets, axis=0)
        )

        result.append(features)

    return np.array(result)


def print_feature_statistics(name, X):

    print()
    print("=" * 80)
    print(name)
    print("=" * 80)

    for i, feature in enumerate(FEATURE_NAMES):

        values = X[:, :, i]

        print(
            f"{feature:<20}"
            f"mean={np.mean(values):.8f} "
            f"std={np.std(values):.8f} "
            f"min={np.min(values):.8f} "
            f"max={np.max(values):.8f}"
        )


def main():

    print("=" * 80)
    print("2-PACKET FLOW FEATURE SEPARABILITY ANALYSIS")
    print("=" * 80)

    # --------------------------------------------------------
    # Load DOS2019
    # --------------------------------------------------------

    print()
    print("Loading DOS2019 training dataset...")

    dos_X, dos_y = load_dos2019()

    lengths = flow_lengths(dos_X)

    dos_ddos = dos_X[
        (lengths == 2) & (dos_y == 1)
    ]

    dos_benign = dos_X[
        (lengths == 2) & (dos_y == 0)
    ]

    print(
        "DOS2019 2-packet DDoS:",
        dos_ddos.shape
    )

    print(
        "DOS2019 2-packet benign:",
        dos_benign.shape
    )

    # --------------------------------------------------------
    # Load real benign
    # --------------------------------------------------------

    print()
    print("Loading real benign adaptation traffic...")

    live_X = load_live()

    live_lengths = flow_lengths(live_X)

    live_benign = live_X[
        live_lengths == 2
    ]

    print(
        "Real benign 2-packet:",
        live_benign.shape
    )

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    print_feature_statistics(
        "DOS2019 2-PACKET DDOS",
        dos_ddos
    )

    print_feature_statistics(
        "DOS2019 2-PACKET BENIGN",
        dos_benign
    )

    print_feature_statistics(
        "REAL LIVE 2-PACKET BENIGN",
        live_benign
    )

    # --------------------------------------------------------
    # Main comparison
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("MEAN COMPARISON")
    print("=" * 80)

    print(
        f"{'Feature':<20}"
        f"{'DOS DDoS':<16}"
        f"{'DOS Benign':<16}"
        f"{'Live Benign':<16}"
    )

    print("-" * 68)

    for i, feature in enumerate(FEATURE_NAMES):

        ddos_mean = np.mean(
            dos_ddos[:, :, i]
        )

        benign_mean = np.mean(
            dos_benign[:, :, i]
        )

        live_mean = np.mean(
            live_benign[:, :, i]
        )

        print(
            f"{feature:<20}"
            f"{ddos_mean:<16.8f}"
            f"{benign_mean:<16.8f}"
            f"{live_mean:<16.8f}"
        )

    # --------------------------------------------------------
    # Difference: live benign vs DOS DDoS
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("LIVE BENIGN vs DOS DDOS DIFFERENCE")
    print("=" * 80)

    differences = []

    for i, feature in enumerate(FEATURE_NAMES):

        ddos_mean = np.mean(
            dos_ddos[:, :, i]
        )

        live_mean = np.mean(
            live_benign[:, :, i]
        )

        diff = abs(
            live_mean - ddos_mean
        )

        differences.append(
            (feature, diff)
        )

    differences.sort(
        key=lambda x: x[1],
        reverse=True
    )

    print(
        f"{'Rank':<8}"
        f"{'Feature':<22}"
        f"{'Absolute Mean Difference':<25}"
    )

    print("-" * 55)

    for rank, (feature, diff) in enumerate(
        differences,
        1
    ):

        print(
            f"{rank:<8}"
            f"{feature:<22}"
            f"{diff:<25.10f}"
        )

    # --------------------------------------------------------
    # Machine-learning separability test
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("2-PACKET CLASSIFIER SEPARABILITY TEST")
    print("=" * 80)

    # Use equal numbers.
    n = min(
        len(dos_ddos),
        len(live_benign)
    )

    rng = np.random.default_rng(42)

    ddos_idx = rng.choice(
        len(dos_ddos),
        n,
        replace=False
    )

    benign_idx = rng.choice(
        len(live_benign),
        n,
        replace=False
    )

    X_ddos = dos_ddos[ddos_idx]
    X_benign = live_benign[benign_idx]

    X_combined = np.concatenate(
        [
            X_ddos,
            X_benign
        ],
        axis=0
    )

    y_combined = np.concatenate(
        [
            np.ones(n),
            np.zeros(n)
        ]
    )

    X_features = extract_short_features(
        X_combined
    )

    # Shuffle.
    indices = rng.permutation(
        len(X_features)
    )

    X_features = X_features[indices]
    y_combined = y_combined[indices]

    split = int(
        len(X_features) * 0.70
    )

    X_train = X_features[:split]
    X_test = X_features[split:]

    y_train = y_combined[:split]
    y_test = y_combined[split:]

    print()
    print("Training Random Forest...")
    
    clf = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
        max_depth=8
    )

    clf.fit(
        X_train,
        y_train
    )

    pred = clf.predict(
        X_test
    )

    print()
    print("2-packet separability performance:")

    print(
        f"Accuracy  : "
        f"{accuracy_score(y_test, pred) * 100:.2f}%"
    )

    print(
        f"Precision : "
        f"{precision_score(y_test, pred, zero_division=0) * 100:.2f}%"
    )

    print(
        f"Recall    : "
        f"{recall_score(y_test, pred, zero_division=0) * 100:.2f}%"
    )

    print(
        f"F1 Score  : "
        f"{f1_score(y_test, pred, zero_division=0) * 100:.2f}%"
    )

    # --------------------------------------------------------
    # Feature importance
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("FEATURE IMPORTANCE")
    print("=" * 80)

    importance = clf.feature_importances_

    feature_labels = []

    for packet in ["P1", "P2"]:

        for feature in FEATURE_NAMES:

            feature_labels.append(
                packet + "_" + feature
            )

    for feature in FEATURE_NAMES:

        feature_labels.append(
            "DIFF_" + feature
        )

    for feature in FEATURE_NAMES:

        feature_labels.append(
            "MEAN_" + feature
        )

    ranking = sorted(
        zip(
            feature_labels,
            importance
        ),
        key=lambda x: x[1],
        reverse=True
    )

    print(
        f"{'Rank':<8}"
        f"{'Feature':<30}"
        f"{'Importance':<15}"
    )

    print("-" * 53)

    for rank, (feature, value) in enumerate(
        ranking[:30],
        1
    ):

        print(
            f"{rank:<8}"
            f"{feature:<30}"
            f"{value:<15.6f}"
        )

    # --------------------------------------------------------
    # Final conclusion
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("ANALYSIS COMPLETED")
    print("=" * 80)

    print()
    print(
        "This analysis determines whether a dedicated "
        "2-packet detector can separate real benign "
        "traffic from DOS2019 DDoS traffic."
    )


if __name__ == "__main__":
    main()