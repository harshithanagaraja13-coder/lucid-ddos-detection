import numpy as np
import h5py

DATASET = r".\sample-dataset\preprocessed\10t-10n-DOS2019-dataset-train.hdf5"
LIVE = r".\benign_live_samples.npz"


FEATURES = [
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


def load_dataset():
    f = h5py.File(DATASET, "r")

    X = np.array(f["set_x"][:])
    Y = np.array(f["set_y"][:])

    f.close()

    return X, Y


def load_live():
    data = np.load(LIVE, allow_pickle=True)

    X = data["X"]

    if "flows" in data:
        flows = data["flows"]
    else:
        flows = None

    return X, flows


def flow_length(X):
    return np.count_nonzero(
        np.sum(X, axis=2),
        axis=1
    )


def print_stats(name, X):

    print("\n" + "=" * 80)
    print(name)
    print("=" * 80)

    print("Samples:", len(X))

    for i, feature in enumerate(FEATURES):

        values = X[:, :, i]

        real_values = values[values != 0]

        if len(real_values) == 0:
            print(
                f"{feature:20s} "
                f"mean=0 min=0 max=0"
            )
            continue

        print(
            f"{feature:20s} "
            f"mean={np.mean(real_values):.8f} "
            f"std={np.std(real_values):.8f} "
            f"min={np.min(real_values):.8f} "
            f"max={np.max(real_values):.8f}"
        )


print("=" * 80)
print("DNS / SHORT FLOW FEATURE INVESTIGATION")
print("=" * 80)


# --------------------------------------------------
# DOS2019
# --------------------------------------------------

print("\nLoading DOS2019 training dataset...")

X, Y = load_dataset()

L = flow_length(X)

print("Dataset:", X.shape)
print("Labels:", Y.shape)


# --------------------------------------------------
# DOS2019 2-packet DDoS
# --------------------------------------------------

mask = (Y == 1) & (L == 2)

X_ddos_2 = X[mask]

print_stats(
    "DOS2019 DDoS - 2 PACKETS",
    X_ddos_2
)


# --------------------------------------------------
# DOS2019 2-packet benign
# --------------------------------------------------

mask = (Y == 0) & (L == 2)

X_benign_2 = X[mask]

print_stats(
    "DOS2019 BENIGN - 2 PACKETS",
    X_benign_2
)


# --------------------------------------------------
# REAL LIVE
# --------------------------------------------------

print("\nLoading real benign traffic...")

X_live, flows = load_live()

L_live = flow_length(X_live)

print("Live:", X_live.shape)


mask = L_live == 2

X_live_2 = X_live[mask]

print_stats(
    "REAL LIVE BENIGN - 2 PACKETS",
    X_live_2
)


# --------------------------------------------------
# Compare means
# --------------------------------------------------

print("\n")
print("=" * 80)
print("MEAN COMPARISON")
print("=" * 80)

print(
    f"{'Feature':20s}"
    f"{'DOS DDoS':>15s}"
    f"{'DOS Benign':>15s}"
    f"{'Live Benign':>15s}"
)

print("-" * 65)

for i, feature in enumerate(FEATURES):

    a = X_ddos_2[:, :, i]
    b = X_benign_2[:, :, i]
    c = X_live_2[:, :, i]

    print(
        f"{feature:20s}"
        f"{np.mean(a):15.8f}"
        f"{np.mean(b):15.8f}"
        f"{np.mean(c):15.8f}"
    )


# --------------------------------------------------
# Flow metadata
# --------------------------------------------------

if flows is not None:

    print("\n")
    print("=" * 80)
    print("LIVE 2-PACKET FLOWS")
    print("=" * 80)

    indices = np.where(L_live == 2)[0]

    for idx in indices:

        print(
            f"{idx:4d} | "
            f"{flows[idx]}"
        )


print("\n")
print("=" * 80)
print("INVESTIGATION COMPLETED")
print("=" * 80)