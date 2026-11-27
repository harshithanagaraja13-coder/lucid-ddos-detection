import h5py
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = (
    r".\sample-dataset\preprocessed"
    r"\10t-10n-DOS2019-dataset-test.hdf5"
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


# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 75)
print("DOS2019 DATASET FEATURE STATISTICS")
print("=" * 75)

print("\nLoading dataset...")

with h5py.File(DATASET_PATH, "r") as f:

    X = np.array(
        f["set_x"][:],
        dtype=np.float64
    )

    Y = np.array(
        f["set_y"][:]
    )


print("Dataset shape:", X.shape)
print("Labels shape:", Y.shape)


# ============================================================
# REMOVE PADDING
# ============================================================

# A packet row is considered real when at least one
# feature is non-zero.

packet_mask = np.sum(
    X,
    axis=2
) != 0


real_packets = X[
    packet_mask
]


print(
    "Real packet rows:",
    len(real_packets)
)


# ============================================================
# FEATURE STATISTICS
# ============================================================

print("\n")
print("=" * 75)
print("FEATURE STATISTICS")
print("=" * 75)

print(
    f"{'Feature':<20}"
    f"{'Min':>15}"
    f"{'Max':>15}"
    f"{'Mean':>15}"
    f"{'Std':>15}"
)


for i, name in enumerate(
    FEATURE_NAMES
):

    values = real_packets[:, i]

    print(
        f"{name:<20}"
        f"{np.min(values):>15.6f}"
        f"{np.max(values):>15.6f}"
        f"{np.mean(values):>15.6f}"
        f"{np.std(values):>15.6f}"
    )


# ============================================================
# LABEL-SPECIFIC STATISTICS
# ============================================================

print("\n")
print("=" * 75)
print("BENIGN vs DDOS FEATURE MEANS")
print("=" * 75)

print(
    f"{'Feature':<20}"
    f"{'BENIGN':>20}"
    f"{'DDOS':>20}"
)


for i, name in enumerate(
    FEATURE_NAMES
):

    benign_values = X[
        Y == 0,
        :,
        i
    ]

    ddos_values = X[
        Y == 1,
        :,
        i
    ]


    # Ignore padding
    benign_values = (
        benign_values[
            benign_values != 0
        ]
    )

    ddos_values = (
        ddos_values[
            ddos_values != 0
        ]
    )


    benign_mean = (
        np.mean(benign_values)
        if len(benign_values) > 0
        else 0
    )

    ddos_mean = (
        np.mean(ddos_values)
        if len(ddos_values) > 0
        else 0
    )


    print(
        f"{name:<20}"
        f"{benign_mean:>20.6f}"
        f"{ddos_mean:>20.6f}"
    )


# ============================================================
# COMPLETE
# ============================================================

print("\n")
print("=" * 75)
print("DATASET ANALYSIS COMPLETED")
print("=" * 75)