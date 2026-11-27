import numpy as np
import h5py


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = (
    r".\sample-dataset\preprocessed"
    r"\10t-10n-DOS2019-dataset-test.hdf5"
)

LIVE_PATH = "benign_live_samples.npz"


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
# LOAD DOS2019
# ============================================================

print("=" * 75)
print("SHORT-FLOW FEATURE COMPARISON")
print("=" * 75)

print("\nLoading DOS2019...")

with h5py.File(
    DATASET_PATH,
    "r"
) as f:

    X_dataset = np.array(
        f["set_x"][:],
        dtype=np.float32
    )

    Y_dataset = np.array(
        f["set_y"][:],
        dtype=np.int32
    )


# ============================================================
# LOAD LIVE
# ============================================================

print("Loading live benign traffic...")

live_data = np.load(
    LIVE_PATH,
    allow_pickle=True
)

X_live = np.array(
    live_data["X"],
    dtype=np.float32
)


# ============================================================
# FLOW LENGTHS
# ============================================================

dataset_lengths = np.count_nonzero(
    np.sum(
        X_dataset,
        axis=2
    ),
    axis=1
)

live_lengths = np.count_nonzero(
    np.sum(
        X_live,
        axis=2
    ),
    axis=1
)


# ============================================================
# DATASET GROUPS
# ============================================================

dataset_short = (
    dataset_lengths <= 4
)

dataset_ddos = (
    dataset_short &
    (Y_dataset == 1)
)

dataset_benign = (
    dataset_short &
    (Y_dataset == 0)
)

live_short = (
    live_lengths <= 4
)


print("\n")
print("=" * 75)
print("SAMPLE COUNTS")
print("=" * 75)

print(
    "DOS2019 short DDoS:",
    np.sum(dataset_ddos)
)

print(
    "DOS2019 short benign:",
    np.sum(dataset_benign)
)

print(
    "Live short benign:",
    np.sum(live_short)
)


# ============================================================
# FUNCTION
# ============================================================

def feature_statistics(
    X,
    name
):

    print("\n")
    print("=" * 75)

    print(
        name
    )

    print("=" * 75)

    print(
        f"{'Feature':<20}"
        f"{'Mean':<15}"
        f"{'Std':<15}"
        f"{'Min':<15}"
        f"{'Max':<15}"
    )

    for i, feature in enumerate(
        FEATURE_NAMES
    ):

        values = X[:, :, i]

        # Ignore padding
        values = values[
            values != 0
        ]

        if len(values) == 0:

            print(
                f"{feature:<20}"
                f"{'0':<15}"
                f"{'0':<15}"
                f"{'0':<15}"
                f"{'0':<15}"
            )

            continue

        print(
            f"{feature:<20}"
            f"{np.mean(values):<15.6f}"
            f"{np.std(values):<15.6f}"
            f"{np.min(values):<15.6f}"
            f"{np.max(values):<15.6f}"
        )


# ============================================================
# STATISTICS
# ============================================================

feature_statistics(
    X_dataset[dataset_ddos],
    "DOS2019 SHORT DDOS"
)

feature_statistics(
    X_dataset[dataset_benign],
    "DOS2019 SHORT BENIGN"
)

feature_statistics(
    X_live[live_short],
    "REAL LIVE SHORT BENIGN"
)


# ============================================================
# MEAN COMPARISON
# ============================================================

print("\n")
print("=" * 75)
print("MEAN FEATURE COMPARISON")
print("=" * 75)

print(
    f"{'Feature':<20}"
    f"{'DOS DDoS':<15}"
    f"{'DOS Benign':<15}"
    f"{'Live Benign':<15}"
)


for i, feature in enumerate(
    FEATURE_NAMES
):

    ddos_values = (
        X_dataset[dataset_ddos, :, i]
    )

    benign_values = (
        X_dataset[dataset_benign, :, i]
    )

    live_values = (
        X_live[live_short, :, i]
    )

    ddos_values = (
        ddos_values[
            ddos_values != 0
        ]
    )

    benign_values = (
        benign_values[
            benign_values != 0
        ]
    )

    live_values = (
        live_values[
            live_values != 0
        ]
    )

    ddos_mean = (
        np.mean(ddos_values)
        if len(ddos_values) > 0
        else 0
    )

    benign_mean = (
        np.mean(benign_values)
        if len(benign_values) > 0
        else 0
    )

    live_mean = (
        np.mean(live_values)
        if len(live_values) > 0
        else 0
    )

    print(
        f"{feature:<20}"
        f"{ddos_mean:<15.6f}"
        f"{benign_mean:<15.6f}"
        f"{live_mean:<15.6f}"
    )


# ============================================================
# FLOW LENGTH DISTRIBUTION
# ============================================================

print("\n")
print("=" * 75)
print("SHORT FLOW LENGTH DISTRIBUTION")
print("=" * 75)


for length in [1, 2, 3, 4]:

    dos_ddos_count = np.sum(
        dataset_ddos &
        (dataset_lengths == length)
    )

    dos_benign_count = np.sum(
        dataset_benign &
        (dataset_lengths == length)
    )

    live_count = np.sum(
        live_short &
        (live_lengths == length)
    )

    print(
        f"{length} packet(s): "
        f"DOS2019 DDoS={dos_ddos_count}, "
        f"DOS2019 Benign={dos_benign_count}, "
        f"Live Benign={live_count}"
    )


# ============================================================
# COMPLETE
# ============================================================

print("\n")
print("=" * 75)
print("COMPARISON COMPLETED")
print("=" * 75)