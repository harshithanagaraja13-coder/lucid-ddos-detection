import h5py
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = (
    r".\sample-dataset\preprocessed"
    r"\10t-10n-DOS2019-dataset-test.hdf5"
)

LIVE_PATH = "live_samples.npz"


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

print("=" * 80)
print("LUCID DISTRIBUTION SHIFT ANALYSIS")
print("=" * 80)


print("\nLoading DOS2019 dataset...")

with h5py.File(DATASET_PATH, "r") as f:

    X_dataset = np.array(
        f["set_x"][:],
        dtype=np.float32
    )


# ============================================================
# LOAD LIVE DATA
# ============================================================

print("Loading live samples...")

live_data = np.load(
    LIVE_PATH,
    allow_pickle=True
)

X_live = np.array(
    live_data["X"],
    dtype=np.float32
)


# ============================================================
# EXTRACT REAL PACKET ROWS
# ============================================================

dataset_rows = X_dataset[
    np.sum(X_dataset, axis=2) != 0
]

live_rows = X_live[
    np.sum(X_live, axis=2) != 0
]


print(
    "\nDOS2019 real packet rows:",
    len(dataset_rows)
)

print(
    "Live real packet rows:",
    len(live_rows)
)


# ============================================================
# HEADER
# ============================================================

print("\n")
print("=" * 80)
print("FEATURE DISTRIBUTION COMPARISON")
print("=" * 80)

print(
    f"{'Feature':<20}"
    f"{'Dataset Min':>14}"
    f"{'Dataset Max':>14}"
    f"{'Live Min':>14}"
    f"{'Live Max':>14}"
    f"{'Outside %':>14}"
)


# ============================================================
# ANALYZE EACH FEATURE
# ============================================================

for i, feature in enumerate(
    FEATURE_NAMES
):

    dataset_values = dataset_rows[:, i]

    live_values = live_rows[:, i]


    dataset_min = np.min(
        dataset_values
    )

    dataset_max = np.max(
        dataset_values
    )


    live_min = np.min(
        live_values
    )

    live_max = np.max(
        live_values
    )


    # --------------------------------------------------------
    # Count live values outside dataset range
    # --------------------------------------------------------

    outside = (
        (live_values < dataset_min) |
        (live_values > dataset_max)
    )


    outside_percentage = (
        np.sum(outside)
        / len(live_values)
        * 100
    )


    print(
        f"{feature:<20}"
        f"{dataset_min:>14.6f}"
        f"{dataset_max:>14.6f}"
        f"{live_min:>14.6f}"
        f"{live_max:>14.6f}"
        f"{outside_percentage:>13.2f}%"
    )


# ============================================================
# MEAN COMPARISON
# ============================================================

print("\n")
print("=" * 80)
print("FEATURE MEAN COMPARISON")
print("=" * 80)

print(
    f"{'Feature':<20}"
    f"{'Dataset Mean':>18}"
    f"{'Live Mean':>18}"
    f"{'Difference':>18}"
)


for i, feature in enumerate(
    FEATURE_NAMES
):

    dataset_mean = np.mean(
        dataset_rows[:, i]
    )

    live_mean = np.mean(
        live_rows[:, i]
    )

    difference = (
        live_mean - dataset_mean
    )


    print(
        f"{feature:<20}"
        f"{dataset_mean:>18.6f}"
        f"{live_mean:>18.6f}"
        f"{difference:>18.6f}"
    )


# ============================================================
# COMPLETE
# ============================================================

print("\n")
print("=" * 80)
print("DISTRIBUTION SHIFT ANALYSIS COMPLETED")
print("=" * 80)