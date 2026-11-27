import h5py
import numpy as np

from tensorflow.keras.models import load_model


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = (
    r".\sample-dataset\preprocessed"
    r"\10t-10n-DOS2019-dataset-test.hdf5"
)

MODEL_PATH = (
    r".\output\10t-10n-DOS2019-LUCID.h5"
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
# LOAD DATA
# ============================================================

print("=" * 75)
print("LIVE TRAFFIC vs DOS2019 DATASET")
print("=" * 75)


print("\nLoading DOS2019 test dataset...")

with h5py.File(DATASET_PATH, "r") as f:

    X_dataset = np.array(
        f["set_x"][:],
        dtype=np.float32
    )

    Y_dataset = np.array(
        f["set_y"][:],
        dtype=np.int32
    )


print(
    "Dataset shape:",
    X_dataset.shape
)


print("\nLoading live samples...")

live_data = np.load(
    LIVE_PATH,
    allow_pickle=True
)

X_live = live_data["X"]

live_keys = live_data["keys"]


print(
    "Live sample shape:",
    X_live.shape
)


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading LUCID model...")

model = load_model(
    MODEL_PATH
)

print("Model loaded.")


# ============================================================
# PREDICT LIVE SAMPLES
# ============================================================

X_live_model = np.expand_dims(
    X_live,
    axis=3
)


live_probabilities = np.squeeze(
    model.predict(
        X_live_model,
        batch_size=2048,
        verbose=0
    )
)


# ============================================================
# DISTANCE FUNCTION
# ============================================================

def euclidean_distance(a, b):

    return np.sqrt(
        np.sum(
            (a - b) ** 2
        )
    )


# ============================================================
# FIND NEAREST DATASET SAMPLES
# ============================================================

print("\n")
print("=" * 75)
print("NEAREST DATASET SAMPLES")
print("=" * 75)


for live_index in range(
    len(X_live)
):

    live_sample = X_live[
        live_index
    ]


    # --------------------------------------------------------
    # Calculate distance to every dataset sample
    # --------------------------------------------------------

    distances = np.array([
        euclidean_distance(
            live_sample,
            dataset_sample
        )
        for dataset_sample in X_dataset
    ])


    nearest_indices = np.argsort(
        distances
    )[:10]


    # --------------------------------------------------------
    # Live prediction
    # --------------------------------------------------------

    probability = float(
        live_probabilities[
            live_index
        ]
    )


    prediction = (
        "DDOS"
        if probability > 0.5
        else "BENIGN"
    )


    print("\n")
    print("-" * 75)

    print(
        f"LIVE FLOW {live_index + 1}"
    )

    print(
        "Flow:",
        live_keys[live_index]
    )

    print(
        "Model probability:",
        f"{probability:.6f}"
    )

    print(
        "Model prediction:",
        prediction
    )


    # --------------------------------------------------------
    # Nearest neighbours
    # --------------------------------------------------------

    print(
        "\n10 nearest DOS2019 samples:"
    )

    print(
        f"{'Rank':<8}"
        f"{'Dataset index':<16}"
        f"{'Distance':<16}"
        f"{'Label':<12}"
    )


    for rank, dataset_index in enumerate(
        nearest_indices,
        start=1
    ):

        label = (
            "DDOS"
            if Y_dataset[dataset_index] == 1
            else "BENIGN"
        )


        print(
            f"{rank:<8}"
            f"{dataset_index:<16}"
            f"{distances[dataset_index]:<16.6f}"
            f"{label:<12}"
        )


    # --------------------------------------------------------
    # Neighbour statistics
    # --------------------------------------------------------

    nearest_labels = (
        Y_dataset[
            nearest_indices
        ]
    )


    benign_neighbours = np.sum(
        nearest_labels == 0
    )

    ddos_neighbours = np.sum(
        nearest_labels == 1
    )


    print(
        "\nNearest-neighbour distribution:"
    )

    print(
        "Benign:",
        benign_neighbours
    )

    print(
        "DDoS:",
        ddos_neighbours
    )


# ============================================================
# FEATURE-WISE COMPARISON
# ============================================================

print("\n")
print("=" * 75)
print("LIVE FEATURE MEANS")
print("=" * 75)


live_real_rows = X_live[
    np.sum(X_live, axis=2) != 0
]


for i, feature_name in enumerate(
    FEATURE_NAMES
):

    values = live_real_rows[
        :, i
    ]

    print(
        f"{feature_name:<20}"
        f"Mean: {np.mean(values):.6f}  "
        f"Min: {np.min(values):.6f}  "
        f"Max: {np.max(values):.6f}"
    )


# ============================================================
# COMPLETE
# ============================================================

print("\n")
print("=" * 75)
print("COMPARISON COMPLETED")
print("=" * 75)