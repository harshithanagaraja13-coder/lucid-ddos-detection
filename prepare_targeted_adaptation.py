import numpy as np
import h5py


SEED = 42

DOS2019_TRAIN = (
    r".\sample-dataset\preprocessed"
    r"\10t-10n-DOS2019-dataset-train.hdf5"
)

LIVE_ADAPTATION = r".\live_benign_adaptation.npz"

OUTPUT = r".\targeted_adaptation_dataset.npz"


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


rng = np.random.default_rng(SEED)


def load_hdf5(path):

    f = h5py.File(path, "r")

    X = np.array(
        f["set_x"][:],
        dtype=np.float32
    )

    Y = np.array(
        f["set_y"][:],
        dtype=np.int32
    )

    f.close()

    return X, Y


def flow_lengths(X):

    return np.count_nonzero(
        np.sum(X, axis=2),
        axis=1
    )


def select_random(X, n):

    if len(X) <= n:
        return X

    idx = rng.choice(
        len(X),
        size=n,
        replace=False
    )

    return X[idx]


print("=" * 75)
print("TARGETED LUCID ADAPTATION DATASET")
print("=" * 75)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading DOS2019 training data...")

X_dos, Y_dos = load_hdf5(
    DOS2019_TRAIN
)

L_dos = flow_lengths(X_dos)

print("DOS2019:", X_dos.shape)


print("\nLoading real benign adaptation data...")

live = np.load(
    LIVE_ADAPTATION,
    allow_pickle=True
)

X_live = np.asarray(
    live["X"],
    dtype=np.float32
)

L_live = flow_lengths(X_live)

print("Live benign:", X_live.shape)


# ============================================================
# TARGET FLOW LENGTHS
# ============================================================

target_lengths = [
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    10
]


# Number of samples per category
# We deliberately emphasize short flows.

samples_per_length = {
    1: 11,
    2: 26,
    3: 10,
    4: 6,
    5: 1,
    6: 1,
    7: 1,
    8: 1,
    10: 7
}


# ============================================================
# COLLECT REAL BENIGN
# ============================================================

real_benign_parts = []

print("\nREAL BENIGN SELECTION")
print("-" * 75)

for length in target_lengths:

    mask = L_live == length

    available = X_live[mask]

    requested = samples_per_length.get(
        length,
        0
    )

    selected = select_random(
        available,
        requested
    )

    if len(selected) > 0:

        real_benign_parts.append(
            selected
        )

    print(
        "Length {:>2}: available={:<3} selected={}".format(
            length,
            len(available),
            len(selected)
        )
    )


X_real_benign = np.concatenate(
    real_benign_parts,
    axis=0
)


# ============================================================
# COLLECT DDOS
# ============================================================

ddos_parts = []

print("\nDOS2019 DDOS SELECTION")
print("-" * 75)


# Match the real-benign flow distribution.

for length in target_lengths:

    mask = (
        (Y_dos == 1) &
        (L_dos == length)
    )

    available = X_dos[mask]

    requested = samples_per_length.get(
        length,
        0
    )

    selected = select_random(
        available,
        requested
    )

    if len(selected) > 0:

        ddos_parts.append(
            selected
        )

    print(
        "Length {:>2}: available={:<4} selected={}".format(
            length,
            len(available),
            len(selected)
        )
    )


X_ddos = np.concatenate(
    ddos_parts,
    axis=0
)


# ============================================================
# DOS2019 BENIGN
# ============================================================

# We also include some original benign examples so that
# adaptation does not completely forget the original domain.

original_benign_count = len(
    X_real_benign
)

X_original_benign = select_random(
    X_dos[Y_dos == 0],
    original_benign_count
)


# ============================================================
# BUILD DATASET
# ============================================================

X_final = np.concatenate(
    [
        X_real_benign,
        X_ddos,
        X_original_benign
    ],
    axis=0
)

Y_final = np.concatenate(
    [
        np.zeros(
            len(X_real_benign),
            dtype=np.int32
        ),

        np.ones(
            len(X_ddos),
            dtype=np.int32
        ),

        np.zeros(
            len(X_original_benign),
            dtype=np.int32
        )
    ]
)


# ============================================================
# SHUFFLE
# ============================================================

indices = rng.permutation(
    len(X_final)
)

X_final = X_final[
    indices
]

Y_final = Y_final[
    indices
]


# ============================================================
# SAVE
# ============================================================

np.savez(
    OUTPUT,
    X=X_final,
    Y=Y_final
)


# ============================================================
# SUMMARY
# ============================================================

print("\n")
print("=" * 75)
print("TARGETED ADAPTATION DATASET CREATED")
print("=" * 75)

print(
    "Final X:",
    X_final.shape
)

print(
    "Final Y:",
    Y_final.shape
)

print(
    "\nBENIGN:",
    np.sum(Y_final == 0)
)

print(
    "DDOS:",
    np.sum(Y_final == 1)
)

print(
    "\nComposition:"
)

print(
    "Real benign:",
    len(X_real_benign)
)

print(
    "DOS2019 DDoS:",
    len(X_ddos)
)

print(
    "DOS2019 benign:",
    len(X_original_benign)
)


# ============================================================
# FLOW DISTRIBUTION
# ============================================================

L_final = flow_lengths(
    X_final
)

print("\nFLOW LENGTH DISTRIBUTION")
print("-" * 75)

for length in sorted(
    np.unique(L_final)
):

    total = np.sum(
        L_final == length
    )

    benign = np.sum(
        (L_final == length) &
        (Y_final == 0)
    )

    ddos = np.sum(
        (L_final == length) &
        (Y_final == 1)
    )

    print(
        "Length {:>2}: total={:<3} benign={:<3} ddos={:<3}".format(
            length,
            total,
            benign,
            ddos
        )
    )


print("\n")
print("=" * 75)
print("COMPLETED")
print("=" * 75)