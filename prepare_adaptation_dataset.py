import numpy as np
import h5py


# ============================================================
# CONFIGURATION
# ============================================================

DOS2019_TRAIN = (
    r".\sample-dataset\preprocessed"
    r"\10t-10n-DOS2019-dataset-train.hdf5"
)

LIVE_BENIGN = "live_benign_adaptation.npz"

OUTPUT_FILE = "adaptation_dataset.npz"

SEED = 42


# ============================================================
# LOAD DOS2019 TRAINING DATA
# ============================================================

print("=" * 70)
print("PREPARING ADAPTATION DATASET")
print("=" * 70)

print("\nLoading DOS2019 training data...")

with h5py.File(DOS2019_TRAIN, "r") as f:

    X_dos = np.array(
        f["set_x"][:],
        dtype=np.float32
    )

    Y_dos = np.array(
        f["set_y"][:],
        dtype=np.int32
    )

print("DOS2019 X:", X_dos.shape)
print("DOS2019 Y:", Y_dos.shape)


# ============================================================
# LOAD REAL BENIGN DATA
# ============================================================

print("\nLoading real benign adaptation data...")

live = np.load(
    LIVE_BENIGN,
    allow_pickle=True
)

X_live = np.array(
    live["X"],
    dtype=np.float32
)

print("Live benign X:", X_live.shape)


# ============================================================
# SELECT DOS2019 DATA
# ============================================================

# We want the adaptation dataset to remain manageable
# and prevent the 124 live samples from being overwhelmed
# by the much larger DOS2019 dataset.

rng = np.random.default_rng(SEED)

dos_benign_idx = np.where(
    Y_dos == 0
)[0]

dos_ddos_idx = np.where(
    Y_dos == 1
)[0]


# Use all live benign samples.
#
# Select the same number of DOS2019 benign samples
# and the same number of DOS2019 DDoS samples.

n_live = len(X_live)

n_dos_benign = min(
    n_live,
    len(dos_benign_idx)
)

n_dos_ddos = min(
    n_live,
    len(dos_ddos_idx)
)


selected_benign = rng.choice(
    dos_benign_idx,
    size=n_dos_benign,
    replace=False
)

selected_ddos = rng.choice(
    dos_ddos_idx,
    size=n_dos_ddos,
    replace=False
)


X_dos_benign = X_dos[
    selected_benign
]

X_dos_ddos = X_dos[
    selected_ddos
]


# ============================================================
# CREATE LABELS
# ============================================================

Y_dos_benign = np.zeros(
    len(X_dos_benign),
    dtype=np.int32
)

Y_dos_ddos = np.ones(
    len(X_dos_ddos),
    dtype=np.int32
)

Y_live = np.zeros(
    len(X_live),
    dtype=np.int32
)


# ============================================================
# COMBINE
# ============================================================

X = np.concatenate(
    [
        X_dos_benign,
        X_dos_ddos,
        X_live
    ],
    axis=0
)

Y = np.concatenate(
    [
        Y_dos_benign,
        Y_dos_ddos,
        Y_live
    ],
    axis=0
)


# ============================================================
# SHUFFLE
# ============================================================

indices = np.arange(
    len(X)
)

rng.shuffle(
    indices
)

X = X[
    indices
]

Y = Y[
    indices
]


# ============================================================
# SAVE
# ============================================================

np.savez(
    OUTPUT_FILE,
    X=X,
    Y=Y
)


# ============================================================
# REPORT
# ============================================================

print("\n")
print("=" * 70)
print("ADAPTATION DATASET CREATED")
print("=" * 70)

print("\nFinal X shape:", X.shape)
print("Final Y shape:", Y.shape)

unique, counts = np.unique(
    Y,
    return_counts=True
)

print("\nLabels:")

for label, count in zip(
    unique,
    counts
):

    name = (
        "BENIGN"
        if label == 0
        else "DDOS"
    )

    print(
        f"{name}: {count}"
    )


print("\nComposition:")

print(
    "DOS2019 benign:",
    len(X_dos_benign)
)

print(
    "DOS2019 DDoS:",
    len(X_dos_ddos)
)

print(
    "Real benign:",
    len(X_live)
)

print(
    "\nSaved:",
    OUTPUT_FILE
)

print("\n")
print("=" * 70)
print("PREPARATION COMPLETED")
print("=" * 70)