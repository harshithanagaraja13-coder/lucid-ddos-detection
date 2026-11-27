import numpy as np


INPUT_FILE = "benign_live_samples.npz"

TRAIN_FILE = "live_benign_adaptation.npz"
TEST_FILE = "live_benign_test.npz"

SEED = 42
TRAIN_RATIO = 2 / 3


print("=" * 70)
print("LIVE BENIGN DATASET SPLIT")
print("=" * 70)


# ------------------------------------------------------------
# LOAD
# ------------------------------------------------------------

data = np.load(
    INPUT_FILE,
    allow_pickle=True
)

X = np.array(
    data["X"],
    dtype=np.float32
)

keys = data["keys"] if "keys" in data.files else None

print()
print("Original samples:", len(X))
print("Original shape:", X.shape)


# ------------------------------------------------------------
# SHUFFLE
# ------------------------------------------------------------

rng = np.random.default_rng(SEED)

indices = np.arange(len(X))

rng.shuffle(indices)

train_size = int(
    len(X) * TRAIN_RATIO
)

train_indices = indices[:train_size]
test_indices = indices[train_size:]


X_train = X[train_indices]
X_test = X[test_indices]


# ------------------------------------------------------------
# SAVE
# ------------------------------------------------------------

if keys is not None:

    keys_train = keys[train_indices]
    keys_test = keys[test_indices]

    np.savez(
        TRAIN_FILE,
        X=X_train,
        keys=keys_train
    )

    np.savez(
        TEST_FILE,
        X=X_test,
        keys=keys_test
    )

else:

    np.savez(
        TRAIN_FILE,
        X=X_train
    )

    np.savez(
        TEST_FILE,
        X=X_test
    )


# ------------------------------------------------------------
# RESULTS
# ------------------------------------------------------------

print()
print("=" * 70)
print("SPLIT COMPLETED")
print("=" * 70)

print()
print("Adaptation samples:", len(X_train))
print("Held-out test samples:", len(X_test))

print()
print("Adaptation file:", TRAIN_FILE)
print("Test file:", TEST_FILE)

print()
print("Seed:", SEED)

print()
print("=" * 70)