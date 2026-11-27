import numpy as np
import h5py
from tensorflow.keras.models import load_model


MODEL = r".\output\10t-10n-DOS2019-LUCID.h5"

DOS_TEST = (
    r".\sample-dataset\preprocessed"
    r"\10t-10n-DOS2019-dataset-test.hdf5"
)

LIVE_TEST = r".\live_benign_test.npz"


def load_hdf5(path):

    f = h5py.File(path, "r")

    X = np.array(f["set_x"][:])
    Y = np.array(f["set_y"][:])

    f.close()

    return X, Y


def prepare(X):

    X = np.asarray(
        X,
        dtype=np.float32
    )

    if X.ndim == 3:

        X = np.expand_dims(
            X,
            axis=3
        )

    return X


def lengths(X):

    return np.count_nonzero(
        np.sum(X, axis=2),
        axis=1
    )


print("=" * 75)
print("LUCID MODEL PROBABILITY ANALYSIS")
print("=" * 75)


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading model...")

model = load_model(MODEL)

print("Model loaded.")


# ============================================================
# DOS2019 TEST
# ============================================================

print("\nLoading DOS2019 test...")

X_dos, Y_dos = load_hdf5(
    DOS_TEST
)

L_dos = lengths(X_dos)

print("Samples:", len(X_dos))


# ============================================================
# LIVE BENIGN
# ============================================================

print("\nLoading live benign test...")

live = np.load(
    LIVE_TEST,
    allow_pickle=True
)

X_live = live["X"]

Y_live = np.zeros(
    len(X_live),
    dtype=np.int32
)

L_live = lengths(X_live)

print("Samples:", len(X_live))


# ============================================================
# PREDICTIONS
# ============================================================

print("\nRunning predictions...")

P_dos = model.predict(
    prepare(X_dos),
    verbose=0
).reshape(-1)

P_live = model.predict(
    prepare(X_live),
    verbose=0
).reshape(-1)


# ============================================================
# FUNCTION
# ============================================================

def analyze(
    name,
    Y,
    P,
    L
):

    print("\n")
    print("=" * 75)
    print(name)
    print("=" * 75)

    print(
        "{:<8} {:<10} {:<12} {:<12} {:<12}".format(
            "Length",
            "Samples",
            "Mean Prob",
            "Min Prob",
            "Max Prob"
        )
    )

    print("-" * 60)

    for length in sorted(
        np.unique(L)
    ):

        mask = L == length

        probs = P[mask]

        print(
            "{:<8} {:<10} {:<12.6f} {:<12.6f} {:<12.6f}".format(
                length,
                len(probs),
                np.mean(probs),
                np.min(probs),
                np.max(probs)
            )
        )


# ============================================================
# DOS DDOS
# ============================================================

mask = Y_dos == 1

analyze(
    "DOS2019 DDOS BY FLOW LENGTH",
    Y_dos[mask],
    P_dos[mask],
    L_dos[mask]
)


# ============================================================
# DOS BENIGN
# ============================================================

mask = Y_dos == 0

analyze(
    "DOS2019 BENIGN BY FLOW LENGTH",
    Y_dos[mask],
    P_dos[mask],
    L_dos[mask]
)


# ============================================================
# LIVE BENIGN
# ============================================================

analyze(
    "REAL LIVE BENIGN BY FLOW LENGTH",
    Y_live,
    P_live,
    L_live
)


# ============================================================
# SHORT FLOW SUMMARY
# ============================================================

print("\n")
print("=" * 75)
print("SHORT-FLOW PROBABILITY COMPARISON")
print("=" * 75)

print(
    "{:<8} {:<15} {:<15} {:<15}".format(
        "Length",
        "DOS DDoS",
        "DOS Benign",
        "Live Benign"
    )
)

print("-" * 60)

for length in sorted(
    set(L_dos) | set(L_live)
):

    ddos_mask = (
        (Y_dos == 1) &
        (L_dos == length)
    )

    benign_mask = (
        (Y_dos == 0) &
        (L_dos == length)
    )

    live_mask = (
        L_live == length
    )

    ddos_mean = (
        np.mean(P_dos[ddos_mask])
        if np.any(ddos_mask)
        else np.nan
    )

    benign_mean = (
        np.mean(P_dos[benign_mask])
        if np.any(benign_mask)
        else np.nan
    )

    live_mean = (
        np.mean(P_live[live_mask])
        if np.any(live_mask)
        else np.nan
    )

    print(
        "{:<8} {:<15.6f} {:<15.6f} {:<15.6f}".format(
            length,
            ddos_mean,
            benign_mean,
            live_mean
        )
    )


print("\n")
print("=" * 75)
print("ANALYSIS COMPLETED")
print("=" * 75)