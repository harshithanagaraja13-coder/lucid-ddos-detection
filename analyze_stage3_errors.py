
import numpy as np
import h5py

from tensorflow.keras.models import load_model


# ============================================================
# CONFIGURATION
# ============================================================

LUCID_MODEL = r".\output\10t-10n-DOS2019-LUCID.h5"

DOS2019_TEST = (
    r".\sample-dataset\preprocessed"
    r"\10t-10n-DOS2019-dataset-test.hdf5"
)

THRESHOLD = 0.5


# ============================================================
# FLOW LENGTH
# ============================================================

def get_flow_length(X):

    return np.count_nonzero(
        np.sum(np.abs(X), axis=2),
        axis=1
    )


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 80)
print("STAGE 3 ERROR ANALYSIS")
print("=" * 80)

print("\nLoading DOS2019 test dataset...")

with h5py.File(DOS2019_TEST, "r") as f:

    X = np.array(
        f["set_x"][:]
    )

    y = np.array(
        f["set_y"][:]
    )


print("X:", X.shape)
print(
    "Labels:",
    np.unique(
        y,
        return_counts=True
    )
)


# ============================================================
# FLOW LENGTH
# ============================================================

lengths = get_flow_length(X)

long_mask = lengths >= 5

X_long = X[long_mask]
y_long = y[long_mask]
lengths_long = lengths[long_mask]

print("\n5+ packet flows:", len(X_long))

print(
    "Flow lengths:",
    np.unique(
        lengths_long,
        return_counts=True
    )
)


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading LUCID model...")

model = load_model(
    LUCID_MODEL,
    compile=False
)

print("Model loaded.")
print("Input:", model.input_shape)
print("Output:", model.output_shape)


# ============================================================
# PREDICTION
# ============================================================

print("\nRunning Stage 3 predictions...")

X_cnn = X_long.reshape(
    X_long.shape[0],
    X_long.shape[1],
    X_long.shape[2],
    1
)

probabilities = model.predict(
    X_cnn,
    verbose=0
).reshape(-1)

predictions = (
    probabilities >= THRESHOLD
).astype(int)


# ============================================================
# STAGE 3 RESULTS
# ============================================================

print("\n" + "=" * 80)
print("STAGE 3 RESULTS")
print("=" * 80)

tp = np.sum(
    (y_long == 1) &
    (predictions == 1)
)

fn = np.sum(
    (y_long == 1) &
    (predictions == 0)
)

tn = np.sum(
    (y_long == 0) &
    (predictions == 0)
)

fp = np.sum(
    (y_long == 0) &
    (predictions == 1)
)

print("TN:", int(tn))
print("FP:", int(fp))
print("FN:", int(fn))
print("TP:", int(tp))


# ============================================================
# FALSE NEGATIVE DDOS FLOWS
# ============================================================

fn_mask = (
    (y_long == 1) &
    (predictions == 0)
)

fn_indices = np.where(
    fn_mask
)[0]


print("\n" + "=" * 80)
print("FALSE-NEGATIVE DDOS FLOWS")
print("=" * 80)

print(
    "Number of missed DDoS flows:",
    len(fn_indices)
)


if len(fn_indices) == 0:

    print("\nNo false-negative DDoS flows found.")

else:

    for rank, idx in enumerate(
        fn_indices,
        start=1
    ):

        print("\n" + "-" * 70)

        print(
            "False Negative #{}".format(
                rank
            )
        )

        print(
            "Original dataset index:",
            int(
                np.where(long_mask)[0][idx]
            )
        )

        print(
            "Flow length:",
            int(
                lengths_long[idx]
            )
        )

        print(
            "LUCID probability:",
            "{:.8f}".format(
                probabilities[idx]
            )
        )

        print(
            "Prediction:",
            "BENIGN"
        )

        print(
            "Actual:",
            "DDOS"
        )

        print("\nPacket features:")

        for packet_no in range(
            int(lengths_long[idx])
        ):

            print(
                "Packet {}:".format(
                    packet_no + 1
                ),
                X_long[
                    idx,
                    packet_no,
                    :
                ]
            )


# ============================================================
# ALL 5+ DDOS FLOWS
# ============================================================

print("\n" + "=" * 80)
print("ALL 5+ PACKET DDOS PROBABILITIES")
print("=" * 80)

ddos_mask = (
    y_long == 1
)

ddos_indices = np.where(
    ddos_mask
)[0]


for idx in ddos_indices:

    print(
        "Index {:4d} | Length {:2d} | "
        "Probability {:.8f} | Prediction {}".format(
            int(
                np.where(long_mask)[0][idx]
            ),
            int(
                lengths_long[idx]
            ),
            float(
                probabilities[idx]
            ),
            "DDOS"
            if predictions[idx] == 1
            else "BENIGN"
        )
    )


# ============================================================
# PROBABILITY SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("DDOS PROBABILITY SUMMARY")
print("=" * 80)

ddos_probs = probabilities[
    y_long == 1
]

if len(ddos_probs) > 0:

    print(
        "Minimum DDoS probability:",
        "{:.8f}".format(
            np.min(ddos_probs)
        )
    )

    print(
        "Maximum DDoS probability:",
        "{:.8f}".format(
            np.max(ddos_probs)
        )
    )

    print(
        "Mean DDoS probability:",
        "{:.8f}".format(
            np.mean(ddos_probs)
        )
    )

    print(
        "Median DDoS probability:",
        "{:.8f}".format(
            np.median(ddos_probs)
        )
    )


# ============================================================
# RESULTS BY FLOW LENGTH
# ============================================================

print("\n" + "=" * 80)
print("STAGE 3 RESULTS BY FLOW LENGTH")
print("=" * 80)

print(
    "{:<8}{:<10}{:<10}{:<10}{:<12}".format(
        "Length",
        "Samples",
        "DDoS",
        "FN",
        "Recall"
    )
)

print("-" * 55)

for length in sorted(
    np.unique(lengths_long)
):

    mask = (
        lengths_long == length
    )

    yt = y_long[mask]
    yp = predictions[mask]

    ddos_count = np.sum(
        yt == 1
    )

    fn_count = np.sum(
        (yt == 1) &
        (yp == 0)
    )

    recall = (
        (ddos_count - fn_count)
        / ddos_count * 100
        if ddos_count > 0
        else 0
    )

    print(
        "{:<8}{:<10}{:<10}{:<10}{:<11.2f}%".format(
            int(length),
            int(np.sum(mask)),
            int(ddos_count),
            int(fn_count),
            recall
        )
    )


# ============================================================
# SAVE
# ============================================================

np.savez(
    "stage3_error_analysis.npz",
    probabilities=probabilities,
    predictions=predictions,
    labels=y_long,
    flow_lengths=lengths_long
)

print("\n" + "=" * 80)
print("RESULTS SAVED")
print("=" * 80)

print(
    "File: stage3_error_analysis.npz"
)

print("\n" + "=" * 80)
print("STAGE 3 ERROR ANALYSIS COMPLETED")
print("=" * 80)

