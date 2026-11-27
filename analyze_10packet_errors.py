import os
import numpy as np
import tensorflow as tf

# ============================================================
# CONFIGURATION
# ============================================================

TEST_FILE = r".\sample-dataset\preprocessed\10t-10n-DOS2019-dataset-test.hdf5"
MODEL_FILE = r".\output\10t-10n-DOS2019-LUCID.h5"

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
# HEADER
# ============================================================

print("=" * 80)
print("10-PACKET DDOS ERROR ANALYSIS")
print("=" * 80)

# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading DOS2019 test dataset...")

import h5py

with h5py.File(TEST_FILE, "r") as f:
    X = np.array(f["set_x"][:], dtype=np.float32)
    Y = np.array(f["set_y"][:], dtype=np.int32)

print("X:", X.shape)
print("Y:", Y.shape)

# ============================================================
# FLOW LENGTH
# ============================================================

flow_lengths = np.count_nonzero(
    np.sum(X, axis=2),
    axis=1
)

mask_10 = flow_lengths == 10

X10 = X[mask_10]
Y10 = Y[mask_10]

original_indices = np.where(mask_10)[0]

print("\n10-packet flows:", len(X10))
print(
    "Benign:",
    np.sum(Y10 == 0),
    "DDoS:",
    np.sum(Y10 == 1)
)

# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading LUCID model...")

model = tf.keras.models.load_model(
    MODEL_FILE,
    compile=False
)

print("Model loaded.")
print("Input:", model.input_shape)
print("Output:", model.output_shape)

# ============================================================
# PREDICTIONS
# ============================================================

print("\nRunning predictions...")

X10_model = X10[..., np.newaxis]

probabilities = model.predict(
    X10_model,
    verbose=0
).reshape(-1)

predictions = (probabilities >= 0.50).astype(int)

# ============================================================
# GROUPS
# ============================================================

ddos_mask = Y10 == 1
benign_mask = Y10 == 0

correct_ddos = ddos_mask & (predictions == 1)
missed_ddos = ddos_mask & (predictions == 0)

correct_benign = benign_mask & (predictions == 0)
false_positive = benign_mask & (predictions == 1)

print("\n" + "=" * 80)
print("10-PACKET RESULTS")
print("=" * 80)

print("10-packet DDoS:", np.sum(ddos_mask))
print("Correct DDoS:", np.sum(correct_ddos))
print("Missed DDoS:", np.sum(missed_ddos))

print("\n10-packet benign:", np.sum(benign_mask))
print("Correct benign:", np.sum(correct_benign))
print("False positives:", np.sum(false_positive))

# ============================================================
# DDoS PROBABILITY DISTRIBUTION
# ============================================================

print("\n" + "=" * 80)
print("10-PACKET DDOS PROBABILITIES")
print("=" * 80)

ddos_probs = probabilities[ddos_mask]

if len(ddos_probs) > 0:
    print("Minimum :", f"{np.min(ddos_probs):.8f}")
    print("Maximum :", f"{np.max(ddos_probs):.8f}")
    print("Mean    :", f"{np.mean(ddos_probs):.8f}")
    print("Median  :", f"{np.median(ddos_probs):.8f}")

# ============================================================
# EACH 10-PACKET DDOS FLOW
# ============================================================

print("\n" + "=" * 80)
print("ALL 10-PACKET DDOS FLOWS")
print("=" * 80)

print(
    f"{'Index':<8}"
    f"{'Probability':<15}"
    f"{'Prediction':<12}"
    f"{'Status':<15}"
)

print("-" * 50)

for i in np.where(ddos_mask)[0]:

    status = (
        "MISSED"
        if predictions[i] == 0
        else "CORRECT"
    )

    prediction_text = (
        "DDOS"
        if predictions[i] == 1
        else "BENIGN"
    )

    print(
        f"{original_indices[i]:<8}"
        f"{probabilities[i]:<15.8f}"
        f"{prediction_text:<12}"
        f"{status:<15}"
    )

# ============================================================
# MISSED DDOS DETAILS
# ============================================================

print("\n" + "=" * 80)
print("MISSED 10-PACKET DDOS FLOWS")
print("=" * 80)

missed_indices = np.where(missed_ddos)[0]

if len(missed_indices) == 0:

    print("\nNo missed 10-packet DDoS flows.")

else:

    for counter, i in enumerate(missed_indices, 1):

        print("\n" + "-" * 80)

        print(
            f"Missed DDoS #{counter}"
        )

        print(
            "Original dataset index:",
            original_indices[i]
        )

        print(
            "Probability:",
            f"{probabilities[i]:.8f}"
        )

        print("Prediction: BENIGN")
        print("Actual: DDOS")

        print("\nPacket features:")

        for p in range(10):

            values = X10[i, p]

            print(
                f"Packet {p + 1}:"
            )

            for j, feature in enumerate(FEATURE_NAMES):

                print(
                    f"  {feature:<20} "
                    f"{values[j]:.10f}"
                )

# ============================================================
# CORRECT DDOS COMPARISON
# ============================================================

print("\n" + "=" * 80)
print("CORRECTLY DETECTED 10-PACKET DDOS FLOWS")
print("=" * 80)

correct_indices = np.where(correct_ddos)[0]

for counter, i in enumerate(correct_indices, 1):

    print(
        f"Index {original_indices[i]:<5} "
        f"Probability {probabilities[i]:.8f}"
    )

# ============================================================
# FEATURE COMPARISON
# ============================================================

print("\n" + "=" * 80)
print("FEATURE COMPARISON")
print("=" * 80)

groups = [
    ("MISSED DDOS", missed_ddos),
    ("CORRECT DDOS", correct_ddos),
    ("BENIGN", benign_mask)
]

for group_name, mask in groups:

    print("\n" + "-" * 70)
    print(group_name)
    print("Samples:", np.sum(mask))

    if np.sum(mask) == 0:
        continue

    group_X = X10[mask]

    # Average over packets first
    feature_mean = np.mean(
        group_X,
        axis=(0, 1)
    )

    feature_std = np.std(
        group_X,
        axis=(0, 1)
    )

    for j, feature in enumerate(FEATURE_NAMES):

        print(
            f"{feature:<20} "
            f"mean={feature_mean[j]:.10f} "
            f"std={feature_std[j]:.10f}"
        )

# ============================================================
# MISSED VS CORRECT DDOS DIFFERENCE
# ============================================================

print("\n" + "=" * 80)
print("MISSED DDOS vs CORRECT DDOS")
print("=" * 80)

if np.sum(missed_ddos) > 0 and np.sum(correct_ddos) > 0:

    missed_mean = np.mean(
        X10[missed_ddos],
        axis=(0, 1)
    )

    correct_mean = np.mean(
        X10[correct_ddos],
        axis=(0, 1)
    )

    differences = np.abs(
        missed_mean - correct_mean
    )

    order = np.argsort(
        differences
    )[::-1]

    print(
        f"{'Rank':<6}"
        f"{'Feature':<22}"
        f"{'Missed Mean':<16}"
        f"{'Correct Mean':<16}"
        f"{'Absolute Difference'}"
    )

    print("-" * 80)

    for rank, j in enumerate(order, 1):

        print(
            f"{rank:<6}"
            f"{FEATURE_NAMES[j]:<22}"
            f"{missed_mean[j]:<16.10f}"
            f"{correct_mean[j]:<16.10f}"
            f"{differences[j]:.10f}"
        )

else:

    print(
        "Not enough groups for comparison."
    )

# ============================================================
# PACKET-BY-PACKET COMPARISON
# ============================================================

print("\n" + "=" * 80)
print("PACKET-BY-PACKET MISSED vs CORRECT DDOS")
print("=" * 80)

if np.sum(missed_ddos) > 0 and np.sum(correct_ddos) > 0:

    missed_packet_mean = np.mean(
        X10[missed_ddos],
        axis=0
    )

    correct_packet_mean = np.mean(
        X10[correct_ddos],
        axis=0
    )

    print(
        f"{'Packet':<10}"
        f"{'Feature':<22}"
        f"{'Missed':<16}"
        f"{'Correct':<16}"
        f"{'Difference'}"
    )

    print("-" * 85)

    for p in range(10):

        for j, feature in enumerate(FEATURE_NAMES):

            diff = abs(
                missed_packet_mean[p, j]
                -
                correct_packet_mean[p, j]
            )

            if diff > 0:

                print(
                    f"{p + 1:<10}"
                    f"{feature:<22}"
                    f"{missed_packet_mean[p,j]:<16.10f}"
                    f"{correct_packet_mean[p,j]:<16.10f}"
                    f"{diff:.10f}"
                )

# ============================================================
# SAVE RESULTS
# ============================================================

np.savez(
    "10packet_error_analysis.npz",
    X10=X10,
    Y10=Y10,
    probabilities=probabilities,
    predictions=predictions,
    original_indices=original_indices
)

print("\n" + "=" * 80)
print("RESULTS SAVED")
print("=" * 80)

print(
    "File: 10packet_error_analysis.npz"
)

print("\n" + "=" * 80)
print("10-PACKET ERROR ANALYSIS COMPLETED")
print("=" * 80)