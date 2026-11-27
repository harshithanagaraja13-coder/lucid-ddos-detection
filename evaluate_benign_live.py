import numpy as np

from tensorflow.keras.models import load_model


# ============================================================
# CONFIGURATION
# ============================================================

LIVE_PATH = "benign_live_samples.npz"

MODEL_PATH = (
    r".\output\10t-10n-DOS2019-LUCID.h5"
)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 75)
print("LUCID BENIGN LIVE TRAFFIC EVALUATION")
print("=" * 75)

print("\nLoading benign live dataset...")

data = np.load(
    LIVE_PATH,
    allow_pickle=True
)

X = np.array(
    data["X"],
    dtype=np.float32
)

keys = data["keys"]


print(
    "Live samples:",
    X.shape
)


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading original LUCID model...")

model = load_model(
    MODEL_PATH
)

print("Model loaded.")

print(
    "Model input:",
    model.input_shape
)


# ============================================================
# PREPARE INPUT
# ============================================================

X_model = np.expand_dims(
    X,
    axis=3
)


# ============================================================
# PREDICT
# ============================================================

print("\nRunning predictions...")

probabilities = np.squeeze(
    model.predict(
        X_model,
        batch_size=2048,
        verbose=0
    )
)


predictions = (
    probabilities > 0.5
).astype(np.int32)


# ============================================================
# BASIC RESULTS
# ============================================================

total = len(
    predictions
)

benign_predictions = np.sum(
    predictions == 0
)

ddos_predictions = np.sum(
    predictions == 1
)


false_positive_rate = (
    ddos_predictions / total
)


print("\n")
print("=" * 75)
print("OVERALL RESULTS")
print("=" * 75)

print(
    "Total live benign samples:",
    total
)

print(
    "Predicted BENIGN:",
    benign_predictions
)

print(
    "Predicted DDOS:",
    ddos_predictions
)

print(
    "False-positive rate:",
    f"{false_positive_rate * 100:.2f}%"
)


# ============================================================
# PROBABILITY STATISTICS
# ============================================================

print("\n")
print("=" * 75)
print("PROBABILITY STATISTICS")
print("=" * 75)

print(
    "Minimum probability:",
    f"{np.min(probabilities):.6f}"
)

print(
    "Maximum probability:",
    f"{np.max(probabilities):.6f}"
)

print(
    "Mean probability:",
    f"{np.mean(probabilities):.6f}"
)

print(
    "Median probability:",
    f"{np.median(probabilities):.6f}"
)

print(
    "Standard deviation:",
    f"{np.std(probabilities):.6f}"
)


# ============================================================
# CONFIDENCE GROUPS
# ============================================================

print("\n")
print("=" * 75)
print("PREDICTION CONFIDENCE GROUPS")
print("=" * 75)


groups = [
    ("0.00 - 0.10", 0.00, 0.10),
    ("0.10 - 0.25", 0.10, 0.25),
    ("0.25 - 0.50", 0.25, 0.50),
    ("0.50 - 0.75", 0.50, 0.75),
    ("0.75 - 0.90", 0.75, 0.90),
    ("0.90 - 1.00", 0.90, 1.01),
]


for name, low, high in groups:

    mask = (
        (probabilities >= low) &
        (probabilities < high)
    )

    count = np.sum(mask)

    print(
        f"{name:<15}: {count}"
    )


# ============================================================
# FALSE POSITIVES
# ============================================================

fp_indices = np.where(
    predictions == 1
)[0]


print("\n")
print("=" * 75)
print("FALSE POSITIVE FLOWS")
print("=" * 75)

print(
    "Number of false positives:",
    len(fp_indices)
)


for index in fp_indices:

    print(
        f"Sample {index:03d} | "
        f"Probability: "
        f"{probabilities[index]:.6f} | "
        f"Flow: {keys[index]}"
    )


# ============================================================
# HIGH-CONFIDENCE FALSE POSITIVES
# ============================================================

high_fp = fp_indices[
    probabilities[fp_indices] >= 0.90
]


print("\n")
print("=" * 75)
print("HIGH-CONFIDENCE FALSE POSITIVES")
print("=" * 75)

print(
    "Probability >= 0.90:",
    len(high_fp)
)


for index in high_fp:

    print(
        f"Sample {index:03d} | "
        f"Probability: "
        f"{probabilities[index]:.6f} | "
        f"Flow: {keys[index]}"
    )


# ============================================================
# SORTED PROBABILITIES
# ============================================================

print("\n")
print("=" * 75)
print("TOP 20 MOST DDoS-LIKE BENIGN SAMPLES")
print("=" * 75)


sorted_indices = np.argsort(
    probabilities
)[::-1]


for rank, index in enumerate(
    sorted_indices[:20],
    start=1
):

    print(
        f"{rank:02d}. "
        f"Sample {index:03d} | "
        f"Probability: "
        f"{probabilities[index]:.6f} | "
        f"Flow: {keys[index]}"
    )


# ============================================================
# SAVE RESULTS
# ============================================================

output = np.column_stack(
    (
        np.arange(total),
        probabilities,
        predictions
    )
)


np.savetxt(
    "benign_live_predictions.csv",
    output,
    delimiter=",",
    header="sample_index,ddos_probability,prediction",
    comments=""
)


print("\n")
print("=" * 75)
print("RESULTS SAVED")
print("=" * 75)

print(
    "File: benign_live_predictions.csv"
)


# ============================================================
# COMPLETE
# ============================================================

print("\n")
print("=" * 75)
print("EVALUATION COMPLETED")
print("=" * 75)