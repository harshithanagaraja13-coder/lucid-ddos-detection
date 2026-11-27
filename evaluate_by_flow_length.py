# import numpy as np
# import pandas as pd
# from tensorflow.keras.models import load_model
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# ============================================================
# CONFIGURATION
# ============================================================

LIVE_PATH = "benign_live_samples.npz"

MODEL_PATH = r".\output\10t-10n-DOS2019-LUCID.h5"


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 75)
print("LUCID PERFORMANCE BY FLOW LENGTH")
print("=" * 75)

print("\nLoading benign live samples...")

data = np.load(
    LIVE_PATH,
    allow_pickle=True
)

X = np.array(
    data["X"],
    dtype=np.float32
)

keys = data["keys"]

print("Samples:", X.shape)


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading LUCID model...")

model = load_model(MODEL_PATH)

print("Model loaded.")
print("Model input:", model.input_shape)


# ============================================================
# PREDICTION
# ============================================================

print("\nRunning predictions...")

probabilities = model.predict(
    np.expand_dims(X, axis=3),
    batch_size=2048,
    verbose=0
).reshape(-1)

predictions = (
    probabilities >= 0.5
).astype(int)


# ============================================================
# FLOW LENGTH
# ============================================================

lengths = np.count_nonzero(
    np.sum(X, axis=2),
    axis=1
)


# All samples in this dataset are BENIGN
Y_true = np.zeros(
    len(X),
    dtype=int
)


# ============================================================
# OVERALL RESULT
# ============================================================

print("\n")
print("=" * 75)
print("OVERALL")
print("=" * 75)

accuracy = accuracy_score(
    Y_true,
    predictions
)

fpr = np.mean(
    predictions == 1
)

print(
    f"Total samples : {len(X)}"
)

print(
    f"Predicted BENIGN : {np.sum(predictions == 0)}"
)

print(
    f"Predicted DDoS   : {np.sum(predictions == 1)}"
)

print(
    f"False Positive Rate : {fpr * 100:.2f}%"
)


# ============================================================
# BY FLOW LENGTH
# ============================================================

print("\n")
print("=" * 75)
print("RESULTS BY FLOW LENGTH")
print("=" * 75)

print(
    f"{'Length':<10}"
    f"{'Samples':<10}"
    f"{'Benign':<10}"
    f"{'DDoS':<10}"
    f"{'FPR':<12}"
    f"{'Mean Prob':<12}"
    f"{'Max Prob':<12}"
)


for length in sorted(
    np.unique(lengths)
):

    mask = (
        lengths == length
    )

    sample_count = np.sum(mask)

    benign_count = np.sum(
        predictions[mask] == 0
    )

    ddos_count = np.sum(
        predictions[mask] == 1
    )

    fpr_length = (
        ddos_count /
        sample_count
    )

    mean_probability = np.mean(
        probabilities[mask]
    )

    max_probability = np.max(
        probabilities[mask]
    )

    print(
        f"{length:<10}"
        f"{sample_count:<10}"
        f"{benign_count:<10}"
        f"{ddos_count:<10}"
        f"{fpr_length * 100:<12.2f}"
        f"{mean_probability:<12.6f}"
        f"{max_probability:<12.6f}"
    )


# ============================================================
# PROTOCOL + FLOW LENGTH
# ============================================================

print("\n")
print("=" * 75)
print("PROTOCOL + FLOW LENGTH")
print("=" * 75)


protocol_names = {
    6: "TCP",
    17: "UDP",
    1: "ICMP"
}


print(
    f"{'Protocol':<10}"
    f"{'Length':<10}"
    f"{'Samples':<10}"
    f"{'DDoS':<10}"
    f"{'FPR':<12}"
    f"{'Mean Prob':<12}"
)


for protocol in sorted(
    np.unique(
        [int(k[4]) for k in keys]
    )
):

    protocol_name = protocol_names.get(
        protocol,
        str(protocol)
    )

    protocol_mask = np.array(
        [
            int(k[4]) == protocol
            for k in keys
        ]
    )

    protocol_lengths = sorted(
        np.unique(
            lengths[protocol_mask]
        )
    )

    for length in protocol_lengths:

        mask = (
            protocol_mask &
            (lengths == length)
        )

        count = np.sum(mask)

        if count == 0:
            continue

        ddos_count = np.sum(
            predictions[mask] == 1
        )

        fpr = (
            ddos_count /
            count
        )

        mean_probability = np.mean(
            probabilities[mask]
        )

        print(
            f"{protocol_name:<10}"
            f"{length:<10}"
            f"{count:<10}"
            f"{ddos_count:<10}"
            f"{fpr * 100:<12.2f}"
            f"{mean_probability:<12.6f}"
        )


# ============================================================
# MOST DDoS-LIKE BENIGN FLOWS
# ============================================================

print("\n")
print("=" * 75)
print("TOP 20 MOST DDoS-LIKE BENIGN FLOWS")
print("=" * 75)


sorted_indices = np.argsort(
    probabilities
)[::-1]


for rank, index in enumerate(
    sorted_indices[:20],
    start=1
):

    key = keys[index]

    print(
        f"{rank:02d}. "
        f"Probability: {probabilities[index]:.6f} | "
        f"Length: {lengths[index]} | "
        f"Flow: {key}"
    )


# ============================================================
# SUMMARY
# ============================================================

print("\n")
print("=" * 75)
print("ANALYSIS COMPLETED")
print("=" * 75)