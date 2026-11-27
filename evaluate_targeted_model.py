import os
import h5py
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ============================================================
# CONFIGURATION
# ============================================================

ORIGINAL_MODEL = r".\output\10t-10n-DOS2019-LUCID.h5"

# IMPORTANT:
# Change this if your targeted fine-tuning script saved the
# model under a different filename.
TARGETED_MODEL = r".\output\10t-10n-DOS2019-LUCID-targeted.h5"

DOS2019_TEST = (
    r".\sample-dataset\preprocessed"
    r"\10t-10n-DOS2019-dataset-test.hdf5"
)

LIVE_BENIGN_TEST = r".\live_benign_test.npz"


# ============================================================
# LOAD DATA
# ============================================================

def load_hdf5(path):
    with h5py.File(path, "r") as f:
        X = np.array(f["set_x"][:])
        Y = np.array(f["set_y"][:])

    X = X.astype(np.float32)
    Y = Y.astype(np.int32)

    return X, Y


def load_live_benign(path):
    data = np.load(path)

    # Expected key
    if "X" in data:
        X = data["X"]
    elif "samples" in data:
        X = data["samples"]
    else:
        # Take first array if key name is different
        keys = list(data.keys())
        if not keys:
            raise ValueError("No arrays found in live benign NPZ file.")
        X = data[keys[0]]

    X = X.astype(np.float32)

    # All live samples are BENIGN
    Y = np.zeros(len(X), dtype=np.int32)

    return X, Y


# ============================================================
# PREPARE MODEL INPUT
# ============================================================

def prepare_input(X):
    if X.ndim == 3:
        X = np.expand_dims(X, axis=-1)

    return X.astype(np.float32)


# ============================================================
# PREDICTION
# ============================================================

def predict(model, X):
    X_input = prepare_input(X)

    probabilities = model.predict(
        X_input,
        verbose=0
    )

    probabilities = np.asarray(probabilities).reshape(-1)

    return probabilities


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, probabilities, threshold=0.50):

    predictions = (probabilities >= threshold).astype(np.int32)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    accuracy = accuracy_score(y_true, predictions)

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0
    )

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0

    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "tnr": tnr,
        "fnr": fnr,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }


def print_metrics(title, metrics):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)

    print(f"Accuracy  : {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision : {metrics['precision'] * 100:.2f}%")
    print(f"Recall    : {metrics['recall'] * 100:.2f}%")
    print(f"F1 Score  : {metrics['f1'] * 100:.2f}%")
    print(f"FPR       : {metrics['fpr'] * 100:.2f}%")
    print(f"TNR       : {metrics['tnr'] * 100:.2f}%")
    print(f"FNR       : {metrics['fnr'] * 100:.2f}%")

    print()

    print(f"TN: {metrics['tn']}")
    print(f"FP: {metrics['fp']}")
    print(f"FN: {metrics['fn']}")
    print(f"TP: {metrics['tp']}")


# ============================================================
# FLOW LENGTH
# ============================================================

def get_flow_lengths(X):

    # A packet row is considered real if any feature is non-zero.
    lengths = np.count_nonzero(
        np.sum(np.abs(X), axis=2),
        axis=1
    )

    return lengths


def print_flow_length_results(
    name,
    X,
    y,
    probabilities,
    threshold=0.50
):

    lengths = get_flow_lengths(X)

    predictions = (
        probabilities >= threshold
    ).astype(np.int32)

    print()
    print("=" * 70)
    print(name)
    print("=" * 70)

    print(
        f"{'Length':<10}"
        f"{'Samples':<10}"
        f"{'Benign':<10}"
        f"{'DDoS':<10}"
        f"{'FP':<10}"
        f"{'FPR':<10}"
    )

    print("-" * 60)

    for length in sorted(np.unique(lengths)):

        mask = lengths == length

        total = np.sum(mask)

        benign_mask = mask & (y == 0)
        ddos_mask = mask & (y == 1)

        benign_count = np.sum(benign_mask)
        ddos_count = np.sum(ddos_mask)

        fp = np.sum(
            benign_mask & (predictions == 1)
        )

        fpr = (
            fp / benign_count
            if benign_count > 0
            else 0
        )

        print(
            f"{int(length):<10}"
            f"{int(total):<10}"
            f"{int(benign_count):<10}"
            f"{int(ddos_count):<10}"
            f"{int(fp):<10}"
            f"{fpr * 100:<10.2f}"
        )


# ============================================================
# THRESHOLD ANALYSIS
# ============================================================

def print_threshold_analysis(
    name,
    y,
    probabilities
):

    print()
    print("=" * 70)
    print(name)
    print("=" * 70)

    print(
        f"{'Threshold':<12}"
        f"{'Accuracy':<12}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'F1':<12}"
        f"{'FPR':<12}"
    )

    print("-" * 70)

    thresholds = [
        0.50,
        0.60,
        0.70,
        0.80,
        0.85,
        0.90,
        0.95
    ]

    for threshold in thresholds:

        m = calculate_metrics(
            y,
            probabilities,
            threshold
        )

        print(
            f"{threshold:<12.2f}"
            f"{m['accuracy'] * 100:<12.2f}"
            f"{m['precision'] * 100:<12.2f}"
            f"{m['recall'] * 100:<12.2f}"
            f"{m['f1'] * 100:<12.2f}"
            f"{m['fpr'] * 100:<12.2f}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("TARGETED LUCID MODEL EVALUATION")
    print("REAL BENIGN + DOS2019 TEST")
    print("=" * 80)

    # --------------------------------------------------------
    # Check files
    # --------------------------------------------------------

    print()
    print("Checking files...")

    files = [
        ORIGINAL_MODEL,
        TARGETED_MODEL,
        DOS2019_TEST,
        LIVE_BENIGN_TEST
    ]

    for path in files:

        print(
            f"{path}: "
            f"{'FOUND' if os.path.exists(path) else 'MISSING'}"
        )

    if not os.path.exists(TARGETED_MODEL):

        print()
        print("ERROR:")
        print("Targeted model was not found.")
        print()
        print("Available H5 files:")

        output_files = [
            f for f in os.listdir(".\\output")
            if f.lower().endswith(".h5")
        ]

        for f in output_files:
            print(" ", f)

        print()
        print(
            "Update TARGETED_MODEL at the top of this script "
            "to the actual targeted model filename."
        )

        return

    # --------------------------------------------------------
    # Load real benign
    # --------------------------------------------------------

    print()
    print("Loading held-out real benign traffic...")

    live_X, live_y = load_live_benign(
        LIVE_BENIGN_TEST
    )

    print("Real benign:", live_X.shape)

    # --------------------------------------------------------
    # Load DOS2019
    # --------------------------------------------------------

    print()
    print("Loading DOS2019 test dataset...")

    dos_X, dos_y = load_hdf5(
        DOS2019_TEST
    )

    print("DOS2019:", dos_X.shape)

    print(
        "DOS2019 labels:",
        np.unique(
            dos_y,
            return_counts=True
        )
    )

    # --------------------------------------------------------
    # Combine datasets
    # --------------------------------------------------------

    X = np.concatenate(
        [live_X, dos_X],
        axis=0
    )

    y = np.concatenate(
        [live_y, dos_y],
        axis=0
    )

    print()
    print("Combined evaluation dataset:")
    print("Samples:", X.shape)
    print(
        "Labels:",
        np.unique(
            y,
            return_counts=True
        )
    )

    # --------------------------------------------------------
    # Load models
    # --------------------------------------------------------

    print()
    print("Loading original model...")

    original_model = tf.keras.models.load_model(
        ORIGINAL_MODEL,
        compile=False
    )

    print("Original model loaded.")

    print()
    print("Loading targeted adapted model...")

    targeted_model = tf.keras.models.load_model(
        TARGETED_MODEL,
        compile=False
    )

    print("Targeted model loaded.")

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    print()
    print("Running original model...")

    original_prob = predict(
        original_model,
        X
    )

    print("Running targeted model...")

    targeted_prob = predict(
        targeted_model,
        X
    )

    # --------------------------------------------------------
    # Overall results
    # --------------------------------------------------------

    print_metrics(
        "ORIGINAL MODEL - THRESHOLD 0.50",
        calculate_metrics(
            y,
            original_prob,
            0.50
        )
    )

    print_metrics(
        "TARGETED MODEL - THRESHOLD 0.50",
        calculate_metrics(
            y,
            targeted_prob,
            0.50
        )
    )

    # --------------------------------------------------------
    # Real benign only
    # --------------------------------------------------------

    live_start = 0
    live_end = len(live_X)

    print_metrics(
        "ORIGINAL MODEL - REAL BENIGN",
        calculate_metrics(
            live_y,
            original_prob[live_start:live_end],
            0.50
        )
    )

    print_metrics(
        "TARGETED MODEL - REAL BENIGN",
        calculate_metrics(
            live_y,
            targeted_prob[live_start:live_end],
            0.50
        )
    )

    # --------------------------------------------------------
    # DOS2019 only
    # --------------------------------------------------------

    dos_start = live_end

    print_metrics(
        "ORIGINAL MODEL - DOS2019",
        calculate_metrics(
            dos_y,
            original_prob[dos_start:],
            0.50
        )
    )

    print_metrics(
        "TARGETED MODEL - DOS2019",
        calculate_metrics(
            dos_y,
            targeted_prob[dos_start:],
            0.50
        )
    )

    # --------------------------------------------------------
    # Flow length
    # --------------------------------------------------------

    print_flow_length_results(
        "ORIGINAL MODEL - BY FLOW LENGTH",
        X,
        y,
        original_prob
    )

    print_flow_length_results(
        "TARGETED MODEL - BY FLOW LENGTH",
        X,
        y,
        targeted_prob
    )

    # --------------------------------------------------------
    # Threshold analysis
    # --------------------------------------------------------

    print_threshold_analysis(
        "ORIGINAL MODEL - THRESHOLD ANALYSIS",
        y,
        original_prob
    )

    print_threshold_analysis(
        "TARGETED MODEL - THRESHOLD ANALYSIS",
        y,
        targeted_prob
    )

    # --------------------------------------------------------
    # Real benign threshold analysis
    # --------------------------------------------------------

    print_threshold_analysis(
        "ORIGINAL MODEL - REAL BENIGN THRESHOLDS",
        live_y,
        original_prob[:len(live_X)]
    )

    print_threshold_analysis(
        "TARGETED MODEL - REAL BENIGN THRESHOLDS",
        live_y,
        targeted_prob[:len(live_X)]
    )

    # --------------------------------------------------------
    # Probability comparison
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("REAL BENIGN PROBABILITY COMPARISON")
    print("=" * 80)

    original_live = original_prob[:len(live_X)]
    targeted_live = targeted_prob[:len(live_X)]

    print(
        f"Original mean probability : "
        f"{np.mean(original_live):.6f}"
    )

    print(
        f"Targeted mean probability : "
        f"{np.mean(targeted_live):.6f}"
    )

    print(
        f"Original median probability : "
        f"{np.median(original_live):.6f}"
    )

    print(
        f"Targeted median probability : "
        f"{np.median(targeted_live):.6f}"
    )

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("TARGETED MODEL EVALUATION COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()