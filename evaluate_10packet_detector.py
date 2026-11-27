import numpy as np
import h5py
import pickle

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

MODEL_PATH = r".\output\10packet_detector.pkl"

DOS2019_TEST = (
    r".\sample-dataset\preprocessed"
    r"\10t-10n-DOS2019-dataset-test.hdf5"
)

LIVE_TEST = r".\live_test_data.hdf5"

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
# FEATURE NAMES
# ============================================================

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
# FEATURE EXTRACTION
# ============================================================

def extract_features(X):

    all_features = []

    for flow in X:

        packets = flow[:10]

        if len(packets) != 10:
            continue

        features = []

        # ----------------------------------------------------
        # P1-P10
        # ----------------------------------------------------

        for packet in packets:

            for value in packet:
                features.append(value)

        # ----------------------------------------------------
        # LAST
        # ----------------------------------------------------

        for value in packets[-1]:
            features.append(value)

        # ----------------------------------------------------
        # MEAN
        # ----------------------------------------------------

        mean_values = np.mean(
            packets,
            axis=0
        )

        for value in mean_values:
            features.append(value)

        # ----------------------------------------------------
        # STD
        # ----------------------------------------------------

        std_values = np.std(
            packets,
            axis=0
        )

        for value in std_values:
            features.append(value)

        # ----------------------------------------------------
        # CONSECUTIVE DIFFERENCES
        # ----------------------------------------------------

        for i in range(9):

            diff = packets[i + 1] - packets[i]

            for value in diff:
                features.append(value)

        all_features.append(features)

    return np.asarray(
        all_features,
        dtype=np.float32
    )


# ============================================================
# METRICS
# ============================================================

def evaluate(y_true, probabilities, threshold=0.5):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    accuracy = accuracy_score(
        y_true,
        predictions
    )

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

    fpr = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0
    )

    tnr = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0
    )

    fnr = (
        fn / (fn + tp)
        if (fn + tp) > 0
        else 0
    )

    print("\n" + "=" * 70)
    print("10-PACKET DETECTOR RESULTS")
    print("=" * 70)

    print("Accuracy  : {:.2f}%".format(accuracy * 100))
    print("Precision : {:.2f}%".format(precision * 100))
    print("Recall    : {:.2f}%".format(recall * 100))
    print("F1 Score  : {:.2f}%".format(f1 * 100))
    print("FPR       : {:.2f}%".format(fpr * 100))
    print("TNR       : {:.2f}%".format(tnr * 100))
    print("FNR       : {:.2f}%".format(fnr * 100))

    print("\nConfusion Matrix:")
    print("TN:", int(tn))
    print("FP:", int(fp))
    print("FN:", int(fn))
    print("TP:", int(tp))

    return predictions


# ============================================================
# START
# ============================================================

print("=" * 78)
print("10-PACKET FLOW DETECTOR")
print("UNSEEN DATA EVALUATION")
print("=" * 78)


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading detector...")

with open(
    MODEL_PATH,
    "rb"
) as f:

    obj = pickle.load(f)


print("Saved object type:", type(obj))

if isinstance(obj, dict):

    print(
        "Dictionary keys:",
        list(obj.keys())
    )

    detector = obj["model"]

    threshold = obj.get(
        "threshold",
        THRESHOLD
    )

else:

    detector = obj
    threshold = THRESHOLD


print(
    "Classifier:",
    type(detector)
)

print(
    "Features expected:",
    detector.n_features_in_
)

print(
    "Threshold:",
    threshold
)


# ============================================================
# LOAD DOS2019 TEST
# ============================================================

print("\nLoading DOS2019 test dataset...")

with h5py.File(
    DOS2019_TEST,
    "r"
) as f:

    X = np.asarray(
        f["set_x"][:]
    )

    y = np.asarray(
        f["set_y"][:]
    )


print(
    "DOS2019:",
    X.shape
)

print(
    "Labels:",
    np.unique(
        y,
        return_counts=True
    )
)


# ============================================================
# SELECT EXACTLY 10 PACKETS
# ============================================================

lengths = get_flow_length(X)

mask = lengths == 10

X10 = X[mask]
y10 = y[mask]
lengths10 = lengths[mask]

print("\n" + "=" * 78)
print("DOS2019 EXACTLY 10-PACKET TEST FLOWS")
print("=" * 78)

print(
    "Total:",
    len(X10)
)

print(
    "Benign:",
    int(np.sum(y10 == 0))
)

print(
    "DDoS:",
    int(np.sum(y10 == 1))
)


# ============================================================
# EXTRACT FEATURES
# ============================================================

print("\nExtracting features...")

X_features = extract_features(
    X10
)

print(
    "Feature matrix:",
    X_features.shape
)


# ============================================================
# CHECK FEATURE COUNT
# ============================================================

if X_features.shape[1] != detector.n_features_in_:

    raise ValueError(
        "Feature mismatch: detector expects {} "
        "but extraction produced {}".format(
            detector.n_features_in_,
            X_features.shape[1]
        )
    )


# ============================================================
# PREDICT
# ============================================================

print("\nRunning predictions...")

probabilities = detector.predict_proba(
    X_features
)[:, 1]


# ============================================================
# DOS2019 RESULTS
# ============================================================

predictions = evaluate(
    y10,
    probabilities,
    threshold
)


# ============================================================
# PROBABILITY DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("DOS2019 PROBABILITY DISTRIBUTION")
print("=" * 70)

print(
    "Minimum probability: {:.6f}".format(
        probabilities.min()
    )
)

print(
    "Maximum probability: {:.6f}".format(
        probabilities.max()
    )
)

print(
    "Mean probability   : {:.6f}".format(
        probabilities.mean()
    )
)

print(
    "Median probability : {:.6f}".format(
        np.median(probabilities)
    )
)


# ============================================================
# RESULTS BY CLASS
# ============================================================

print("\n" + "=" * 70)
print("PROBABILITY BY CLASS")
print("=" * 70)

for label, name in [
    (0, "BENIGN"),
    (1, "DDOS")
]:

    probs = probabilities[y10 == label]

    if len(probs) == 0:
        continue

    print("\n" + name)

    print(
        "Samples:",
        len(probs)
    )

    print(
        "Mean:",
        "{:.6f}".format(
            probs.mean()
        )
    )

    print(
        "Min:",
        "{:.6f}".format(
            probs.min()
        )
    )

    print(
        "Max:",
        "{:.6f}".format(
            probs.max()
        )
    )


# ============================================================
# DDoS FALSE NEGATIVES
# ============================================================

fn_mask = (
    (y10 == 1) &
    (predictions == 0)
)

fn_indices = np.where(
    fn_mask
)[0]

print("\n" + "=" * 70)
print("MISSED 10-PACKET DDOS FLOWS")
print("=" * 70)

print(
    "Number missed:",
    len(fn_indices)
)

for i in fn_indices:

    print(
        "Dataset index:",
        int(np.where(mask)[0][i]),
        "| Probability:",
        "{:.6f}".format(
            probabilities[i]
        )
    )


# ============================================================
# BENIGN FALSE POSITIVES
# ============================================================

fp_mask = (
    (y10 == 0) &
    (predictions == 1)
)

fp_indices = np.where(
    fp_mask
)[0]

print("\n" + "=" * 70)
print("FALSE POSITIVE 10-PACKET BENIGN FLOWS")
print("=" * 70)

print(
    "Number:",
    len(fp_indices)
)

for i in fp_indices:

    print(
        "Dataset index:",
        int(np.where(mask)[0][i]),
        "| Probability:",
        "{:.6f}".format(
            probabilities[i]
        )
    )


# ============================================================
# SAVE
# ============================================================

np.savez(
    "10packet_evaluation_results.npz",
    probabilities=probabilities,
    predictions=predictions,
    labels=y10,
    lengths=lengths10
)

print("\n" + "=" * 78)
print("RESULTS SAVED")
print("=" * 78)

print(
    "File: 10packet_evaluation_results.npz"
)

print("\n" + "=" * 78)
print("10-PACKET EVALUATION COMPLETED")
print("=" * 78)