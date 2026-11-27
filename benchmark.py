import time
import os
import h5py
import numpy as np
import psutil
import tensorflow as tf

# LUCID uses this exact model-loading function
from tensorflow.keras.models import load_model


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = r".\output\10t-10n-DOS2019-LUCID.h5"

DATASET_PATH = (
    r".\sample-dataset\preprocessed"
    r"\10t-10n-DOS2019-dataset-test.hdf5"
)

WARMUP_RUNS = 5
BENCHMARK_RUNS = 20
BATCH_SIZE = 2048


# ============================================================
# HEADER
# ============================================================

print("=" * 60)
print("LUCID PERFORMANCE BENCHMARK")
print("=" * 60)


# ============================================================
# CHECK FILES
# ============================================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file not found:\n{MODEL_PATH}"
    )

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"Dataset file not found:\n{DATASET_PATH}"
    )


# ============================================================
# LOAD TEST DATASET
# ============================================================

print("\nLoading test dataset...")

with h5py.File(DATASET_PATH, "r") as f:

    print("HDF5 keys:", list(f.keys()))

    if "set_x" not in f:
        raise KeyError("HDF5 dataset does not contain 'set_x'.")

    if "set_y" not in f:
        raise KeyError("HDF5 dataset does not contain 'set_y'.")

    X = np.array(
        f["set_x"][:],
        dtype=np.float32
    )

    Y = np.array(
        f["set_y"][:]
    )


print("Dataset loaded successfully.")

print("X shape:", X.shape)
print("X dtype:", X.dtype)

print("Y shape:", Y.shape)
print("Y dtype:", Y.dtype)


# ============================================================
# LOAD TRAINED LUCID MODEL
# ============================================================

print("\nLoading trained LUCID model...")

model = load_model(MODEL_PATH)

print("Model loaded successfully.")
print("Model:", MODEL_PATH)

print("\nModel input shape:")
print(model.input_shape)

print("\nModel output shape:")
print(model.output_shape)


# ============================================================
# SYSTEM INFORMATION
# ============================================================

process = psutil.Process(os.getpid())

print("\nSystem information:")

cpu_before = psutil.cpu_percent(interval=1)

memory_before = (
    process.memory_info().rss / (1024 ** 2)
)

print(
    "CPU usage before benchmark:",
    round(cpu_before, 2),
    "%"
)

print(
    "Process RAM before benchmark:",
    round(memory_before, 2),
    "MB"
)


# ============================================================
# WARM-UP
# ============================================================

print("\nRunning warm-up predictions...")

for i in range(WARMUP_RUNS):

    model.predict(
        X,
        batch_size=BATCH_SIZE,
        verbose=0
    )

print("Warm-up completed.")


# ============================================================
# PERFORMANCE BENCHMARK
# ============================================================

print("\nRunning benchmark...")
print("Benchmark runs:", BENCHMARK_RUNS)

times = []

cpu_samples = []

memory_samples = []


for i in range(BENCHMARK_RUNS):

    # CPU before inference
    cpu_start = psutil.cpu_percent(
        interval=None
    )

    # RAM before inference
    memory_start = (
        process.memory_info().rss
        / (1024 ** 2)
    )

    # Start timer
    start_time = time.perf_counter()

    # --------------------------------------------------------
    # LUCID MODEL INFERENCE
    # --------------------------------------------------------

    predictions = model.predict(
        X,
        batch_size=BATCH_SIZE,
        verbose=0
    )

    # End timer
    end_time = time.perf_counter()

    # CPU after inference
    cpu_end = psutil.cpu_percent(
        interval=None
    )

    # RAM after inference
    memory_end = (
        process.memory_info().rss
        / (1024 ** 2)
    )

    # Inference time
    elapsed = end_time - start_time

    times.append(elapsed)

    # Average CPU reading for this run
    average_cpu_run = (
        cpu_start + cpu_end
    ) / 2

    cpu_samples.append(
        average_cpu_run
    )

    # RAM used by this Python process
    memory_samples.append(
        memory_end
    )

    print(
        f"Run {i + 1:02d}: "
        f"{elapsed:.6f} sec | "
        f"CPU: {average_cpu_run:.1f}% | "
        f"RAM: {memory_end:.2f} MB"
    )


# ============================================================
# CALCULATE PERFORMANCE METRICS
# ============================================================

num_samples = X.shape[0]

average_batch_time = np.mean(times)

minimum_batch_time = np.min(times)

maximum_batch_time = np.max(times)

standard_deviation = np.std(times)


# ------------------------------------------------------------
# Throughput
# ------------------------------------------------------------

samples_per_second = (
    num_samples /
    average_batch_time
)


# ------------------------------------------------------------
# Average latency per sample
# ------------------------------------------------------------

average_latency_per_sample = (
    average_batch_time /
    num_samples
)

average_latency_ms = (
    average_latency_per_sample
    * 1000
)


# ------------------------------------------------------------
# CPU
# ------------------------------------------------------------

average_cpu = np.mean(
    cpu_samples
)


# ------------------------------------------------------------
# RAM
# ------------------------------------------------------------

average_memory = np.mean(
    memory_samples
)

memory_after = (
    process.memory_info().rss
    / (1024 ** 2)
)


# ============================================================
# LUCID-STYLE PREDICTION INTERPRETATION
# ============================================================

# IMPORTANT:
#
# LUCID does NOT use argmax().
#
# The original LUCID code uses:
#
#     model.predict(X) > 0.5
#
# Therefore we use exactly the same approach here.

predicted_labels = np.squeeze(
    predictions > 0.5
)

true_labels = np.squeeze(Y)


# ============================================================
# ACCURACY
# ============================================================

accuracy = np.mean(
    predicted_labels == true_labels
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

true_labels_int = true_labels.astype(int)

predicted_labels_int = (
    predicted_labels.astype(int)
)


tn = np.sum(
    (true_labels_int == 0) &
    (predicted_labels_int == 0)
)

fp = np.sum(
    (true_labels_int == 0) &
    (predicted_labels_int == 1)
)

fn = np.sum(
    (true_labels_int == 1) &
    (predicted_labels_int == 0)
)

tp = np.sum(
    (true_labels_int == 1) &
    (predicted_labels_int == 1)
)


# ============================================================
# CLASSIFICATION METRICS
# ============================================================

if (tp + fn) > 0:
    tpr = tp / (tp + fn)
else:
    tpr = 0.0


if (fp + tn) > 0:
    fpr = fp / (fp + tn)
else:
    fpr = 0.0


if (tn + fp) > 0:
    tnr = tn / (tn + fp)
else:
    tnr = 0.0


if (fn + tp) > 0:
    fnr = fn / (fn + tp)
else:
    fnr = 0.0


if (tp + fp) > 0:
    precision = tp / (tp + fp)
else:
    precision = 0.0


if (precision + tpr) > 0:
    f1_score = (
        2 * precision * tpr
        / (precision + tpr)
    )
else:
    f1_score = 0.0


# ============================================================
# DDoS PREDICTION RATE
# ============================================================

ddos_percentage = (
    np.sum(predicted_labels_int)
    / num_samples
) * 100


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n")

print("=" * 60)
print("BENCHMARK RESULTS")
print("=" * 60)


# ------------------------------------------------------------
# Dataset
# ------------------------------------------------------------

print("\nDataset:")
print(
    f"Number of test samples       : "
    f"{num_samples}"
)

print(
    f"Input shape                  : "
    f"{X.shape}"
)


# ------------------------------------------------------------
# Inference
# ------------------------------------------------------------

print("\nInference:")

print(
    f"Average batch time           : "
    f"{average_batch_time:.6f} sec"
)

print(
    f"Minimum batch time           : "
    f"{minimum_batch_time:.6f} sec"
)

print(
    f"Maximum batch time           : "
    f"{maximum_batch_time:.6f} sec"
)

print(
    f"Standard deviation           : "
    f"{standard_deviation:.6f} sec"
)


# ------------------------------------------------------------
# Throughput
# ------------------------------------------------------------

print("\nThroughput:")

print(
    f"Samples per second           : "
    f"{samples_per_second:.2f}"
)


# ------------------------------------------------------------
# Latency
# ------------------------------------------------------------

print("\nLatency:")

print(
    f"Average latency/sample       : "
    f"{average_latency_per_sample:.8f} sec"
)

print(
    f"Average latency/sample (ms)  : "
    f"{average_latency_ms:.4f} ms"
)


# ------------------------------------------------------------
# Hardware
# ------------------------------------------------------------

print("\nSystem:")

print(
    f"Average CPU utilization      : "
    f"{average_cpu:.2f}%"
)

print(
    f"Average process RAM          : "
    f"{average_memory:.2f} MB"
)

print(
    f"RAM after benchmark          : "
    f"{memory_after:.2f} MB"
)


# ------------------------------------------------------------
# Classification
# ------------------------------------------------------------

print("\nClassification:")

print(
    f"Accuracy                     : "
    f"{accuracy * 100:.2f}%"
)

print(
    f"Precision                    : "
    f"{precision * 100:.2f}%"
)

print(
    f"Recall / TPR                 : "
    f"{tpr * 100:.2f}%"
)

print(
    f"F1 Score                     : "
    f"{f1_score * 100:.2f}%"
)

print(
    f"FPR                          : "
    f"{fpr * 100:.2f}%"
)

print(
    f"TNR                          : "
    f"{tnr * 100:.2f}%"
)

print(
    f"FNR                          : "
    f"{fnr * 100:.2f}%"
)


# ------------------------------------------------------------
# Confusion Matrix
# ------------------------------------------------------------

print("\nConfusion Matrix:")

print(
    f"True Negatives (TN)         : "
    f"{tn}"
)

print(
    f"False Positives (FP)        : "
    f"{fp}"
)

print(
    f"False Negatives (FN)        : "
    f"{fn}"
)

print(
    f"True Positives (TP)         : "
    f"{tp}"
)


# ------------------------------------------------------------
# DDoS rate
# ------------------------------------------------------------

print("\nPrediction Distribution:")

print(
    f"Predicted DDoS traffic      : "
    f"{ddos_percentage:.2f}%"
)


# ============================================================
# FINAL
# ============================================================

print("\n")

print("=" * 60)
print("BENCHMARK COMPLETED")
print("=" * 60)