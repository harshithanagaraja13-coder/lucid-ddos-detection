import os
import time
import numpy as np
import pyshark

from tensorflow.keras.models import load_model

from lucid_dataset_parser import (
    process_live_traffic,
    dataset_to_list_of_fragments
)

from util_functions import (
    static_min_max,
    normalize_and_padding
)


# ============================================================
# CONFIGURATION
# ============================================================

TSHARK_PATH = r"C:\Program Files\Wireshark\tshark.exe"

INTERFACE = (
    r"\Device\NPF_{857082FA-B72D-4778-8077-C14BF82A4C3E}"
)

MODEL_PATH = (
    r".\output\10t-10n-DOS2019-LUCID.h5"
)

TIME_WINDOW = 10
MAX_FLOW_LEN = 10


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("LUCID LIVE FEATURE DIAGNOSTIC")
print("=" * 70)


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading model...")

model = load_model(MODEL_PATH)

print("Model loaded.")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)


# ============================================================
# NORMALIZATION
# ============================================================

mins, maxs = static_min_max(
    TIME_WINDOW
)


# ============================================================
# START CAPTURE
# ============================================================

print("\nStarting live capture...")
print("Capture window:", TIME_WINDOW, "seconds")
print("Press Ctrl+C to stop.")

capture = pyshark.LiveCapture(
    interface=INTERFACE,
    tshark_path=TSHARK_PATH
)


try:

    # --------------------------------------------------------
    # Collect one live window
    # --------------------------------------------------------

    print("\nCollecting traffic...")

    samples = process_live_traffic(
        capture,
        "DOS2019",
        None,
        MAX_FLOW_LEN,
        traffic_type="all",
        time_window=TIME_WINDOW
    )


    print(
        "\nFlows returned:",
        len(samples)
    )


    if len(samples) == 0:

        print(
            "No usable flows were found."
        )

        raise SystemExit


    # --------------------------------------------------------
    # Convert to fragments
    # --------------------------------------------------------

    X_raw, _, keys = (
        dataset_to_list_of_fragments(
            samples
        )
    )


    print(
        "Flow fragments:",
        len(X_raw)
    )


    # --------------------------------------------------------
    # Inspect raw features
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("RAW FEATURE DATA")
    print("=" * 70)


    for i, sample in enumerate(X_raw):

        print("\n")
        print("-" * 70)

        print(
            f"FLOW {i + 1}"
        )

        print(
            "Flow key:",
            keys[i]
        )

        print(
            "Raw shape:",
            sample.shape
        )

        print(
            "Raw features:"
        )

        np.set_printoptions(
            precision=6,
            suppress=True
        )

        print(sample)


    # --------------------------------------------------------
    # Normalize and pad
    # --------------------------------------------------------

    X_normalized = normalize_and_padding(
        X_raw,
        mins,
        maxs,
        MAX_FLOW_LEN
    )


    X_normalized = np.array(
        X_normalized,
        dtype=np.float32
    )


    print("\n")
    print("=" * 70)
    print("NORMALIZED FEATURE DATA")
    print("=" * 70)


    for i in range(
        len(X_normalized)
    ):

        print("\n")
        print("-" * 70)

        print(
            f"FLOW {i + 1}"
        )

        print(
            "Flow key:",
            keys[i]
        )

        print(
            "Normalized shape:",
            X_normalized[i].shape
        )

        print(
            X_normalized[i]
        )


    # --------------------------------------------------------
    # Prepare CNN input
    # --------------------------------------------------------

    X_model = np.expand_dims(
        X_normalized,
        axis=3
    )


    print("\n")
    print("=" * 70)
    print("MODEL INPUT")
    print("=" * 70)

    print(
        "Model input shape:",
        X_model.shape
    )


    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    print("\nRunning model prediction...")

    start = time.perf_counter()

    predictions = model.predict(
        X_model,
        batch_size=2048,
        verbose=0
    )

    prediction_time = (
        time.perf_counter()
        - start
    )


    probabilities = np.squeeze(
        predictions
    )


    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("MODEL RESULTS")
    print("=" * 70)

    print(
        "Inference time:",
        f"{prediction_time * 1000:.3f}",
        "ms"
    )


    for i in range(
        len(probabilities)
    ):

        probability = float(
            probabilities[i]
        )

        prediction = (
            probability > 0.5
        )


        if prediction:

            label = "DDOS"

            confidence = (
                probability * 100
            )

        else:

            label = "BENIGN"

            confidence = (
                (1 - probability) * 100
            )


        print("\n")
        print("-" * 70)

        print(
            "Flow:",
            keys[i]
        )

        print(
            "Prediction:",
            label
        )

        print(
            "Probability:",
            f"{probability:.6f}"
        )

        print(
            "Confidence:",
            f"{confidence:.2f}%"
        )


    print("\n")
    print("=" * 70)
    print("DIAGNOSTIC COMPLETED")
    print("=" * 70)


except KeyboardInterrupt:

    print("\nDiagnostic stopped by user.")


finally:

    try:

        capture.close()

    except Exception:

        pass