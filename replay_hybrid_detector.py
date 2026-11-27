import os
import pickle
import numpy as np
import pyshark
import requests
from tensorflow.keras.models import load_model

from lucid_dataset_parser import (
    process_live_traffic,
    dataset_to_list_of_fragments
)

from util_functions import (
    static_min_max,
    normalize_and_padding
)

from explanation import generate_explanation


# ============================================================
# CONFIGURATION
# ============================================================

TSHARK_PATH = r"C:\Program Files\Wireshark\tshark.exe"

INTERFACE = (
    r"\Device\NPF_{2126E301-1DEE-4E3D-9199-5661735BE40D}"
)

TIME_WINDOW = 10
MAX_FLOW_LEN = 10

SHORT_MODEL = r".\output\short_flow_detector.pkl"
MEDIUM_MODEL = r".\output\medium_flow_detector.pkl"
TEN_MODEL = r".\output\10packet_detector.pkl"

LUCID_MODEL = (
    r".\output\10t-10n-DOS2019-LUCID.h5"
)

THRESHOLD = 0.5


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
# FLOW LENGTH
# ============================================================

def get_flow_length(X):

    return np.count_nonzero(
        np.sum(np.abs(X), axis=2),
        axis=1
    )

# ============================================================
# FASTAPI LIVE API CONFIGURATION
# ============================================================

API_URL = "http://127.0.0.1:8000"

SEND_TO_API = True


def send_detection_to_api(
    flow_id,
    flow_length,
    stage,
    probability,
    prediction,
    explanation=None
):
    """
    Send one live detection result to FastAPI.

    This does NOT affect the ML prediction.
    If the API is unavailable, the detector continues running.
    """

    stage_names = {
        "SHORT_RF": "Short-flow Random Forest",
        "MEDIUM_RF": "Medium-flow Random Forest",
        "LUCID_CNN": "Original LUCID CNN",
        "TEN_PACKET_RF": "10-Packet Random Forest",
        "10_PACKET_RF": "10-Packet Random Forest"
    }

    payload = {
        "flow_id": int(flow_id),

        "flow_length": int(flow_length),

        "stage": str(stage),

        "stage_name": stage_names.get(
            str(stage),
            str(stage)
        ),

        "probability": float(probability),

        "prediction": str(prediction).upper(),

        "explanation": explanation
    }

    try:

        response = requests.post(
            API_URL + "/api/detection",
            json=payload,
            timeout=2
        )

        if response.status_code == 200:

            return True

        print(
            "\nAPI error:",
            response.status_code
        )

        return False

    except requests.exceptions.RequestException as e:

        print(
            "\nAPI connection failed:",
            e
        )

        return False
# ============================================================
# SHORT-FLOW FEATURES
# 1-2 packets
#
# 6 groups x 11 = 66
# ============================================================

def extract_short_features(X):

    features = []

    # P1
    for j in range(11):
        features.append(X[:, 0, j])

    # P2
    for j in range(11):
        features.append(X[:, 1, j])

    # LAST
    for j in range(11):
        features.append(X[:, 1, j])

    # MEAN
    mean_x = np.mean(
        X[:, :2, :],
        axis=1
    )

    for j in range(11):
        features.append(mean_x[:, j])

    # STD
    std_x = np.std(
        X[:, :2, :],
        axis=1
    )

    for j in range(11):
        features.append(std_x[:, j])

    # P1 -> P2 difference
    diff = (
        X[:, 1, :] -
        X[:, 0, :]
    )

    for j in range(11):
        features.append(diff[:, j])

    return np.column_stack(
        features
    ).astype(np.float32)


# ============================================================
# MEDIUM-FLOW FEATURES
# 3-4 packets
#
# P1 + P2 + P3 + LAST
# MEAN + STD
# DIFF12 + DIFF23
#
# 8 groups x 11 = 88
# ============================================================

def extract_medium_features(X):

    all_features = []

    for flow in X:

        packets = flow[:4]

        p1 = packets[0]
        p2 = packets[1]
        p3 = packets[2]

        plast = packets[-1]

        features = []

        # P1
        for value in p1:
            features.append(value)

        # P2
        for value in p2:
            features.append(value)

        # P3
        for value in p3:
            features.append(value)

        # LAST
        for value in plast:
            features.append(value)

        # MEAN
        mean_values = np.mean(
            packets,
            axis=0
        )

        for value in mean_values:
            features.append(value)

        # STD
        std_values = np.std(
            packets,
            axis=0
        )

        for value in std_values:
            features.append(value)

        # P1 -> P2
        diff12 = p2 - p1

        for value in diff12:
            features.append(value)

        # P2 -> P3
        diff23 = p3 - p2

        for value in diff23:
            features.append(value)

        all_features.append(features)

    return np.asarray(
        all_features,
        dtype=np.float32
    )


# ============================================================
# 10-PACKET FEATURES
#
# P1 ... P10 = 110
# LAST        = 11
# MEAN        = 11
# STD         = 11
# DIFF        = 99
#
# TOTAL = 242
# ============================================================

def extract_10packet_features(X):

    all_features = []

    for flow in X:

        packets = flow[:10]

        features = []

        # P1 ... P10
        for packet in packets:

            for value in packet:
                features.append(value)

        # LAST
        last_packet = packets[-1]

        for value in last_packet:
            features.append(value)

        # MEAN
        mean_values = np.mean(
            packets,
            axis=0
        )

        for value in mean_values:
            features.append(value)

        # STD
        std_values = np.std(
            packets,
            axis=0
        )

        for value in std_values:
            features.append(value)

        # P1->P2 ... P9->P10
        for i in range(9):

            diff = (
                packets[i + 1] -
                packets[i]
            )

            for value in diff:
                features.append(value)

        all_features.append(features)

    return np.asarray(
        all_features,
        dtype=np.float32
    )


# ============================================================
# LOAD RF MODEL
# ============================================================

def load_rf(path, name):

    print("\nLoading {}...".format(name))

    with open(path, "rb") as f:

        obj = pickle.load(f)

    if isinstance(obj, dict):

        model = obj["model"]

        threshold = obj.get(
            "threshold",
            THRESHOLD
        )

        feature_count = obj.get(
            "feature_count",
            None
        )

    else:

        model = obj
        threshold = THRESHOLD
        feature_count = None

    print(
        "{} classifier:".format(name),
        type(model)
    )

    print(
        "{} expected features:".format(name),
        model.n_features_in_
    )

    print(
        "{} threshold:".format(name),
        threshold
    )

    if feature_count is not None:

        print(
            "{} stored features:".format(name),
            feature_count
        )

    if feature_count is not None:

        if feature_count != model.n_features_in_:

            raise ValueError(
                "{} feature-count mismatch.".format(name)
            )

    return model, threshold


# ============================================================
# LOAD MODELS
# ============================================================

print("=" * 78)
print("REAL-TIME 4-STAGE HYBRID LUCID DDOS DETECTOR")
print("=" * 78)

print("\nArchitecture:")
print("1-2 packets  -> Short RF")
print("3-4 packets  -> Medium RF")
print("5-9 packets  -> Original LUCID CNN")
print("10 packets   -> 10-packet RF")


short_model, short_threshold = load_rf(
    SHORT_MODEL,
    "Short detector"
)

medium_model, medium_threshold = load_rf(
    MEDIUM_MODEL,
    "Medium detector"
)

ten_model, ten_threshold = load_rf(
    TEN_MODEL,
    "10-packet detector"
)


# ============================================================
# LOAD CNN
# ============================================================

print("\nLoading LUCID CNN...")

lucid_model = load_model(
    LUCID_MODEL,
    compile=False
)

print("LUCID CNN loaded.")
print("Input:", lucid_model.input_shape)
print("Output:", lucid_model.output_shape)


# ============================================================
# START LIVE CAPTURE
# ============================================================

print("\n" + "=" * 78)
print("STARTING LIVE TRAFFIC CAPTURE")
print("=" * 78)

print("\nInterface:")
print(INTERFACE)

print("\nTime window:", TIME_WINDOW, "seconds")

print("\nPress Ctrl+C to stop.")

import sys
PCAP_FILE = sys.argv[1]
print("Replaying:", PCAP_FILE)
capture = pyshark.FileCapture(
    PCAP_FILE,
    tshark_path=TSHARK_PATH
)


# ============================================================
# GLOBAL LIVE FLOW COUNTER
# ============================================================

# Keeps flow IDs unique across all 10-second capture windows.
next_flow_id = 1


try:

    while True:

        print("\n" + "=" * 78)
        print("CAPTURING NEW {}-SECOND WINDOW".format(
            TIME_WINDOW
        ))
        print("=" * 78)

        try:

            samples = process_live_traffic(
                capture,
                "DOS2019",
                None,
                MAX_FLOW_LEN,
                traffic_type="all",
                time_window=TIME_WINDOW
            )

        except KeyboardInterrupt:

            raise

        except Exception as e:

            print(
                "\nCapture error:",
                e
            )

            continue


        if samples is None or len(samples) == 0:

            print("\nReplay finished: no more packets in file.")

            break

            continue


        print(
            "\nFlows returned:",
            len(samples)
        )


        # ====================================================
        # CONVERT TO LUCID FEATURES
        # ====================================================

        X_raw, _, keys = (
            dataset_to_list_of_fragments(
                samples
            )
        )


        mins, maxs = static_min_max(
            TIME_WINDOW
        )


        X = normalize_and_padding(
            X_raw,
            mins,
            maxs,
            MAX_FLOW_LEN
        )


        X = np.asarray(
            X,
            dtype=np.float32
        )


        lengths = get_flow_length(
            X
        )


        print(
            "\nFlow length distribution:"
        )

        unique_lengths, counts = np.unique(
            lengths,
            return_counts=True
        )

        for length, count in zip(
            unique_lengths,
            counts
        ):

            print(
                "Length {:2d}: {:4d}".format(
                    int(length),
                    int(count)
                )
            )


        # ====================================================
        # PREDICTION ARRAYS
        # ====================================================

        predictions = np.zeros(
            len(X),
            dtype=int
        )

        probabilities = np.zeros(
            len(X),
            dtype=np.float32
        )

        stages = np.empty(
            len(X),
            dtype=object
        )


        # ====================================================
        # STAGE 1
        # ====================================================

        mask_short = (
            (lengths >= 1) &
            (lengths <= 2)
        )

        short_indices = np.where(
            mask_short
        )[0]


        if len(short_indices) > 0:

            X_short = X[
                short_indices
            ]

            short_features = (
                extract_short_features(
                    X_short
                )
            )

            print(
                "\nStage 1 — Short RF:",
                short_features.shape
            )

            short_prob = (
                short_model.predict_proba(
                    short_features
                )[:, 1]
            )

            short_pred = (
                short_prob >=
                short_threshold
            ).astype(int)


            predictions[
                short_indices
            ] = short_pred

            probabilities[
                short_indices
            ] = short_prob

            stages[
                short_indices
            ] = "SHORT_RF"


        # ====================================================
        # STAGE 2
        # ====================================================

        mask_medium = (
            (lengths >= 3) &
            (lengths <= 4)
        )

        medium_indices = np.where(
            mask_medium
        )[0]


        if len(medium_indices) > 0:

            X_medium = X[
                medium_indices
            ]

            medium_features = (
                extract_medium_features(
                    X_medium
                )
            )

            print(
                "\nStage 2 — Medium RF:",
                medium_features.shape
            )

            medium_prob = (
                medium_model.predict_proba(
                    medium_features
                )[:, 1]
            )

            medium_pred = (
                medium_prob >=
                medium_threshold
            ).astype(int)


            predictions[
                medium_indices
            ] = medium_pred

            probabilities[
                medium_indices
            ] = medium_prob

            stages[
                medium_indices
            ] = "MEDIUM_RF"


        # ====================================================
        # STAGE 3
        # 5-9 PACKETS
        # ====================================================

        mask_cnn = (
            (lengths >= 5) &
            (lengths <= 9)
        )

        cnn_indices = np.where(
            mask_cnn
        )[0]


        if len(cnn_indices) > 0:

            X_cnn = X[
                cnn_indices
            ]

            X_cnn = X_cnn.reshape(
                X_cnn.shape[0],
                X_cnn.shape[1],
                X_cnn.shape[2],
                1
            )

            print(
                "\nStage 3 — LUCID CNN:",
                X_cnn.shape
            )

            cnn_prob = (
                lucid_model.predict(
                    X_cnn,
                    verbose=0
                ).reshape(-1)
            )

            cnn_pred = (
                cnn_prob >=
                THRESHOLD
            ).astype(int)


            predictions[
                cnn_indices
            ] = cnn_pred

            probabilities[
                cnn_indices
            ] = cnn_prob

            stages[
                cnn_indices
            ] = "LUCID_CNN"


        # ====================================================
        # STAGE 4
        # EXACTLY 10 PACKETS
        # ====================================================

        mask_ten = (
            lengths == 10
        )

        ten_indices = np.where(
            mask_ten
        )[0]


        if len(ten_indices) > 0:

            X_ten = X[
                ten_indices
            ]

            ten_features = (
                extract_10packet_features(
                    X_ten
                )
            )

            print(
                "\nStage 4 — 10-packet RF:",
                ten_features.shape
            )

            ten_prob = (
                ten_model.predict_proba(
                    ten_features
                )[:, 1]
            )

            ten_pred = (
                ten_prob >=
                ten_threshold
            ).astype(int)


            predictions[
                ten_indices
            ] = ten_pred

            probabilities[
                ten_indices
            ] = ten_prob

            stages[
                ten_indices
            ] = "TEN_PACKET_RF"


        # ====================================================
        # RESULTS
        # ====================================================

        print("\n" + "=" * 78)
        print("LIVE HYBRID RESULTS")
        print("=" * 78)


        for i in range(len(X)):

            label = (
                "DDOS"
                if predictions[i] == 1
                else "BENIGN"
            )

            current_flow_id = next_flow_id

            print(
                "{:4d} | Flow ID {:4d} | Length {:2d} | "
                "{:14s} | Probability {:.6f} | {}".format(
                    i,
                    current_flow_id,
                    int(lengths[i]),
                    str(stages[i]),
                    float(probabilities[i]),
                    label
                )
            )

            # ====================================================
            # GENERATE EXPLANATION
            # ====================================================

            explanation = generate_explanation(
                prediction=label,
                probability=float(probabilities[i]),
                flow_length=int(lengths[i])
            )

            # ====================================================
            # SEND REAL DETECTION TO FASTAPI
            # ====================================================

            if SEND_TO_API:

                api_success = send_detection_to_api(
                    flow_id=current_flow_id,
                    flow_length=int(lengths[i]),
                    stage=str(stages[i]),
                    probability=float(probabilities[i]),
                    prediction=label,
                    explanation=explanation
                )

                if api_success:

                    print(
                        "       -> FastAPI: detection accepted"
                    )

                else:

                    print(
                        "       -> FastAPI: unavailable"
                    )

            # Move to the next globally unique flow ID.
            next_flow_id += 1


        # ====================================================
        # SUMMARY
        # ====================================================

        benign_count = np.sum(
            predictions == 0
        )

        ddos_count = np.sum(
            predictions == 1
        )


        print("\n" + "=" * 78)
        print("WINDOW SUMMARY")
        print("=" * 78)

        print(
            "Total flows :",
            len(X)
        )

        print(
            "Benign      :",
            int(benign_count)
        )

        print(
            "DDoS        :",
            int(ddos_count)
        )


        print("\nStage routing:")

        print(
            "Short RF    :",
            len(short_indices)
        )

        print(
            "Medium RF   :",
            len(medium_indices)
        )

        print(
            "LUCID CNN   :",
            len(cnn_indices)
        )

        print(
            "10-packet RF:",
            len(ten_indices)
        )


        # ====================================================
        # ALERT
        # ====================================================

        if ddos_count > 0:

            print("\n" + "!" * 78)
            print(
                "WARNING: POSSIBLE DDOS TRAFFIC DETECTED"
            )
            print(
                "DDoS-like flows:",
                int(ddos_count)
            )
            print("!" * 78)

        else:

            print(
                "\nNo DDoS flows detected in this window."
            )


except KeyboardInterrupt:

    print("\n\nStopping detector...")


finally:

    capture.close()

    print(
        "\nLive capture closed."
    )

    print(
        "Detector stopped."
    )