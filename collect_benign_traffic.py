import time
import csv
import numpy as np
import pyshark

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

TIME_WINDOW = 10
MAX_FLOW_LEN = 10

NUMBER_OF_WINDOWS = 30

OUTPUT_FILE = "benign_live_samples.npz"


# ============================================================
# START
# ============================================================

print("=" * 75)
print("LUCID BENIGN LIVE TRAFFIC COLLECTION")
print("=" * 75)

print()
print("Interface:")
print(INTERFACE)

print()
print("Windows:")
print(NUMBER_OF_WINDOWS)

print()
print("Duration:")
print(NUMBER_OF_WINDOWS * TIME_WINDOW, "seconds")

print()
print("Generate normal traffic while this runs.")
print("Examples:")
print("  - Browse normal websites")
print("  - Open YouTube")
print("  - Search Google")
print("  - Use normal applications")
print("  - Let Windows background traffic run")

print()
print("Starting capture in 5 seconds...")

time.sleep(5)


# ============================================================
# STORAGE
# ============================================================

all_X = []
all_keys = []


# ============================================================
# CAPTURE
# ============================================================

capture = pyshark.LiveCapture(
    interface=INTERFACE,
    tshark_path=TSHARK_PATH
)


try:

    for window in range(
        1,
        NUMBER_OF_WINDOWS + 1
    ):

        print()
        print("-" * 75)

        print(
            f"WINDOW {window}/{NUMBER_OF_WINDOWS}"
        )

        print(
            "Collecting for",
            TIME_WINDOW,
            "seconds..."
        )


        try:

            samples = process_live_traffic(
                capture,
                "DOS2019",
                None,
                MAX_FLOW_LEN,
                traffic_type="all",
                time_window=TIME_WINDOW
            )


            print(
                "Flows:",
                len(samples)
            )


            if len(samples) == 0:

                print(
                    "No flows found."
                )

                continue


            X_raw, _, keys = (
                dataset_to_list_of_fragments(
                    samples
                )
            )


            mins, maxs = (
                static_min_max(
                    TIME_WINDOW
                )
            )


            X = normalize_and_padding(
                X_raw,
                mins,
                maxs,
                MAX_FLOW_LEN
            )


            X = np.array(
                X,
                dtype=np.float32
            )


            all_X.append(
                X
            )


            all_keys.extend(
                keys
            )


        except Exception as e:

            print(
                "Window error:",
                e
            )


finally:

    capture.close()


# ============================================================
# COMBINE
# ============================================================

if len(all_X) == 0:

    print()
    print("No traffic collected.")

    raise SystemExit


X_final = np.concatenate(
    all_X,
    axis=0
)


# ============================================================
# SAVE
# ============================================================

np.savez(
    OUTPUT_FILE,
    X=X_final,
    keys=np.array(
        all_keys,
        dtype=object
    )
)


# ============================================================
# RESULTS
# ============================================================

print()
print("=" * 75)
print("COLLECTION COMPLETED")
print("=" * 75)

print()
print(
    "Total live flow samples:",
    X_final.shape[0]
)

print(
    "Feature shape:",
    X_final.shape
)

print()
print(
    "Saved:",
    OUTPUT_FILE
)

print()
print("=" * 75)