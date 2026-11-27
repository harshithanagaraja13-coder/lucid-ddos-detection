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


TSHARK_PATH = r"C:\Program Files\Wireshark\tshark.exe"

INTERFACE = (
    r"\Device\NPF_{857082FA-B72D-4778-8077-C14BF82A4C3E}"
)

TIME_WINDOW = 10
MAX_FLOW_LEN = 10
WINDOWS = 30

OUTPUT_FILE = "fresh_live_samples.npz"


print("=" * 70)
print("FRESH UNSEEN BENIGN TRAFFIC COLLECTION")
print("=" * 70)

print("\nWindows:", WINDOWS)
print("Duration:", WINDOWS * TIME_WINDOW, "seconds")

print("\nGenerate ONLY normal traffic:")
print("  - Browse websites")
print("  - Google searches")
print("  - YouTube")
print("  - GitHub")
print("  - Normal downloads")
print("  - Normal applications")
print("  - Windows background traffic")

print("\nIMPORTANT:")
print("This dataset must NOT be used for training.")
print("It is a completely fresh evaluation dataset.")

print("\nStarting in 5 seconds...")
import time
time.sleep(5)


all_X = []
all_keys = []


for window in range(WINDOWS):

    print("\n" + "-" * 70)
    print("WINDOW {}/{}".format(window + 1, WINDOWS))
    print("Collecting for {} seconds...".format(TIME_WINDOW))

    capture = pyshark.LiveCapture(
        interface=INTERFACE,
        tshark_path=TSHARK_PATH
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

        print("Flows returned:", len(samples))

        if len(samples) == 0:
            print("No flows in this window.")
            continue

        X_raw, _, keys = dataset_to_list_of_fragments(
            samples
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

        X = np.array(
            X,
            dtype=np.float32
        )

        print("Processed samples:", X.shape[0])

        all_X.extend(X)

        all_keys.extend(keys)

    except Exception as e:

        print("ERROR:", e)

    finally:

        capture.close()


# ============================================================
# SAVE FINAL DATASET
# ============================================================

print("\n" + "=" * 70)
print("COLLECTION COMPLETED")
print("=" * 70)


if len(all_X) == 0:

    print("\nERROR: No samples collected.")
    raise SystemExit(1)


X_final = np.array(
    all_X,
    dtype=np.float32
)

keys_final = np.array(
    all_keys,
    dtype=object
)


np.savez(
    OUTPUT_FILE,
    X=X_final,
    keys=keys_final
)


print("\nTotal fresh live samples:", len(X_final))
print("Feature shape:", X_final.shape)

print("\nSaved:")
print(OUTPUT_FILE)

print("\nFirst 20 flows:")

for i, key in enumerate(keys_final[:20]):
    print(i, key)


print("\n" + "=" * 70)
print("FRESH DATASET READY")
print("=" * 70)