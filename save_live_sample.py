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


print("=" * 70)
print("SAVE LIVE LUCID SAMPLES")
print("=" * 70)

print("\nStarting capture...")
print("Collecting one 10-second window...")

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

    print(
        "Flows returned:",
        len(samples)
    )

    if len(samples) == 0:

        print("No flows captured.")

        raise SystemExit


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


    X = np.array(
        X,
        dtype=np.float32
    )


    # Save both feature matrices and flow identifiers
    np.savez(
        "live_samples.npz",
        X=X,
        keys=np.array(
            keys,
            dtype=object
        )
    )


    print("\nSaved successfully.")

    print(
        "File: live_samples.npz"
    )

    print(
        "Samples:",
        X.shape
    )


    print("\nCaptured flows:")

    for i, key in enumerate(keys):

        print(
            i,
            key
        )


finally:

    capture.close()


print("\n" + "=" * 70)
print("COMPLETED")
print("=" * 70)