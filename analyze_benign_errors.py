import numpy as np
from collections import Counter, defaultdict


# ============================================================
# CONFIGURATION
# ============================================================

LIVE_PATH = "benign_live_samples.npz"
PREDICTIONS_PATH = "benign_live_predictions.csv"


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 75)
print("BENIGN LIVE FALSE-POSITIVE ANALYSIS")
print("=" * 75)

data = np.load(
    LIVE_PATH,
    allow_pickle=True
)

X = np.array(
    data["X"],
    dtype=np.float32
)

keys = data["keys"]


results = np.loadtxt(
    PREDICTIONS_PATH,
    delimiter=",",
    skiprows=1
)

probabilities = results[:, 1]
predictions = results[:, 2].astype(int)


# ============================================================
# BASIC INFORMATION
# ============================================================

print("\nTotal samples:", len(X))


# ============================================================
# FLOW INFORMATION
# ============================================================

print("\n")
print("=" * 75)
print("FLOW TYPE ANALYSIS")
print("=" * 75)


protocol_counter = Counter()
destination_port_counter = Counter()
source_destination_counter = Counter()


for key in keys:

    src_ip = str(key[0])
    src_port = int(key[1])
    dst_ip = str(key[2])
    dst_port = int(key[3])
    protocol = int(key[4])

    protocol_name = {
        6: "TCP",
        17: "UDP",
        1: "ICMP"
    }.get(protocol, str(protocol))

    protocol_counter[protocol_name] += 1
    destination_port_counter[dst_port] += 1

    source_destination_counter[
        (dst_ip, dst_port, protocol_name)
    ] += 1


print("\nProtocol distribution:")

for protocol, count in protocol_counter.most_common():

    print(
        f"{protocol:<10} : {count}"
    )


print("\nTop destination ports:")

for port, count in destination_port_counter.most_common(15):

    print(
        f"Port {port:<6} : {count}"
    )


# ============================================================
# FALSE POSITIVE ANALYSIS
# ============================================================

print("\n")
print("=" * 75)
print("FALSE POSITIVE ANALYSIS")
print("=" * 75)


fp_indices = np.where(
    predictions == 1
)[0]


fp_protocol_counter = Counter()
fp_port_counter = Counter()
fp_destination_counter = Counter()


for index in fp_indices:

    key = keys[index]

    src_ip = str(key[0])
    src_port = int(key[1])
    dst_ip = str(key[2])
    dst_port = int(key[3])
    protocol = int(key[4])

    protocol_name = {
        6: "TCP",
        17: "UDP",
        1: "ICMP"
    }.get(protocol, str(protocol))

    fp_protocol_counter[protocol_name] += 1
    fp_port_counter[dst_port] += 1

    fp_destination_counter[
        (dst_ip, dst_port, protocol_name)
    ] += 1


print(
    "\nTotal false positives:",
    len(fp_indices)
)


print("\nFalse positives by protocol:")

for protocol, count in fp_protocol_counter.most_common():

    percentage = (
        count / len(fp_indices)
    ) * 100

    print(
        f"{protocol:<10} : "
        f"{count:<5} "
        f"({percentage:.2f}%)"
    )


print("\nFalse positives by destination port:")

for port, count in fp_port_counter.most_common(15):

    percentage = (
        count / len(fp_indices)
    ) * 100

    print(
        f"Port {port:<6} : "
        f"{count:<5} "
        f"({percentage:.2f}%)"
    )


# ============================================================
# DESTINATION BREAKDOWN
# ============================================================

print("\n")
print("=" * 75)
print("TOP FALSE-POSITIVE DESTINATIONS")
print("=" * 75)


for (
    destination,
    count
) in fp_destination_counter.most_common(20):

    dst_ip, dst_port, protocol = destination

    print(
        f"{dst_ip:<18} "
        f"Port {dst_port:<6} "
        f"{protocol:<5} : "
        f"{count}"
    )


# ============================================================
# PROBABILITY BY PROTOCOL
# ============================================================

print("\n")
print("=" * 75)
print("PROBABILITY BY PROTOCOL")
print("=" * 75)


protocol_probabilities = defaultdict(list)


for index, key in enumerate(keys):

    protocol = int(key[4])

    protocol_name = {
        6: "TCP",
        17: "UDP",
        1: "ICMP"
    }.get(protocol, str(protocol))

    protocol_probabilities[
        protocol_name
    ].append(
        probabilities[index]
    )


for protocol, values in protocol_probabilities.items():

    values = np.array(values)

    print(
        f"\n{protocol}"
    )

    print(
        "  Samples:",
        len(values)
    )

    print(
        "  Mean probability:",
        f"{np.mean(values):.6f}"
    )

    print(
        "  Min:",
        f"{np.min(values):.6f}"
    )

    print(
        "  Max:",
        f"{np.max(values):.6f}"
    )

    print(
        "  Predicted DDoS:",
        np.sum(values > 0.5)
    )


# ============================================================
# PACKET COUNT ANALYSIS
# ============================================================

print("\n")
print("=" * 75)
print("FLOW LENGTH ANALYSIS")
print("=" * 75)


lengths = np.count_nonzero(
    np.sum(X, axis=2),
    axis=1
)


for length in sorted(
    np.unique(lengths)
):

    mask = (
        lengths == length
    )

    total = np.sum(mask)

    ddos = np.sum(
        predictions[mask] == 1
    )

    benign = total - ddos

    print(
        f"{length:2d} packets : "
        f"{total:3d} samples | "
        f"BENIGN {benign:3d} | "
        f"DDoS {ddos:3d}"
    )


# ============================================================
# HIGH CONFIDENCE ERRORS
# ============================================================

print("\n")
print("=" * 75)
print("HIGH-CONFIDENCE FALSE POSITIVES")
print("=" * 75)


high_indices = fp_indices[
    probabilities[fp_indices] >= 0.90
]


print(
    "Count:",
    len(high_indices)
)


print(
    "\nThese are especially important because "
    "the model is very confident they are DDoS."
)


# ============================================================
# SUMMARY
# ============================================================

print("\n")
print("=" * 75)
print("ANALYSIS COMPLETED")
print("=" * 75)