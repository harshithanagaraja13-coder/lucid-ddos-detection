import subprocess
import json
import sys
from datetime import datetime


# ============================================================
# CONFIGURATION
# ============================================================

TSHARK_PATH = r"C:\Program Files\Wireshark\tshark.exe"

INTERFACE = r"\Device\NPF_{857082FA-B72D-4778-8077-C14BF82A4C3E}"


# ============================================================
# START LIVE CAPTURE
# ============================================================

print("=" * 70)
print("LIVE NETWORK TRAFFIC MONITOR")
print("=" * 70)

print("\nInterface:")
print(INTERFACE)

print("\nStarting TShark...")
print("Press Ctrl+C to stop.\n")


command = [
    TSHARK_PATH,
    "-i",
    INTERFACE,
    "-l",
    "-T",
    "ek",
    "-e",
    "frame.time_epoch",
    "-e",
    "ip.src",
    "-e",
    "ip.dst",
    "-e",
    "ip.proto",
    "-e",
    "frame.len",
    "-e",
    "tcp.srcport",
    "-e",
    "tcp.dstport",
    "-e",
    "udp.srcport",
    "-e",
    "udp.dstport"
]


# ============================================================
# RUN TSHARK
# ============================================================

try:

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1
    )

    print("Live capture started.")
    print("-" * 70)

    packet_count = 0

    for line in process.stdout:

        line = line.strip()

        if not line:
            continue

        try:

            data = json.loads(line)

            layers = data.get("layers", {})

            # ------------------------------------------------
            # Extract fields
            # ------------------------------------------------

            timestamp = layers.get(
                "frame_time_epoch",
                ["N/A"]
            )[0]

            src_ip = layers.get(
                "ip_src",
                ["N/A"]
            )[0]

            dst_ip = layers.get(
                "ip_dst",
                ["N/A"]
            )[0]

            protocol = layers.get(
                "ip_proto",
                ["N/A"]
            )[0]

            frame_length = layers.get(
                "frame_len",
                ["N/A"]
            )[0]

            tcp_src = layers.get(
                "tcp_srcport",
                ["N/A"]
            )[0]

            tcp_dst = layers.get(
                "tcp_dstport",
                ["N/A"]
            )[0]

            udp_src = layers.get(
                "udp_srcport",
                ["N/A"]
            )[0]

            udp_dst = layers.get(
                "udp_dstport",
                ["N/A"]
            )[0]


            # ------------------------------------------------
            # Determine transport ports
            # ------------------------------------------------

            if tcp_src != "N/A":

                src_port = tcp_src
                dst_port = tcp_dst

                transport = "TCP"

            elif udp_src != "N/A":

                src_port = udp_src
                dst_port = udp_dst

                transport = "UDP"

            else:

                src_port = "N/A"
                dst_port = "N/A"

                transport = "OTHER"


            # ------------------------------------------------
            # Timestamp
            # ------------------------------------------------

            try:

                readable_time = datetime.fromtimestamp(
                    float(timestamp)
                ).strftime(
                    "%H:%M:%S.%f"
                )[:-3]

            except:

                readable_time = "N/A"


            # ------------------------------------------------
            # Display
            # ------------------------------------------------

            packet_count += 1

            print(
                f"[{readable_time}] "
                f"{transport:<5} "
                f"{src_ip}:{src_port} "
                f"-> "
                f"{dst_ip}:{dst_port} "
                f"| Length: {frame_length} "
                f"| Packet: {packet_count}"
            )


        except json.JSONDecodeError:

            # Ignore non-JSON output
            continue


except KeyboardInterrupt:

    print("\n\nStopping live capture...")

    try:
        process.terminate()
    except:
        pass

    print(
        f"Total packets observed: "
        f"{packet_count}"
    )

    print("Live capture stopped.")


except FileNotFoundError:

    print(
        "\nERROR: TShark executable was not found."
    )

    print(
        "Expected location:"
    )

    print(TSHARK_PATH)

    sys.exit(1)


except Exception as e:

    print(
        "\nERROR:"
    )

    print(e)

    try:
        process.terminate()
    except:
        pass

    sys.exit(1)