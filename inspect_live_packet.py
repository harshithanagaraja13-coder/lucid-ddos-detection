import pyshark

TSHARK_PATH = r"C:\Program Files\Wireshark\tshark.exe"

INTERFACE = (
    r"\Device\NPF_{857082FA-B72D-4778-8077-C14BF82A4C3E}"
)

print("=" * 70)
print("LUCID LIVE PACKET FEATURE INSPECTION")
print("=" * 70)

print("\nStarting capture...")
print("Generate normal DNS/web traffic.")
print("The program will inspect the first IPv4 UDP packet.")
print("Press Ctrl+C to stop.\n")

capture = pyshark.LiveCapture(
    interface=INTERFACE,
    tshark_path=TSHARK_PATH
)

try:

    for pkt in capture.sniff_continuously():

        try:

            # Only inspect IPv4 UDP packets
            if not hasattr(pkt, "ip"):
                continue

            if not hasattr(pkt, "udp"):
                continue

            print("=" * 70)

            print("PACKET FOUND")

            print("=" * 70)

            print("\nSource IP:")
            print(pkt.ip.src)

            print("\nDestination IP:")
            print(pkt.ip.dst)

            print("\nIP protocol:")
            print(pkt.ip.proto)

            print("\nHighest layer:")
            print(pkt.highest_layer)

            print("\nFrame protocols:")
            print(pkt.frame_info.protocols)

            print("\nIP length:")
            print(pkt.ip.len)

            print("\nUDP source port:")
            print(pkt.udp.srcport)

            print("\nUDP destination port:")
            print(pkt.udp.dstport)

            print("\nUDP length:")
            print(pkt.udp.length)

            print("\nTimestamp:")
            print(pkt.sniff_timestamp)

            print("\nComplete packet:")
            print(pkt)

            print("\n")

            break

        except AttributeError:

            continue

finally:

    capture.close()

print("=" * 70)
print("INSPECTION COMPLETED")
print("=" * 70)