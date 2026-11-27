import re

src = open("live_hybrid_detector.py", encoding="utf-8").read()

new_capture = """import sys
PCAP_FILE = sys.argv[1]
print("Replaying:", PCAP_FILE)
capture = pyshark.FileCapture(
    PCAP_FILE,
    tshark_path=TSHARK_PATH
)"""

src, n1 = re.subn(
    r"capture = pyshark\.LiveCapture\(.*?\)",
    lambda m: new_capture,
    src,
    count=1,
    flags=re.S,
)

old_msg = r'print("\nNo flows captured.")'
new_msg = 'print("\\nReplay finished: no more packets in file.")\n\n            break'
n2 = src.count(old_msg)
src = src.replace(old_msg, new_msg, 1)

open("replay_hybrid_detector.py", "w", encoding="utf-8").write(src)
print("Capture source replaced:", n1 == 1)
print("Stop-at-end added:", n2 >= 1)
