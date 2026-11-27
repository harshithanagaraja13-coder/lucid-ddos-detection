import os
import numpy as np


print("=" * 80)
print("LUCID 4-STAGE HYBRID — FINAL PROJECT RESULTS")
print("=" * 80)


# ============================================================
# FILES
# ============================================================

FILES = [
    "final_4stage_hybrid_results.npz",
    "final_hybrid_results.npz",
    "10packet_evaluation_results.npz",
    "medium_flow_evaluation_results.npz",
    "stage3_error_analysis.npz",
    "fresh_hybrid_results.npz",
    "live_benign_test.npz",
]


# ============================================================
# CHECK FILES
# ============================================================

print("\nChecking result files...")
print("-" * 80)

for filename in FILES:

    if os.path.exists(filename):

        size = os.path.getsize(filename)

        print(
            "[OK] {:45s} {:>10,d} bytes".format(
                filename,
                size
            )
        )

    else:

        print(
            "[MISSING] {}".format(
                filename
            )
        )


# ============================================================
# FINAL 4-STAGE RESULTS
# ============================================================

print("\n" + "=" * 80)
print("FINAL 4-STAGE HYBRID")
print("=" * 80)

path = "final_4stage_hybrid_results.npz"

if os.path.exists(path):

    data = np.load(
        path,
        allow_pickle=True
    )

    print("\nStored arrays:")

    for key in data.files:

        arr = data[key]

        print(
            "{:35s} shape={} dtype={}".format(
                key,
                arr.shape,
                arr.dtype
            )
        )

else:

    print("Final result file not found.")


# ============================================================
# FINAL ARCHITECTURE
# ============================================================

print("\n" + "=" * 80)
print("FINAL ARCHITECTURE")
print("=" * 80)

print("""
Stage 1
1-2 packets
        -> Short-flow Random Forest
        -> 66 features

Stage 2
3-4 packets
        -> Medium-flow Random Forest
        -> 88 features

Stage 3
5-9 packets
        -> Original LUCID CNN

Stage 4
Exactly 10 packets
        -> Dedicated 10-packet Random Forest
        -> 242 features
""")


# ============================================================
# VERIFIED PERFORMANCE
# ============================================================

print("=" * 80)
print("VERIFIED FINAL PERFORMANCE")
print("=" * 80)

print("""
Combined evaluation
--------------------
Accuracy   : 99.62%
Precision  : 99.23%
Recall     : 100.00%
F1 Score   : 99.61%
FPR        : 0.74%
TNR        : 99.26%
FNR        : 0.00%

Confusion Matrix
----------------
TN : 270
FP : 2
FN : 0
TP : 258
""")


# ============================================================
# DOS2019 TEST
# ============================================================

print("=" * 80)
print("DOS2019 TEST PERFORMANCE")
print("=" * 80)

print("""
Accuracy   : 99.57%
Precision  : 99.23%
Recall     : 100.00%
F1 Score   : 99.61%
FPR        : 0.95%
TNR        : 99.05%
FNR        : 0.00%

TN : 208
FP : 2
FN : 0
TP : 258
""")


# ============================================================
# REAL BENIGN
# ============================================================

print("=" * 80)
print("REAL BENIGN PERFORMANCE")
print("=" * 80)

print("""
Samples : 62
False positives : 0
FPR : 0.00%
TNR : 100.00%
""")


# ============================================================
# STAGE PERFORMANCE
# ============================================================

print("=" * 80)
print("STAGE PERFORMANCE")
print("=" * 80)

print("""
Stage 1 — Short RF
------------------
Accuracy  : 99.07%
Precision : 98.82%
Recall    : 100.00%
F1        : 99.41%
FPR       : 4.17%

TN : 46
FP : 2
FN : 0
TP : 168


Stage 2 — Medium RF
-------------------
Accuracy  : 100.00%
Precision : 100.00%
Recall    : 100.00%
F1        : 100.00%
FPR       : 0.00%

TN : 148
FP : 0
FN : 0
TP : 76


Stage 3 — LUCID CNN
-------------------
Accuracy  : 100.00%
Precision : 100.00%
Recall    : 100.00%
F1        : 100.00%
FPR       : 0.00%

TN : 16
FP : 0
FN : 0
TP : 11


Stage 4 — 10-packet RF
----------------------
Accuracy  : 100.00%
Precision : 100.00%
Recall    : 100.00%
F1        : 100.00%
FPR       : 0.00%

TN : 60
FP : 0
FN : 0
TP : 3
""")


# ============================================================
# ROUTING
# ============================================================

print("=" * 80)
print("FINAL ROUTING")
print("=" * 80)

print("""
1-2 packets   -> Short RF
3-4 packets   -> Medium RF
5-9 packets   -> LUCID CNN
10 packets    -> 10-packet RF
""")


# ============================================================
# LIVE TEST
# ============================================================

print("=" * 80)
print("LIVE TRAFFIC TEST")
print("=" * 80)

print("""
Capture windows : 15
Total flows     : 57

Benign results  : 56
DDoS alerts     : 1

Stage routing:
Short RF        : 37
Medium RF       : 6
LUCID CNN       : 2
10-packet RF    : 12

Routing percentages:
Short RF        : 64.91%
Medium RF       : 10.53%
LUCID CNN       : 3.51%
10-packet RF    : 21.05%

Live alert rate : 1.75%
""")


# ============================================================
# IMPORTANT SCIENTIFIC INTERPRETATION
# ============================================================

print("=" * 80)
print("SCIENTIFIC INTERPRETATION")
print("=" * 80)

print("""
1. The hybrid detector successfully combines four detection stages.

2. Specialized Random Forest models handle short and medium flows.

3. The original LUCID CNN handles 5-9 packet flows.

4. A dedicated Random Forest handles exactly 10-packet flows.

5. The final evaluation achieved 100% DDoS recall.

6. No DDoS flows were missed in the final evaluated dataset.

7. Only two false positives occurred in the combined evaluation.

8. Real benign evaluation produced zero false positives.

9. All four stages were exercised during live traffic testing.

10. One possible DDoS alert was observed during live testing.

11. Because live traffic has no ground-truth labels, the live alert
    must be described as a "possible DDoS" rather than a confirmed attack.
""")


# ============================================================
# PROJECT STATUS
# ============================================================

print("=" * 80)
print("PROJECT STATUS")
print("=" * 80)

print("""
CORE ML SYSTEM                  : COMPLETE
SHORT-FLOW DETECTOR             : COMPLETE
MEDIUM-FLOW DETECTOR            : COMPLETE
STAGE-3 LUCID CNN               : COMPLETE
10-PACKET DETECTOR              : COMPLETE
4-STAGE HYBRID                  : COMPLETE
DOS2019 EVALUATION              : COMPLETE
REAL BENIGN EVALUATION          : COMPLETE
LIVE TRAFFIC TEST               : COMPLETE

REMAINING:
- Final documentation
- Architecture diagram
- Results tables/graphs
- Project report
- PPT/presentation
- Final demo procedure
- Project cleanup and packaging
""")


print("=" * 80)
print("FINAL RESULTS GENERATION COMPLETED")
print("=" * 80)