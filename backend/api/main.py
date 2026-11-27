from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime
from typing import List, Dict, Any


# ============================================================
# APPLICATION
# ============================================================

app = FastAPI(
    title="LUCID 4-Stage Hybrid DDoS Detection API",
    version="1.0.0"
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# SYSTEM STATE
# ============================================================

DETECTOR_STATE = {
    "status": "online",
    "architecture": "4-stage hybrid",
    "last_update": datetime.now().isoformat()
}


# ============================================================
# PERFORMANCE
# ============================================================

PERFORMANCE = {
    "accuracy": 99.62,
    "precision": 99.23,
    "recall": 100.00,
    "f1": 99.61,
    "fpr": 0.74,
    "fnr": 0.00
}


# ============================================================
# LIVE STATISTICS
# ============================================================

STATISTICS = {
    "total_flows": 0,
    "benign": 0,
    "ddos_alerts": 0,

    "routing": {
        "short_rf": 0,
        "medium_rf": 0,
        "lucid_cnn": 0,
        "ten_packet_rf": 0
    }
}


# ============================================================
# LATEST DETECTION
# ============================================================

LATEST_DETECTION = None


# ============================================================
# DETECTION HISTORY
# ============================================================

DETECTION_HISTORY: List[Dict[str, Any]] = []

MAX_HISTORY = 100


# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root():

    return {
        "name": "LUCID 4-Stage Hybrid DDoS Detection API",
        "status": "online",
        "timestamp": datetime.now().isoformat()
    }


# ============================================================
# HEALTH
# ============================================================

@app.get("/api/health")
def health():

    return {
        "status": "online",
        "detector": "4-stage hybrid",
        "timestamp": datetime.now().isoformat()
    }


# ============================================================
# SYSTEM INFORMATION
# ============================================================

@app.get("/api/system")
def system():

    return {
        "status": "online",

        "architecture": {

            "stage1": {
                "flow_length": "1-2",
                "model": "Short-flow Random Forest",
                "features": 66
            },

            "stage2": {
                "flow_length": "3-4",
                "model": "Medium-flow Random Forest",
                "features": 88
            },

            "stage3": {
                "flow_length": "5-9",
                "model": "Original LUCID CNN",
                "features": 11
            },

            "stage4": {
                "flow_length": "10",
                "model": "10-packet Random Forest",
                "features": 242
            }
        }
    }


# ============================================================
# STATISTICS
# ============================================================

@app.get("/api/statistics")
def statistics():

    return {
        "total_flows": STATISTICS["total_flows"],
        "benign": STATISTICS["benign"],
        "ddos_alerts": STATISTICS["ddos_alerts"],

        "routing": STATISTICS["routing"],

        "performance": PERFORMANCE
    }


# ============================================================
# LIVE STATUS
# ============================================================

@app.get("/api/status")
def status():

    return {

        "detector": {
            "status": DETECTOR_STATE["status"],
            "architecture": DETECTOR_STATE["architecture"],
            "last_update": DETECTOR_STATE["last_update"]
        },

        "latest_detection": LATEST_DETECTION,

        "traffic": {
            "total_flows": STATISTICS["total_flows"],
            "benign": STATISTICS["benign"],
            "ddos_alerts": STATISTICS["ddos_alerts"]
        },

        "routing": STATISTICS["routing"]
    }


# ============================================================
# DETECTION HISTORY
# ============================================================

@app.get("/api/detections")
def detections():

    return {
        "count": len(DETECTION_HISTORY),
        "detections": DETECTION_HISTORY
    }


# ============================================================
# RECEIVE ONE DETECTION
# ============================================================

@app.post("/api/detection")
def receive_detection(data: Dict[str, Any]):

    global LATEST_DETECTION

    now = datetime.now().isoformat()

    detection = {

        "flow_id": int(
            data.get(
                "flow_id",
                STATISTICS["total_flows"] + 1
            )
        ),

        "flow_length": int(
            data.get(
                "flow_length",
                0
            )
        ),

        "stage": str(
            data.get(
                "stage",
                "UNKNOWN"
            )
        ),

        "stage_name": str(
            data.get(
                "stage_name",
                "Unknown"
            )
        ),

        "probability": float(
            data.get(
                "probability",
                0.0
            )
        ),

        "prediction": str(
            data.get(
                "prediction",
                "BENIGN"
            )
        ).upper(),

        # ====================================================
        # EXPLANATION
        # ====================================================

        "explanation": data.get(
            "explanation",
            {
                "title": "No explanation available",
                "summary": "No explanation was provided for this detection.",
                "reasons": []
            }
        ),

        "timestamp": data.get(
            "timestamp",
            now
        )
    }


    # --------------------------------------------------------
    # UPDATE TOTAL
    # --------------------------------------------------------

    STATISTICS["total_flows"] += 1


    # --------------------------------------------------------
    # UPDATE CLASS
    # --------------------------------------------------------

    if detection["prediction"] == "DDOS":

        STATISTICS["ddos_alerts"] += 1

    else:

        STATISTICS["benign"] += 1


    # --------------------------------------------------------
    # UPDATE ROUTING
    # --------------------------------------------------------

    stage = detection["stage"]

    if stage == "SHORT_RF":

        STATISTICS["routing"]["short_rf"] += 1

    elif stage == "MEDIUM_RF":

        STATISTICS["routing"]["medium_rf"] += 1

    elif stage == "LUCID_CNN":

        STATISTICS["routing"]["lucid_cnn"] += 1

    elif stage in [
        "TEN_PACKET_RF",
        "10_PACKET_RF"
    ]:

        STATISTICS["routing"]["ten_packet_rf"] += 1


    # --------------------------------------------------------
    # UPDATE LATEST
    # --------------------------------------------------------

    LATEST_DETECTION = detection

    DETECTOR_STATE["last_update"] = now


    # --------------------------------------------------------
    # HISTORY
    # --------------------------------------------------------

    DETECTION_HISTORY.append(
        detection
    )


    if len(DETECTION_HISTORY) > MAX_HISTORY:

        del DETECTION_HISTORY[
            :-MAX_HISTORY
        ]


    return {

        "status": "accepted",

        "detection": detection,

        "statistics": {
            "total_flows": STATISTICS["total_flows"],
            "benign": STATISTICS["benign"],
            "ddos_alerts": STATISTICS["ddos_alerts"]
        }
    }


# ============================================================
# RECEIVE MULTIPLE DETECTIONS
# ============================================================

@app.post("/api/detections")
def receive_detections(
    data: Dict[str, Any]
):

    global LATEST_DETECTION

    detections_data = data.get(
        "detections",
        []
    )

    accepted = []

    for item in detections_data:

        now = datetime.now().isoformat()

        detection = {

            "flow_id": int(
                item.get(
                    "flow_id",
                    STATISTICS["total_flows"] + 1
                )
            ),

            "flow_length": int(
                item.get(
                    "flow_length",
                    0
                )
            ),

            "stage": str(
                item.get(
                    "stage",
                    "UNKNOWN"
                )
            ),

            "stage_name": str(
                item.get(
                    "stage_name",
                    "Unknown"
                )
            ),

            "probability": float(
                item.get(
                    "probability",
                    0.0
                )
            ),

            "prediction": str(
                item.get(
                    "prediction",
                    "BENIGN"
                )
            ).upper(),

            # ====================================================
            # EXPLANATION
            # ====================================================

            "explanation": item.get(
                "explanation",
                {
                    "title": "No explanation available",
                    "summary": "No explanation was provided for this detection.",
                    "reasons": []
                }
            ),

            "timestamp": item.get(
                "timestamp",
                now
            )
        }


        # --------------------------------------------------------
        # UPDATE TOTAL
        # --------------------------------------------------------

        STATISTICS["total_flows"] += 1


        # --------------------------------------------------------
        # UPDATE CLASS
        # --------------------------------------------------------

        if detection["prediction"] == "DDOS":

            STATISTICS["ddos_alerts"] += 1

        else:

            STATISTICS["benign"] += 1


        # --------------------------------------------------------
        # UPDATE ROUTING
        # --------------------------------------------------------

        stage = detection["stage"]

        if stage == "SHORT_RF":

            STATISTICS["routing"]["short_rf"] += 1

        elif stage == "MEDIUM_RF":

            STATISTICS["routing"]["medium_rf"] += 1

        elif stage == "LUCID_CNN":

            STATISTICS["routing"]["lucid_cnn"] += 1

        elif stage in [
            "TEN_PACKET_RF",
            "10_PACKET_RF"
        ]:

            STATISTICS["routing"]["ten_packet_rf"] += 1


        # --------------------------------------------------------
        # UPDATE LATEST
        # --------------------------------------------------------

        LATEST_DETECTION = detection

        DETECTOR_STATE["last_update"] = now


        # --------------------------------------------------------
        # HISTORY
        # --------------------------------------------------------

        DETECTION_HISTORY.append(
            detection
        )


        accepted.append(
            detection
        )


    # --------------------------------------------------------
    # LIMIT HISTORY
    # --------------------------------------------------------

    if len(DETECTION_HISTORY) > MAX_HISTORY:

        del DETECTION_HISTORY[
            :-MAX_HISTORY
        ]


    return {

        "status": "accepted",

        "count": len(accepted),

        "detections": accepted,

        "statistics": {
            "total_flows": STATISTICS["total_flows"],
            "benign": STATISTICS["benign"],
            "ddos_alerts": STATISTICS["ddos_alerts"]
        }
    }