# LUCID 4-Stage Hybrid DDoS Detection System

## Overview

LUCID 4-Stage Hybrid DDoS Detection System is a real-time network
traffic monitoring and DDoS detection platform based on the LUCID
DDoS detection framework.

This project extends the original LUCID CNN-based approach with a
4-stage hybrid detection architecture. Instead of sending every flow
through a single model, network flows are routed to different machine
learning models according to their flow length.

The system combines:

- Short-flow Random Forest
- Medium-flow Random Forest
- Original LUCID CNN
- Dedicated 10-packet Random Forest
- Real-time packet capture
- Flow construction and preprocessing
- FastAPI backend
- React/Vite security dashboard
- Live detection history
- Traffic routing visualization
- DDoS alert monitoring
- Model performance visualization

---

# Objectives

The main objectives of the project are:

1. Detect DDoS traffic from network flows.
2. Improve detection of short network flows.
3. Route flows to specialized models according to flow length.
4. Combine traditional machine learning with deep learning.
5. Support real-time network traffic monitoring.
6. Provide a web-based security monitoring dashboard.
7. Expose detection results through a REST API.
8. Evaluate the complete hybrid system using controlled test data.

---

# System Architecture

The complete system follows the architecture below:

```text
                    NETWORK TRAFFIC
                           |
                           v
                  LIVE PACKET CAPTURE
                    PyShark / TShark
                           |
                           v
                    FLOW PROCESSING
                           |
                           v
                  FLOW-LENGTH ROUTER
                           |
          +----------------+----------------+
          |                |                |
          v                v                v
      1-2 packets      3-4 packets       5-9 packets
          |                |                |
          v                v                v
     SHORT-FLOW RF    MEDIUM-FLOW RF    LUCID CNN
          |                |                |
          +----------------+----------------+
                           |
                           v
                     10 PACKETS
                           |
                           v
                   10-PACKET RF
                           |
                           v
                     PREDICTION
                           |
                           v
                   FASTAPI BACKEND
                           |
                           v
                    REACT FRONTEND
                           |
          +----------------+----------------+
          |                |                |
          v                v                v
      Dashboard      Threat Monitor    Traffic Analysis
                           |
                           v
                   Detection Models