import { useEffect, useState } from "react";
import {
  ShieldAlert,
  ShieldCheck,
  Activity,
  RefreshCw,
  AlertTriangle,
  Cpu,
} from "lucide-react";

const API = "http://127.0.0.1:8000";

function ThreatMonitor() {
  const [detections, setDetections] = useState([]);
  const [loading, setLoading] = useState(true);
  const [lastUpdate, setLastUpdate] = useState(null);

  const loadDetections = async () => {
    try {
      const response = await fetch(`${API}/api/detections`);

      if (!response.ok) {
        throw new Error("Failed to load detections");
      }

      const data = await response.json();

      setDetections(data.detections || []);
      setLastUpdate(new Date());
    } catch (error) {
      console.error("Detection API error:", error);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadDetections();

    const interval = setInterval(() => {
      loadDetections();
    }, 3000);

    return () => clearInterval(interval);
  }, []);

  const ddosCount = detections.filter(
    (item) =>
      String(item.prediction || "").toLowerCase() === "ddos"
  ).length;

  const benignCount = detections.filter(
    (item) =>
      String(item.prediction || "").toLowerCase() !== "ddos"
  ).length;

  const getProbability = (value) => {
    const probability = Number(value || 0);

    if (probability <= 1) {
      return (probability * 100).toFixed(2);
    }

    return probability.toFixed(2);
  };

  const getProbabilityValue = (value) => {
    const probability = Number(value || 0);

    return probability <= 1 ? probability * 100 : probability;
  };

  const getStageName = (item) => {
    if (item.stage_name) return item.stage_name;

    switch (item.stage) {
      case "SHORT_RF":
        return "Short-flow Random Forest";

      case "MEDIUM_RF":
        return "Medium-flow Random Forest";

      case "LUCID_CNN":
        return "LUCID CNN";

      case "TEN_PACKET_RF":
      case "10_PACKET_RF":
        return "10-packet Random Forest";

      default:
        return item.stage || "Unknown";
    }
  };

  const isDdos = (item) =>
    String(item.prediction || "").toLowerCase() === "ddos";

  return (
    <div className="threat-monitor-page">

      {/* Header */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          marginBottom: "30px",
        }}
      >
        <div>
          <div
            style={{
              color: "#8b5cf6",
              fontSize: "12px",
              fontWeight: "700",
              letterSpacing: "4px",
              marginBottom: "8px",
            }}
          >
            SECURITY OPERATIONS
          </div>

          <h1
            style={{
              margin: 0,
              fontSize: "32px",
              color: "#f5f5f5",
            }}
          >
            Threat Monitor
          </h1>

          <p
            style={{
              color: "#888",
              marginTop: "8px",
            }}
          >
            Real-time monitoring of detected network flows.
          </p>
        </div>

        <button
          onClick={loadDetections}
          style={{
            display: "flex",
            alignItems: "center",
            gap: "8px",
            padding: "12px 18px",
            borderRadius: "10px",
            border: "1px solid #292936",
            background: "#15151f",
            color: "#ddd",
            cursor: "pointer",
          }}
        >
          <RefreshCw size={17} />
          Refresh
        </button>
      </div>

      {/* Summary Cards */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(3, 1fr)",
          gap: "18px",
          marginBottom: "25px",
        }}
      >

        {/* Total */}
        <div
          style={{
            background: "#12121b",
            border: "1px solid #292936",
            borderRadius: "16px",
            padding: "24px",
          }}
        >
          <Activity size={25} color="#9b7cff" />

          <div
            style={{
              fontSize: "32px",
              fontWeight: "700",
              marginTop: "18px",
              color: "#fff",
            }}
          >
            {detections.length}
          </div>

          <div style={{ color: "#aaa", marginTop: "5px" }}>
            Recent detections
          </div>
        </div>

        {/* DDoS */}
        <div
          style={{
            background: "#151119",
            border: "1px solid #52232b",
            borderRadius: "16px",
            padding: "24px",
          }}
        >
          <ShieldAlert size={25} color="#ff5d68" />

          <div
            style={{
              fontSize: "32px",
              fontWeight: "700",
              marginTop: "18px",
              color: "#ff6670",
            }}
          >
            {ddosCount}
          </div>

          <div style={{ color: "#aaa", marginTop: "5px" }}>
            DDoS alerts
          </div>
        </div>

        {/* Benign */}
        <div
          style={{
            background: "#11181a",
            border: "1px solid #214236",
            borderRadius: "16px",
            padding: "24px",
          }}
        >
          <ShieldCheck size={25} color="#32d583" />

          <div
            style={{
              fontSize: "32px",
              fontWeight: "700",
              marginTop: "18px",
              color: "#32d583",
            }}
          >
            {benignCount}
          </div>

          <div style={{ color: "#aaa", marginTop: "5px" }}>
            Benign flows
          </div>
        </div>
      </div>

      {/* Live Status */}
      <div
        style={{
          background: "#111119",
          border: "1px solid #292936",
          borderRadius: "14px",
          padding: "16px 20px",
          marginBottom: "25px",
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
        }}
      >
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "10px",
          }}
        >
          <span
            style={{
              width: "9px",
              height: "9px",
              background: "#27d17f",
              borderRadius: "50%",
              boxShadow: "0 0 10px #27d17f",
            }}
          />

          <span style={{ color: "#ddd" }}>
            Live detection monitoring active
          </span>
        </div>

        <div style={{ color: "#777", fontSize: "13px" }}>
          {lastUpdate
            ? `Updated ${lastUpdate.toLocaleTimeString()}`
            : "Waiting for data..."}
        </div>
      </div>

      {/* Detection Table */}
      <div
        style={{
          background: "#111119",
          border: "1px solid #292936",
          borderRadius: "16px",
          overflow: "hidden",
        }}
      >

        <div
          style={{
            padding: "22px 25px",
            borderBottom: "1px solid #292936",
          }}
        >
          <h2
            style={{
              margin: 0,
              color: "#fff",
              fontSize: "20px",
            }}
          >
            Recent Network Detections
          </h2>

          <p
            style={{
              margin: "6px 0 0",
              color: "#777",
              fontSize: "13px",
            }}
          >
            Latest flows processed by the hybrid detection pipeline.
          </p>
        </div>

        {loading ? (
          <div
            style={{
              padding: "50px",
              textAlign: "center",
              color: "#888",
            }}
          >
            Loading detections...
          </div>
        ) : detections.length === 0 ? (
          <div
            style={{
              padding: "50px",
              textAlign: "center",
              color: "#888",
            }}
          >
            No detections available.
          </div>
        ) : (
          <div style={{ overflowX: "auto" }}>
            <table
              style={{
                width: "100%",
                borderCollapse: "collapse",
              }}
            >
              <thead>
                <tr>
                  {[
                    "Flow",
                    "Length",
                    "Detection Stage",
                    "Probability",
                    "Result",
                    "Status",
                  ].map((heading) => (
                    <th
                      key={heading}
                      style={{
                        textAlign: "left",
                        padding: "16px 20px",
                        color: "#777",
                        fontSize: "12px",
                        fontWeight: "600",
                        borderBottom: "1px solid #292936",
                      }}
                    >
                      {heading}
                    </th>
                  ))}
                </tr>
              </thead>

              <tbody>
                {detections.map((item, index) => {
                  const ddos = isDdos(item);
                  const probability = getProbabilityValue(
                    item.probability
                  );

                  return (
                    <tr
                      key={`${item.flow_id}-${index}`}
                      style={{
                        background: ddos
                          ? "rgba(255,70,80,0.04)"
                          : "transparent",
                      }}
                    >

                      {/* Flow */}
                      <td
                        style={{
                          padding: "18px 20px",
                          color: "#fff",
                          fontWeight: "600",
                          borderBottom: "1px solid #20202a",
                        }}
                      >
                        #{item.flow_id ?? index + 1}
                      </td>

                      {/* Length */}
                      <td
                        style={{
                          padding: "18px 20px",
                          color: "#bbb",
                          borderBottom: "1px solid #20202a",
                        }}
                      >
                        {item.flow_length ?? "-"} packets
                      </td>

                      {/* Stage */}
                      <td
                        style={{
                          padding: "18px 20px",
                          borderBottom: "1px solid #20202a",
                        }}
                      >
                        <div
                          style={{
                            display: "flex",
                            alignItems: "center",
                            gap: "9px",
                          }}
                        >
                          <Cpu size={17} color="#9b7cff" />

                          <div>
                            <div
                              style={{
                                color: "#ddd",
                                fontSize: "13px",
                              }}
                            >
                              {getStageName(item)}
                            </div>

                            <div
                              style={{
                                color: "#666",
                                fontSize: "11px",
                                marginTop: "3px",
                              }}
                            >
                              {item.stage || ""}
                            </div>
                          </div>
                        </div>
                      </td>

                      {/* Probability */}
                      <td
                        style={{
                          padding: "18px 20px",
                          color: ddos ? "#ff6670" : "#aaa",
                          fontWeight: "600",
                          borderBottom: "1px solid #20202a",
                        }}
                      >
                        {getProbability(item.probability)}%
                      </td>

                      {/* Result */}
                      <td
                        style={{
                          padding: "18px 20px",
                          borderBottom: "1px solid #20202a",
                        }}
                      >
                        <span
                          style={{
                            padding: "6px 10px",
                            borderRadius: "7px",
                            fontSize: "11px",
                            fontWeight: "700",
                            background: ddos
                              ? "rgba(255,70,80,0.12)"
                              : "rgba(50,213,131,0.10)",
                            color: ddos
                              ? "#ff6670"
                              : "#32d583",
                          }}
                        >
                          {ddos ? "DDOS" : "BENIGN"}
                        </span>
                      </td>

                      {/* Status */}
                      <td
                        style={{
                          padding: "18px 20px",
                          borderBottom: "1px solid #20202a",
                        }}
                      >
                        <div
                          style={{
                            display: "flex",
                            alignItems: "center",
                            gap: "7px",
                            color: ddos ? "#ff6670" : "#32d583",
                            fontSize: "12px",
                          }}
                        >
                          {ddos ? (
                            <AlertTriangle size={15} />
                          ) : (
                            <ShieldCheck size={15} />
                          )}

                          {ddos
                            ? "Threat detected"
                            : "Traffic normal"}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

    </div>
  );
}

export default ThreatMonitor;