import { useEffect, useState } from "react";

import ThreatMonitor from "./components/ThreatMonitor";

import {
  Activity,
  ShieldCheck,
  ShieldAlert,
  Server,
  Network,
  Cpu,
  RefreshCw,
  AlertTriangle,
  CheckCircle2,
  Clock,
  Radio,
  BarChart3,
  Layers,
  Zap,
} from "lucide-react";

import {
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  Tooltip,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
} from "recharts";

import "./App.css";


const API = "http://127.0.0.1:8000";


function App() {

  // ============================================================
  // STATE
  // ============================================================

  const [activePage, setActivePage] = useState("dashboard");

  const [health, setHealth] = useState(null);
  const [system, setSystem] = useState(null);
  const [stats, setStats] = useState(null);
  const [status, setStatus] = useState(null);
  const [detections, setDetections] = useState([]);

  const [loading, setLoading] = useState(true);
  const [lastUpdated, setLastUpdated] = useState(null);
  const [error, setError] = useState("");


  // ============================================================
  // FETCH API DATA
  // ============================================================

  const fetchData = async () => {

    try {

      setError("");

      const [
        healthRes,
        systemRes,
        statsRes,
        statusRes,
        detectionsRes,
      ] = await Promise.all([
        fetch(`${API}/api/health`),
        fetch(`${API}/api/system`),
        fetch(`${API}/api/statistics`),
        fetch(`${API}/api/status`),
        fetch(`${API}/api/detections`),
      ]);


      if (!healthRes.ok) {
        throw new Error("Health API failed");
      }

      if (!systemRes.ok) {
        throw new Error("System API failed");
      }

      if (!statsRes.ok) {
        throw new Error("Statistics API failed");
      }

      if (!statusRes.ok) {
        throw new Error("Status API failed");
      }

      if (!detectionsRes.ok) {
        throw new Error("Detections API failed");
      }


      const healthData = await healthRes.json();
      const systemData = await systemRes.json();
      const statsData = await statsRes.json();
      const statusData = await statusRes.json();
      const detectionsData = await detectionsRes.json();


      setHealth(healthData);
      setSystem(systemData);
      setStats(statsData);
      setStatus(statusData);

      setDetections(
        detectionsData.detections || []
      );

      setLastUpdated(new Date());

    } catch (err) {

      console.error(err);

      setError(
        "Unable to connect to the LUCID detection API."
      );

    } finally {

      setLoading(false);

    }

  };


  // ============================================================
  // AUTO REFRESH
  // ============================================================

  useEffect(() => {

    fetchData();

    const interval = setInterval(
      fetchData,
      1000
    );

    return () => clearInterval(interval);

  }, []);


  // ============================================================
  // STATISTICS
  // ============================================================

  const totalFlows =
    stats?.total_flows ?? 0;

  const benign =
    stats?.benign ?? 0;

  const ddosAlerts =
    stats?.ddos_alerts ?? 0;


  const benignPercentage =
    totalFlows > 0
      ? ((benign / totalFlows) * 100).toFixed(2)
      : "0.00";


  const alertPercentage =
    totalFlows > 0
      ? ((ddosAlerts / totalFlows) * 100).toFixed(2)
      : "0.00";


  const latestDetection =
    status?.latest_detection ||
    detections[0] ||
    null;


  // ============================================================
  // ROUTING DATA
  // ============================================================

  const routing = stats?.routing || {};

  const routingData = [
    {
      name: "Short RF",
      value: routing.short_rf || 0,
    },
    {
      name: "Medium RF",
      value: routing.medium_rf || 0,
    },
    {
      name: "LUCID CNN",
      value: routing.lucid_cnn || 0,
    },
    {
      name: "10-Packet RF",
      value: routing.ten_packet_rf || 0,
    },
  ];


  // ============================================================
  // PERFORMANCE DATA
  // ============================================================

  const performance = stats?.performance || {};

  const performanceData = [
    {
      name: "Accuracy",
      value: Number(performance.accuracy || 0),
    },
    {
      name: "Precision",
      value: Number(performance.precision || 0),
    },
    {
      name: "Recall",
      value: Number(performance.recall || 0),
    },
    {
      name: "F1",
      value: Number(performance.f1 || 0),
    },
  ];


  // ============================================================
  // NAVIGATION
  // ============================================================

  const navigate = (page) => {
    setActivePage(page);
  };


  // ============================================================
  // RENDER
  // ============================================================

  return (

    <div className="app">


      {/* ======================================================
          SIDEBAR
      ====================================================== */}

      <aside className="sidebar">

        <div className="brand">

          <div className="brand-icon">
            <ShieldCheck size={28} />
          </div>

          <div>

            <h1>LUCID</h1>

            <span>
              DDoS DEFENDER
            </span>

          </div>

        </div>


        <nav>

          <div
            className={`nav-item ${activePage === "dashboard"
                ? "active"
                : ""
              }`}
            onClick={() =>
              navigate("dashboard")
            }
          >
            <Activity size={19} />

            Dashboard

          </div>


          <div
            className={`nav-item ${activePage === "threats"
                ? "active"
                : ""
              }`}
            onClick={() =>
              navigate("threats")
            }
          >
            <ShieldAlert size={19} />

            Threat Monitor

          </div>


          <div
            className={`nav-item ${activePage === "traffic"
                ? "active"
                : ""
              }`}
            onClick={() =>
              navigate("traffic")
            }
          >
            <Network size={19} />

            Traffic Analysis

          </div>


          <div
            className={`nav-item ${activePage === "models"
                ? "active"
                : ""
              }`}
            onClick={() =>
              navigate("models")
            }
          >
            <Cpu size={19} />

            Detection Models

          </div>

        </nav>


        <div className="sidebar-bottom">

          <div className="system-mini">

            <div className="status-dot"></div>

            <div>

              <strong>
                System Online
              </strong>

              <span>
                Hybrid detector active
              </span>

            </div>

          </div>

        </div>

      </aside>


      {/* ======================================================
          MAIN
      ====================================================== */}

      <main className="main">


        {/* ====================================================
            DASHBOARD
        ==================================================== */}

        {activePage === "dashboard" && (

          <DashboardPage
            health={health}
            stats={stats}
            detections={detections}
            latestDetection={latestDetection}
            fetchData={fetchData}
            totalFlows={totalFlows}
            benign={benign}
            ddosAlerts={ddosAlerts}
            benignPercentage={benignPercentage}
            alertPercentage={alertPercentage}
            routingData={routingData}
            performanceData={performanceData}
            lastUpdated={lastUpdated}
            loading={loading}
          />

        )}


        {/* ====================================================
            THREAT MONITOR
        ==================================================== */}

        {activePage === "threats" && (

          <ThreatMonitor />

        )}


        {/* ====================================================
            TRAFFIC ANALYSIS
        ==================================================== */}

        {activePage === "traffic" && (

          <TrafficAnalysis
            stats={stats}
            routingData={routingData}
            detections={detections}
          />

        )}


        {/* ====================================================
            DETECTION MODELS
        ==================================================== */}

        {activePage === "models" && (

          <DetectionModels
            system={system}
            performance={performance}
          />

        )}

      </main>

    </div>

  );

}


// ============================================================
// DASHBOARD PAGE
// ============================================================

function DashboardPage({
  health,
  stats,
  detections,
  latestDetection,
  totalFlows,
  benign,
  fetchData,
  ddosAlerts,
  benignPercentage,
  alertPercentage,
  routingData,
  performanceData,
  lastUpdated,
  loading,
}) {

  return (

    <>

      {/* ======================================================
          HEADER
      ====================================================== */}

      <header className="page-header">

        <div>

          <div className="section-label">
            SECURITY OPERATIONS
          </div>

          <h2>
            DDoS Detection Dashboard
          </h2>

          <p>
            Real-time overview of the
            LUCID 4-stage hybrid detection system.
          </p>

        </div>


        <button
          className="refresh-button"
          onClick={fetchData}
        >
          <RefreshCw size={16} />
          Refresh
        </button>

      </header>


      {/* ======================================================
          ERROR
      ====================================================== */}

      {loading && (

        <div className="panel">

          <div className="safe-row">

            <Activity size={22} />

            <div>

              <strong>
                Connecting to detector...
              </strong>

              <span>
                Waiting for FastAPI data.
              </span>

            </div>

          </div>

        </div>

      )}


      {/* ======================================================
          STAT CARDS
      ====================================================== */}

      <section className="stats-grid">

        <StatCard
          icon={<Activity />}
          label="Total Flows"
          value={totalFlows}
          subtitle="Captured network flows"
        />


        <StatCard
          icon={<CheckCircle2 />}
          label="Benign Traffic"
          value={benign}
          subtitle={`${benignPercentage}% of total traffic`}
        />


        <StatCard
          icon={<ShieldAlert />}
          label="DDoS Alerts"
          value={ddosAlerts}
          subtitle={`${alertPercentage}% alert rate`}
          danger={ddosAlerts > 0}
        />


        <StatCard
          icon={<Server />}
          label="Detector Status"
          value={
            health?.status === "online"
              ? "ONLINE"
              : "OFFLINE"
          }
          subtitle="4-stage hybrid pipeline"
          status
        />

      </section>


      {/* ======================================================
          LATEST DETECTION
      ====================================================== */}

      <section className="panel">

        <div className="panel-header">

          <div>

            <div className="section-label">
              LIVE DETECTION
            </div>

            <h3>
              Latest Network Event
            </h3>

          </div>


          <div className="architecture-badge">

            <Radio size={15} />

            LIVE

          </div>

        </div>


        {latestDetection ? (

          <div className="alert-row">

            <div className="alert-icon">

              {latestDetection.prediction === "DDOS"
                ? <ShieldAlert size={24} />
                : <CheckCircle2 size={24} />
              }

            </div>


            <div className="alert-info">

              <strong>

                {latestDetection.prediction === "DDOS"
                  ? "Possible DDoS activity detected"
                  : "Benign traffic detected"
                }

              </strong>


              <span>

                Flow #{latestDetection.flow_id}
                {" • "}
                {latestDetection.flow_length} packets
                {" • "}
                {latestDetection.stage_name}

              </span>


              <span>

                Probability:{" "}

                {(
                  Number(
                    latestDetection.probability || 0
                  ) * 100
                ).toFixed(2)}

                %

              </span>

            </div>


            <div className="alert-badge">

              {latestDetection.prediction}

            </div>

          </div>

        ) : (

          <div className="safe-row">

            <Clock size={24} />

            <div>

              <strong>
                Waiting for detection data
              </strong>

              <span>
                No detector event has been received yet.
              </span>

            </div>

          </div>

        )}

      </section>


      {/* ======================================================
          DETECTION EXPLANATION
      ====================================================== */}

      {latestDetection && (
        <section className="panel">

          <div className="panel-header">

            <div>
              <div className="section-label">
                EXPLAINABLE DETECTION
              </div>

              <h3>
                Why was this flagged?
              </h3>
            </div>

            <div className="architecture-badge">
              {latestDetection.prediction === "DDOS"
                ? "ATTENTION"
                : "NORMAL"}
            </div>

          </div>

          <div
            style={{
              padding: "20px",
              borderRadius: "12px",
              background:
                latestDetection.prediction === "DDOS"
                  ? "rgba(239,68,68,0.08)"
                  : "rgba(34,197,94,0.08)",
              border:
                latestDetection.prediction === "DDOS"
                  ? "1px solid rgba(239,68,68,0.20)"
                  : "1px solid rgba(34,197,94,0.20)"
            }}
          >

            <div
              style={{
                fontSize: "16px",
                fontWeight: "700",
                marginBottom: "10px"
              }}
            >
              {latestDetection.explanation?.title ||
                (latestDetection.prediction === "DDOS"
                  ? "Possible DDoS Traffic"
                  : "Normal Traffic")}
            </div>

            <div
              style={{
                color: "#bbb",
                lineHeight: "1.6",
                marginBottom: "16px"
              }}
            >
              {latestDetection.explanation?.summary ||
                "No explanation is available for this detection."}
            </div>

            {latestDetection.explanation?.reasons?.length > 0 && (

              <div>

                <div
                  style={{
                    fontSize: "13px",
                    fontWeight: "700",
                    textTransform: "uppercase",
                    letterSpacing: "0.08em",
                    color: "#888",
                    marginBottom: "10px"
                  }}
                >
                  Detection factors
                </div>

                <div
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    gap: "8px"
                  }}
                >

                  {latestDetection.explanation.reasons.map(
                    (reason, index) => (

                      <div
                        key={index}
                        style={{
                          display: "flex",
                          alignItems: "flex-start",
                          gap: "10px",
                          color: "#ddd",
                          lineHeight: "1.5"
                        }}
                      >

                        <span
                          style={{
                            marginTop: "7px",
                            width: "6px",
                            height: "6px",
                            minWidth: "6px",
                            borderRadius: "50%",
                            background:
                              latestDetection.prediction === "DDOS"
                                ? "#ff6b6b"
                                : "#4ade80"
                          }}
                        ></span>

                        <span>
                          {reason}
                        </span>

                      </div>

                    )
                  )}

                </div>

              </div>

            )}

          </div>

        </section>
      )}


      {/* ======================================================
          ARCHITECTURE
      ====================================================== */}

      <section className="panel">

        <div className="panel-header">

          <div>

            <div className="section-label">
              DETECTION PIPELINE
            </div>

            <h3>
              4-Stage Hybrid Architecture
            </h3>

          </div>


          <div className="architecture-badge">

            <span></span>

            ACTIVE

          </div>

        </div>


        <div className="pipeline">

          <PipelineStage
            number="01"
            title="Short-flow RF"
            range="1–2 packets"
            description="Fast classification for short flows"
          />

          <PipelineArrow />


          <PipelineStage
            number="02"
            title="Medium-flow RF"
            range="3–4 packets"
            description="Feature-based medium-flow analysis"
          />

          <PipelineArrow />


          <PipelineStage
            number="03"
            title="LUCID CNN"
            range="5–9 packets"
            description="Original deep-learning detector"
          />

          <PipelineArrow />


          <PipelineStage
            number="04"
            title="10-Packet RF"
            range="10 packets"
            description="Dedicated long-flow classifier"
          />

        </div>

      </section>


      {/* ======================================================
          CHARTS
      ====================================================== */}

      <section className="charts-grid">


        {/* ROUTING */}

        <div className="panel chart-panel">

          <div className="panel-header">

            <div>

              <div className="section-label">
                TRAFFIC ROUTING
              </div>

              <h3>
                Flow Distribution by Stage
              </h3>

            </div>

          </div>


          <div className="chart-content">

            {routingData.length > 0 && (

              <>

                <ResponsiveContainer
                  width="55%"
                  height={250}
                >

                  <PieChart>

                    <Pie
                      data={routingData}
                      dataKey="value"
                      nameKey="name"
                      cx="50%"
                      cy="50%"
                      innerRadius={65}
                      outerRadius={95}
                      paddingAngle={3}
                    >

                      {routingData.map(
                        (_, index) => (

                          <Cell
                            key={index}
                            fill={
                              [
                                "#7c3aed",
                                "#2563eb",
                                "#06b6d4",
                                "#f59e0b",
                              ][index]
                            }
                          />

                        )
                      )}

                    </Pie>

                    <Tooltip />

                  </PieChart>

                </ResponsiveContainer>


                <div className="legend">

                  {routingData.map(
                    (item, index) => (

                      <div
                        className="legend-item"
                        key={item.name}
                      >

                        <span
                          className="legend-dot"
                          style={{
                            background:
                              [
                                "#7c3aed",
                                "#2563eb",
                                "#06b6d4",
                                "#f59e0b",
                              ][index],
                          }}
                        ></span>


                        <div>

                          <strong>
                            {item.value}
                          </strong>

                          <span>
                            {item.name}
                          </span>

                        </div>

                      </div>

                    )
                  )}

                </div>

              </>

            )}

          </div>

        </div>


        {/* PERFORMANCE */}

        <div className="panel chart-panel">

          <div className="panel-header">

            <div>

              <div className="section-label">
                OFFLINE MODEL EVALUATION
              </div>

              <h3>
                Final Evaluation Performance
              </h3>

            </div>

          </div>


          <div className="bar-chart">

            <ResponsiveContainer
              width="100%"
              height={260}
            >

              <BarChart
                data={performanceData}
              >

                <CartesianGrid
                  strokeDasharray="3 3"
                  opacity={0.1}
                />

                <XAxis
                  dataKey="name"
                />

                <YAxis
                  domain={[0, 100]}
                />

                <Tooltip />

                <Bar
                  dataKey="value"
                  fill="#7c3aed"
                  radius={[
                    5,
                    5,
                    0,
                    0
                  ]}
                />

              </BarChart>

            </ResponsiveContainer>

          </div>

        </div>

      </section>


      {/* ======================================================
          PERFORMANCE CARDS
      ====================================================== */}

      <section className="metrics-grid">

        <Metric
          name="Accuracy"
          value={stats?.performance?.accuracy}
        />

        <Metric
          name="Precision"
          value={stats?.performance?.precision}
        />

        <Metric
          name="Recall"
          value={stats?.performance?.recall}
        />

        <Metric
          name="F1 Score"
          value={stats?.performance?.f1}
        />

        <Metric
          name="False Positive Rate"
          value={stats?.performance?.fpr}
        />

        <Metric
          name="False Negative Rate"
          value={stats?.performance?.fnr}
        />

      </section>


      {/* ======================================================
          RECENT DETECTIONS
      ====================================================== */}

      <section className="panel">

        <div className="panel-header">

          <div>

            <div className="section-label">
              DETECTION HISTORY
            </div>

            <h3>
              Recent Network Events
            </h3>

          </div>


          <div className="architecture-badge">

            {detections.length}

            {" "}

            EVENTS

          </div>

        </div>


        <div
          style={{
            overflowX: "auto",
            width: "100%",
          }}
        >

          <table
            style={{
              width: "100%",
              borderCollapse: "collapse",
            }}
          >

            <thead>

              <tr>

                <th style={tableHeader}>
                  Flow
                </th>

                <th style={tableHeader}>
                  Packets
                </th>

                <th style={tableHeader}>
                  Stage
                </th>

                <th style={tableHeader}>
                  Probability
                </th>

                <th style={tableHeader}>
                  Result
                </th>

                <th style={tableHeader}>
                  Time
                </th>

              </tr>

            </thead>


            <tbody>

              {detections.map(
                (detection) => (

                  <tr
                    key={
                      detection.flow_id
                    }
                  >

                    <td style={tableCell}>
                      #{detection.flow_id}
                    </td>


                    <td style={tableCell}>
                      {detection.flow_length}
                    </td>


                    <td style={tableCell}>
                      {detection.stage_name}
                    </td>


                    <td style={tableCell}>

                      {(
                        Number(
                          detection.probability || 0
                        ) * 100
                      ).toFixed(2)}

                      %

                    </td>


                    <td style={tableCell}>

                      <span
                        style={{
                          display:
                            "inline-block",

                          padding:
                            "4px 10px",

                          borderRadius:
                            "6px",

                          fontSize:
                            "12px",

                          fontWeight:
                            "700",

                          background:
                            detection.prediction ===
                              "DDOS"

                              ? "rgba(239,68,68,0.15)"

                              : "rgba(34,197,94,0.15)",

                          color:
                            detection.prediction ===
                              "DDOS"

                              ? "#ff6b6b"

                              : "#4ade80",
                        }}
                      >

                        {detection.prediction}

                      </span>

                    </td>


                    <td style={tableCell}>

                      {formatTime(
                        detection.timestamp
                      )}

                    </td>

                  </tr>

                )
              )}

            </tbody>

          </table>

        </div>

      </section>


      {/* ======================================================
          SECURITY EVENT
      ====================================================== */}

      <section className="panel alert-panel">

        <div className="panel-header">

          <div>

            <div className="section-label">
              SECURITY EVENTS
            </div>

            <h3>
              Threat Activity
            </h3>

          </div>

        </div>


        {ddosAlerts > 0 ? (

          <div className="alert-row">

            <div className="alert-icon">

              <ShieldAlert size={24} />

            </div>


            <div className="alert-info">

              <strong>
                Possible DDoS activity detected
              </strong>

              <span>

                {ddosAlerts}

                {" "}

                alert
                {ddosAlerts !== 1 ? "s" : ""}

                {" "}
                recorded during live
                traffic monitoring.

              </span>

            </div>


            <div className="alert-badge">
              ATTENTION
            </div>

          </div>

        ) : (

          <div className="safe-row">

            <CheckCircle2 size={24} />

            <div>

              <strong>
                No DDoS alerts detected
              </strong>

              <span>
                Current traffic is classified as benign.
              </span>

            </div>

          </div>

        )}

      </section>


      {/* ======================================================
          FOOTER
      ====================================================== */}

      <footer>

        <span>
          LUCID 4-Stage Hybrid DDoS Detection System
        </span>


        <span>

          {lastUpdated
            ? `Last updated ${lastUpdated.toLocaleTimeString()}`
            : "Waiting for data..."}

        </span>

      </footer>

    </>

  );

}


// ============================================================
// TRAFFIC ANALYSIS PAGE
// ============================================================

function TrafficAnalysis({
  stats,
  routingData,
  detections,
}) {

  const routing = stats?.routing || {};

  const total =
    Object.values(routing).reduce(
      (sum, value) =>
        sum + Number(value || 0),
      0
    );


  const ddosCount =
    detections.filter(
      item =>
        item.prediction === "DDOS"
    ).length;


  return (

    <>

      <header className="page-header">

        <div>

          <div className="section-label">
            NETWORK INTELLIGENCE
          </div>

          <h2>
            Traffic Analysis
          </h2>

          <p>
            Analyze flow routing and traffic behavior
            across the hybrid detection pipeline.
          </p>

        </div>

      </header>


      <section className="stats-grid">

        <StatCard
          icon={<Network />}
          label="Total Routed Flows"
          value={total}
          subtitle="Across all detector stages"
        />

        <StatCard
          icon={<ShieldAlert />}
          label="DDoS Events"
          value={ddosCount}
          subtitle="Detected alerts"
          danger={ddosCount > 0}
        />

        <StatCard
          icon={<Layers />}
          label="Detection Stages"
          value="4"
          subtitle="Hybrid architecture"
        />

        <StatCard
          icon={<Zap />}
          label="Pipeline"
          value="ACTIVE"
          subtitle="Real-time processing"
          status
        />

      </section>


      <section className="panel">

        <div className="panel-header">

          <div>

            <div className="section-label">
              FLOW ROUTING
            </div>

            <h3>
              Traffic Distribution
            </h3>

          </div>

        </div>


        <div
          style={{
            width: "100%",
            height: 350,
          }}
        >

          <ResponsiveContainer
            width="100%"
            height="100%"
          >

            <BarChart
              key={routingData.map(item => item.value).join("-")}
              data={routingData}
              margin={{
                top: 10,
                right: 20,
                left: 10,
                bottom: 10,
              }}
            >

              <CartesianGrid
                strokeDasharray="3 3"
                opacity={0.1}
              />

              <XAxis
                dataKey="name"
              />

              <YAxis />

              <Tooltip />

              <Bar
                dataKey="value"
                fill="#7c3aed"
                radius={[
                  5,
                  5,
                  0,
                  0
                ]}
              />

            </BarChart>

          </ResponsiveContainer>

        </div>

      </section>


      <section className="panel">

        <div className="panel-header">

          <div>

            <div className="section-label">
              ROUTING LOGIC
            </div>

            <h3>
              Flow Classification Path
            </h3>

          </div>

        </div>


        <div className="pipeline">

          <PipelineStage
            number="01"
            title="Short RF"
            range="1–2 packets"
            description={`${routing.short_rf || 0} flows routed`}
          />

          <PipelineArrow />

          <PipelineStage
            number="02"
            title="Medium RF"
            range="3–4 packets"
            description={`${routing.medium_rf || 0} flows routed`}
          />

          <PipelineArrow />

          <PipelineStage
            number="03"
            title="LUCID CNN"
            range="5–9 packets"
            description={`${routing.lucid_cnn || 0} flows routed`}
          />

          <PipelineArrow />

          <PipelineStage
            number="04"
            title="10-Packet RF"
            range="10 packets"
            description={`${routing.ten_packet_rf || 0} flows routed`}
          />

        </div>

      </section>

    </>

  );

}


// ============================================================
// DETECTION MODELS PAGE
// ============================================================

function DetectionModels({
  system,
  performance,
}) {

  const architecture =
    system?.architecture || {};


  return (

    <>

      <header className="page-header">

        <div>

          <div className="section-label">
            MACHINE LEARNING
          </div>

          <h2>
            Detection Models
          </h2>

          <p>
            Four-stage hybrid LUCID DDoS detection architecture.
          </p>

        </div>

      </header>


      <section className="metrics-grid">

        <Metric
          name="Accuracy"
          value={performance?.accuracy}
        />

        <Metric
          name="Precision"
          value={performance?.precision}
        />

        <Metric
          name="Recall"
          value={performance?.recall}
        />

        <Metric
          name="F1 Score"
          value={performance?.f1}
        />

        <Metric
          name="False Positive Rate"
          value={performance?.fpr}
        />

        <Metric
          name="False Negative Rate"
          value={performance?.fnr}
        />

      </section>


      <section className="panel">

        <div className="panel-header">

          <div>

            <div className="section-label">
              MODEL ARCHITECTURE
            </div>

            <h3>
              Four-Stage Detection Pipeline
            </h3>

          </div>

          <div className="architecture-badge">
            ACTIVE
          </div>

        </div>


        <div className="model-grid">

          <ModelCard
            number="01"
            title="Short-flow Random Forest"
            range="1–2 packets"
            features={
              architecture.stage1?.features || 66
            }
            description={
              "Fast feature-based classification for very short network flows."
            }
          />


          <ModelCard
            number="02"
            title="Medium-flow Random Forest"
            range="3–4 packets"
            features={
              architecture.stage2?.features || 88
            }
            description={
              "Feature-based analysis designed for medium-length flows."
            }
          />


          <ModelCard
            number="03"
            title="Original LUCID CNN"
            range="5–9 packets"
            features={
              architecture.stage3?.features || 11
            }
            description={
              "Original deep-learning LUCID classifier for longer flows."
            }
          />


          <ModelCard
            number="04"
            title="10-Packet Random Forest"
            range="10 packets"
            features={
              architecture.stage4?.features || 242
            }
            description={
              "Dedicated classifier optimized for exactly 10-packet flows."
            }
          />

        </div>

      </section>


      <section className="panel">

        <div className="panel-header">

          <div>

            <div className="section-label">
              SYSTEM DESIGN
            </div>

            <h3>
              Intelligent Flow Routing
            </h3>

          </div>

        </div>


        <div className="safe-row">

          <Cpu size={25} />

          <div>

            <strong>
              Flow length determines the detector.
            </strong>

            <span>
              Short flows are handled by Random Forest
              models, medium flows receive feature-based
              analysis, longer flows use the LUCID CNN,
              and exactly 10-packet flows use the dedicated
              10-packet detector.
            </span>

          </div>

        </div>

      </section>

    </>

  );

}


// ============================================================
// MODEL CARD
// ============================================================

function ModelCard({
  number,
  title,
  range,
  features,
  description,
}) {

  return (

    <div
      className="panel"
      style={{
        minHeight: "230px",
      }}
    >

      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
        }}
      >

        <div className="stage-number">
          {number}
        </div>

        <div className="architecture-badge">
          ACTIVE
        </div>

      </div>


      <div
        style={{
          marginTop: "20px",
        }}
      >

        <h3>
          {title}
        </h3>

        <div
          style={{
            color: "#9b7cff",
            fontWeight: "600",
            marginTop: "8px",
          }}
        >
          {range}
        </div>

        <p
          style={{
            color: "#888",
            lineHeight: "1.6",
          }}
        >
          {description}
        </p>

        <div
          style={{
            color: "#aaa",
            marginTop: "15px",
          }}
        >
          Features:{" "}
          <strong>
            {features}
          </strong>
        </div>

      </div>

    </div>

  );

}


// ============================================================
// STAT CARD
// ============================================================

function StatCard({
  icon,
  label,
  value,
  subtitle,
  danger,
  status,
}) {

  return (

    <div
      className={`stat-card ${danger ? "danger" : ""
        }`}
    >

      <div className="stat-top">

        <div className="stat-icon">
          {icon}
        </div>


        {danger && (

          <div className="alert-indicator">

            <span></span>

            ALERT

          </div>

        )}

      </div>


      <div
        className={`stat-value ${status
            ? "status-value"
            : ""
          }`}
      >

        {value}

      </div>


      <div className="stat-label">
        {label}
      </div>


      <div className="stat-subtitle">
        {subtitle}
      </div>

    </div>

  );

}


// ============================================================
// PIPELINE STAGE
// ============================================================

function PipelineStage({
  number,
  title,
  range,
  description,
}) {

  return (

    <div className="pipeline-stage">

      <div className="stage-number">
        {number}
      </div>


      <div className="stage-icon">

        <Cpu size={23} />

      </div>


      <h4>
        {title}
      </h4>


      <div className="stage-range">
        {range}
      </div>


      <p>
        {description}
      </p>


      <div className="stage-status">

        <span></span>

        ACTIVE

      </div>

    </div>

  );

}


// ============================================================
// PIPELINE ARROW
// ============================================================

function PipelineArrow() {

  return (

    <div className="pipeline-arrow">
      →
    </div>

  );

}


// ============================================================
// METRIC
// ============================================================

function Metric({
  name,
  value,
}) {

  const display =
    value === undefined ||
      value === null

      ? "--"

      : `${Number(value).toFixed(2)}%`;


  return (

    <div className="metric-card">

      <span>
        {name}
      </span>

      <strong>
        {display}
      </strong>

    </div>

  );

}


// ============================================================
// FORMAT TIME
// ============================================================

function formatTime(timestamp) {

  if (!timestamp) {
    return "--";
  }


  try {

    return new Date(
      timestamp
    ).toLocaleTimeString();

  }

  catch {

    return timestamp;

  }

}


// ============================================================
// TABLE STYLES
// ============================================================

const tableHeader = {

  textAlign: "left",

  padding: "14px 12px",

  borderBottom:
    "1px solid rgba(255,255,255,0.08)",

  fontSize: "12px",

  textTransform: "uppercase",

  letterSpacing: "0.08em",

  color: "#888",

};


const tableCell = {

  padding: "14px 12px",

  borderBottom:
    "1px solid rgba(255,255,255,0.06)",

  fontSize: "13px",

};


export default App;