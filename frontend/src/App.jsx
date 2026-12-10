import React, { useCallback, useEffect, useRef, useState } from "react";
import { getMetrics, getModelInfo, getSampleSequence, predict } from "./services/api.js";
import Dashboard from "./pages/Dashboard.jsx";
import ModelPerformance from "./pages/ModelPerformance.jsx";
import AnomalyMonitoring from "./pages/AnomalyMonitoring.jsx";

const navigation = [
  { id: "forecast", label: "Temperature forecast", icon: "01" },
  { id: "anomaly", label: "Thermal anomalies", icon: "02" },
  { id: "performance", label: "Model performance", icon: "03" },
];

export default function App() {
  const [activePage, setActivePage] = useState("forecast");
  const [sample, setSample] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [sampleError, setSampleError] = useState("");
  const [predictionError, setPredictionError] = useState("");
  const [loadingSample, setLoadingSample] = useState(true);
  const [loadingPrediction, setLoadingPrediction] = useState(false);
  const [metricsError, setMetricsError] = useState("");
  const [modelInfoError, setModelInfoError] = useState("");
  const [anomalyUnavailable, setAnomalyUnavailable] = useState(false);
  const initialLoadStarted = useRef(false);

  const requestForecast = useCallback(async (sequence) => {
    setLoadingPrediction(true);
    setPredictionError("");
    try {
      setPrediction(await predict(sequence));
    } catch (error) {
      setPredictionError(error.message);
    } finally {
      setLoadingPrediction(false);
    }
  }, []);

  useEffect(() => {
    if (initialLoadStarted.current) return;
    initialLoadStarted.current = true;

    getSampleSequence()
      .then((historicalSample) => {
        setSample(historicalSample);
        requestForecast(historicalSample.sequence);
      })
      .catch((error) => setSampleError(error.message))
      .finally(() => setLoadingSample(false));
    getMetrics()
      .then(setMetrics)
      .catch((error) => setMetricsError(error.message));
    getModelInfo()
      .then(setModelInfo)
      .catch((error) => setModelInfoError(error.message));
  }, [requestForecast]);

  async function runForecast() {
    if (!sample) return;
    await requestForecast(sample.sequence);
  }

  const apiUnavailable = Boolean(
    sampleError ||
      predictionError ||
      metricsError ||
      modelInfoError ||
      (activePage === "anomaly" && anomalyUnavailable),
  );
  const activeLabel =
    navigation.find((item) => item.id === activePage)?.label || "Temperature forecast";

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#" onClick={() => setActivePage("forecast")}>
          <span className="brand-mark" aria-hidden="true">
            <span />
            <span />
            <span />
          </span>
          <span>
            <strong>ThermalWatch</strong>
            <small>DATA CENTER INSIGHTS</small>
          </span>
        </a>

        <div className="nav-caption">WORKSPACE</div>
        <nav className="side-nav" aria-label="Main navigation">
          {navigation.map((item) => (
            <button
              className={`nav-item ${activePage === item.id ? "active" : ""}`}
              key={item.id}
              onClick={() => setActivePage(item.id)}
            >
              <span className="nav-icon">{item.icon}</span>
              {item.label}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="scope-card">
            <span className="scope-dot" />
            <div>
              <strong>Monitoring scope</strong>
              <p>Forecasts &amp; statistical anomalies</p>
            </div>
          </div>
          <p className="sidebar-footnote">
            Anomaly flags are statistical and do not confirm cooling failures.
          </p>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb">
            <span>Workspace</span>
            <span className="breadcrumb-divider">/</span>
            <strong>{activeLabel}</strong>
          </div>
          <div className="api-status">
            <span className={`status-dot ${apiUnavailable ? "offline" : ""}`} />
            {loadingSample
              ? "Connecting…"
              : apiUnavailable
                ? "API unavailable"
                : activePage === "anomaly"
                  ? "Anomaly API"
                  : "Forecasting API"}
          </div>
        </header>

        {activePage === "forecast" ? (
          <Dashboard
            sample={sample}
            prediction={prediction}
            loadingSample={loadingSample}
            loadingPrediction={loadingPrediction}
            sampleError={sampleError}
            predictionError={predictionError}
            onRunForecast={runForecast}
          />
        ) : activePage === "anomaly" ? (
          <AnomalyMonitoring
            sample={sample}
            loadingSample={loadingSample}
            sampleError={sampleError}
            onAvailabilityChange={setAnomalyUnavailable}
          />
        ) : (
          <ModelPerformance
            metrics={metrics}
            modelInfo={modelInfo}
            metricsError={metricsError}
            modelInfoError={modelInfoError}
          />
        )}
      </main>
    </div>
  );
}