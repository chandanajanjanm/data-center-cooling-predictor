import React, { useEffect, useState } from "react";
import {
  analyzeAnomaly,
  getAnomalyHistory,
  getAnomalySummary,
} from "../services/api.js";

function formatNumber(value, digits = 3) {
  return Number.isFinite(value)
    ? value.toLocaleString(undefined, { maximumFractionDigits: digits })
    : "—";
}

function formatTimestamp(value) {
  return value ? value.replace("T", " ") : "—";
}

export default function AnomalyMonitoring({
  sample,
  loadingSample,
  sampleError,
  onAvailabilityChange,
}) {
  const [analysis, setAnalysis] = useState(null);
  const [summary, setSummary] = useState(null);
  const [history, setHistory] = useState(null);
  const [analysisError, setAnalysisError] = useState("");
  const [summaryError, setSummaryError] = useState("");
  const [historyError, setHistoryError] = useState("");

  useEffect(() => {
    getAnomalySummary()
      .then(setSummary)
      .catch((error) => setSummaryError(error.message));
    getAnomalyHistory()
      .then(setHistory)
      .catch((error) => setHistoryError(error.message));
  }, []);

  useEffect(() => {
    if (!sample?.sequence?.length) return;
    const latestFeatures = sample.sequence[sample.sequence.length - 1];
    analyzeAnomaly(latestFeatures)
      .then(setAnalysis)
      .catch((error) => setAnalysisError(error.message));
  }, [sample]);

  useEffect(() => {
    onAvailabilityChange(
      Boolean(sampleError || analysisError || summaryError || historyError),
    );
  }, [
    analysisError,
    historyError,
    onAvailabilityChange,
    sampleError,
    summaryError,
  ]);

  const latestFeatures = analysis?.feature_values;

  return (
    <div className="page-wrap">
      <section className="page-heading">
        <div>
          <div className="eyebrow">STATISTICAL MONITORING · ISOLATION FOREST</div>
          <h1>Thermal anomaly monitoring</h1>
          <p>
            Identify unusual combinations of measured inlet-temperature and
            power aggregates. This is separate from temperature forecasting.
          </p>
        </div>
      </section>

      {sampleError && <ErrorBanner title="Current sample unavailable" message={sampleError} />}
      {analysisError && <ErrorBanner title="Anomaly analysis unavailable" message={analysisError} />}
      {summaryError && <ErrorBanner title="Evaluation statistics unavailable" message={summaryError} />}
      {historyError && <ErrorBanner title="Historical trend unavailable" message={historyError} />}

      <section className="metric-grid anomaly-metric-grid" aria-label="Anomaly status">
        <article className="metric-card">
          <div className="metric-label">LATEST OBSERVATION STATUS</div>
          <div className={`anomaly-status ${analysis?.is_unusual ? "unusual" : "normal"}`}>
            {loadingSample || !analysis ? "Awaiting analysis" : analysis.classification}
          </div>
          <div className="metric-meta">
            {sample?.timestamp_end
              ? `Observed · ${formatTimestamp(sample.timestamp_end)} · timezone unspecified`
              : "Current historical observation"}
          </div>
        </article>
        <MetricCard
          label="ANOMALY SCORE"
          value={analysis ? formatNumber(analysis.anomaly_score, 6) : "—"}
          meta="Higher means more statistically isolated"
        />
        <MetricCard
          label="TRAINING-DERIVED CUTOFF"
          value={analysis ? formatNumber(analysis.threshold, 6) : "—"}
          meta="Not a temperature or safety threshold"
        />
      </section>

      <div className="content-grid anomaly-content-grid">
        <section className="panel anomaly-chart-panel">
          <div className="panel-heading">
            <div>
              <div className="eyebrow">HELD-OUT TEST PERIOD</div>
              <h2>Historical anomaly-score trend</h2>
            </div>
            <span className="unit-pill">score · not probability</span>
          </div>
          {history ? (
            <AnomalyTrendChart history={history} />
          ) : (
            <div className="empty-chart">Loading held-out historical scores…</div>
          )}
          <div className="chart-legend">
            <span><i className="legend-dot anomaly-score-legend" />Observed anomaly score</span>
            <span><i className="legend-dot anomaly-flag-legend" />Flagged as unusual</span>
            <span><i className="legend-line anomaly-threshold-legend" />Training-derived cutoff</span>
          </div>
          {history && (
            <p className="panel-description">
              Showing {history.observations.length} real observations from the
              chronological test split. Timestamps are shown as stored; timezone
              is unspecified.
            </p>
          )}
        </section>

        <section className="panel anomaly-features-panel">
          <div className="panel-heading">
            <div>
              <div className="eyebrow">LATEST ACTUAL INPUT</div>
              <h2>Feature snapshot</h2>
            </div>
            <span className="step-pill">10 features</span>
          </div>
          <p className="panel-description">
            Values are the measured aggregate features used for this statistical
            score, not separate physical sensor types.
          </p>
          <div className="feature-list">
            {Object.entries(latestFeatures || {}).map(([feature, value]) => (
              <div className="feature-row" key={feature}>
                <span>{feature.replaceAll("_", " ")}</span>
                <strong>{formatNumber(value, 3)}</strong>
              </div>
            ))}
            {!latestFeatures && (
              <div className="empty-features">
                {loadingSample ? "Loading latest input…" : "No feature values available"}
              </div>
            )}
          </div>
          {analysis && (
            <p className="anomaly-explanation">
              {analysis.explanation}
            </p>
          )}
        </section>
      </div>

      <section className="panel anomaly-stats-panel">
        <div className="panel-heading">
          <div>
            <div className="eyebrow">UNSUPERVISED EVALUATION</div>
            <h2>Unusual observations by chronological split</h2>
          </div>
          <span className="unit-pill">
            training contamination {summary ? `${(summary.contamination * 100).toFixed(1)}%` : "—"}
          </span>
        </div>
        {summary ? (
          <>
            <div className="table-scroll">
              <table className="metrics-table anomaly-stats-table">
                <thead>
                  <tr>
                    <th>Split</th>
                    <th>Observations</th>
                    <th>Flagged unusual</th>
                    <th>Unusual rate</th>
                    <th>Median score</th>
                    <th>95th percentile</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(summary.splits).map(([split, stats]) => (
                    <tr key={split}>
                      <td className="model-name">{split}</td>
                      <td>{stats.samples.toLocaleString()}</td>
                      <td>{stats.unusual_count.toLocaleString()}</td>
                      <td>{stats.unusual_percentage.toFixed(3)}%</td>
                      <td>{formatNumber(stats.score_median, 6)}</td>
                      <td>{formatNumber(stats.score_p95, 6)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {summary.most_unusual_test_observations?.length > 0 && (
              <FlaggedObservationTable observations={summary.most_unusual_test_observations} />
            )}
            <p className="table-footnote">
              The 1% contamination setting defines a training-distribution review
              rate, not a validated safety or failure threshold. No failure labels
              are available; accuracy, precision, recall and F1 are not applicable.
            </p>
          </>
        ) : (
          <div className="empty-chart">Loading split statistics…</div>
        )}
      </section>

      <div className="limitation-note anomaly-limitation">
        <strong>Statistical anomaly detection, not failure prediction</strong>
        <p>
          Isolation Forest was fitted only on the training period, using the
          existing training-fitted scaler and ten aggregate features. Validation
          and test data were scored only. A flagged value is not a confirmed
          cooling failure, diagnosis, probability, or safety alert.
        </p>
      </div>
    </div>
  );
}

function MetricCard({ label, value, meta }) {
  return (
    <article className="metric-card">
      <div className="metric-label">{label}</div>
      <div className="metric-value anomaly-number">{value}</div>
      <div className="metric-meta">{meta}</div>
    </article>
  );
}

function ErrorBanner({ title, message }) {
  return (
    <div className="error-banner" role="alert">
      <strong>{title}</strong>
      <span>{message}</span>
    </div>
  );
}

function FlaggedObservationTable({ observations }) {
  return (
    <div className="table-scroll flagged-observations">
      <h3>Most unusual flagged held-out observations</h3>
      <table className="metrics-table">
        <thead>
          <tr>
            <th>Timestamp</th>
            <th>Score</th>
            <th>Inlet mean °C</th>
            <th>Inlet min °C</th>
            <th>Inlet max °C</th>
            <th>Power mean</th>
            <th>Power max</th>
          </tr>
        </thead>
        <tbody>
          {observations.slice(0, 5).map((item) => (
            <tr key={item.timestamp}>
              <td>{formatTimestamp(item.timestamp)}</td>
              <td>{formatNumber(item.anomaly_score, 6)}</td>
              <td>{formatNumber(item.feature_values.inlet_mean)}</td>
              <td>{formatNumber(item.feature_values.inlet_min)}</td>
              <td>{formatNumber(item.feature_values.inlet_max)}</td>
              <td>{formatNumber(item.feature_values.power_mean)}</td>
              <td>{formatNumber(item.feature_values.power_max)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function AnomalyTrendChart({ history }) {
  const observations = history.observations;
  if (!observations.length) return <div className="empty-chart">No historical scores available</div>;

  const width = Math.max(620, observations.length * 4);
  const height = 220;
  const left = 43;
  const right = width - 15;
  const top = 18;
  const bottom = height - 31;
  const scores = observations.map((item) => item.anomaly_score);
  const low = Math.min(...scores, history.threshold);
  const high = Math.max(...scores, history.threshold);
  const padding = Math.max((high - low) * 0.1, 0.005);
  const minScore = low - padding;
  const maxScore = high + padding;
  const x = (index) => left + (index / Math.max(observations.length - 1, 1)) * (right - left);
  const y = (score) => bottom - ((score - minScore) / (maxScore - minScore)) * (bottom - top);
  const line = observations
    .map((item, index) => `${index === 0 ? "M" : "L"}${x(index).toFixed(2)},${y(item.anomaly_score).toFixed(2)}`)
    .join(" ");

  return (
    <div className="chart-scroll anomaly-chart-scroll">
      <svg
        className="anomaly-chart"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label="Historical anomaly scores with the training-derived cutoff"
      >
        {[0, 1, 2, 3].map((step) => {
          const value = minScore + ((maxScore - minScore) * step) / 3;
          const position = y(value);
          return (
            <g key={step}>
              <line className="chart-grid-line" x1={left} x2={right} y1={position} y2={position} />
              <text className="chart-axis-label" x={left - 7} y={position + 3} textAnchor="end">
                {value.toFixed(3)}
              </text>
            </g>
          );
        })}
        <line
          className="anomaly-threshold-line"
          x1={left}
          x2={right}
          y1={y(history.threshold)}
          y2={y(history.threshold)}
        />
        <path className="anomaly-history-line" d={line} />
        {observations.map((item, index) => (
          <circle
            className={item.is_unusual ? "anomaly-point flagged" : "anomaly-point"}
            key={`${item.timestamp}-${index}`}
            cx={x(index)}
            cy={y(item.anomaly_score)}
            r={item.is_unusual ? 2.8 : 1.8}
          >
            <title>
              {`${item.timestamp} · score ${item.anomaly_score.toFixed(6)} · ${
                item.is_unusual ? "unusual" : "normal"
              }`}
            </title>
          </circle>
        ))}
        <text className="chart-axis-label" x={left} y={height - 8}>
          {observations[0].timestamp}
        </text>
        <text className="chart-axis-label" x={right} y={height - 8} textAnchor="end">
          {observations[observations.length - 1].timestamp}
        </text>
      </svg>
    </div>
  );
}
