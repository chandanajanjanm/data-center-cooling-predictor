import React from "react";
import PredictionChart from "../components/PredictionChart.jsx";

function formatTemperature(value) {
  return Number.isFinite(value) ? `${value.toFixed(2)}°C` : "—";
}

function formatTimestamp(value) {
  if (!value) return "—";
  return value.replace("T", " ");
}

export default function Dashboard({
  sample,
  prediction,
  loadingSample,
  loadingPrediction,
  sampleError,
  predictionError,
  onRunForecast,
}) {
  const latestFeatures =
    sample && sample.sequence.length
      ? sample.sequence[sample.sequence.length - 1]
      : [];
  const currentTemperature = prediction?.current_inlet_mean ?? latestFeatures[0];

  return (
    <div className="page-wrap">
      <section className="page-heading">
        <div>
          <div className="eyebrow">THERMAL MONITORING · FORECAST</div>
          <h1>Inlet temperature outlook</h1>
          <p>
            Forecast the average inlet temperature 30 and 60 minutes ahead
            from a sequence of recent operating conditions.
          </p>
        </div>
        <button
          className="primary-button"
          onClick={onRunForecast}
          disabled={!sample || loadingPrediction}
        >
          <span aria-hidden="true">{loadingPrediction ? "◌" : "↗"}</span>
          {loadingPrediction ? "Forecasting…" : prediction ? "Refresh forecast" : "Run forecast"}
        </button>
      </section>

      {sampleError && (
        <div className="error-banner" role="alert">
          <strong>Historical sample unavailable</strong>
          <span>{sampleError}</span>
        </div>
      )}
      {predictionError && (
        <div className="error-banner" role="alert">
          <strong>Forecast could not be generated</strong>
          <span>{predictionError}</span>
        </div>
      )}

      <section className="metric-grid" aria-label="Temperature forecast summary">
        <article className="metric-card current-card">
          <div className="metric-label">CURRENT INLET MEAN</div>
          <div className="metric-value">
            {loadingSample ? "…" : formatTemperature(currentTemperature)}
          </div>
          <div className="metric-meta">
            <span className="metric-indicator" />
            {sample ? `Historical sample · ${formatTimestamp(sample.timestamp_end)}` : "Awaiting data"}
          </div>
        </article>
        <ForecastCard
          title="30-MINUTE OUTLOOK"
          prediction={prediction}
          horizon="30_min"
          fallback={currentTemperature}
          tone="blue"
        />
        <ForecastCard
          title="60-MINUTE OUTLOOK"
          prediction={prediction}
          horizon="60_min"
          fallback={currentTemperature}
          tone="violet"
        />
      </section>

      <div className="content-grid">
        <section className="panel chart-panel">
          <div className="panel-heading">
            <div>
              <div className="eyebrow">TEMPERATURE TREND</div>
              <h2>Recent sequence & forecast</h2>
            </div>
            <span className="unit-pill">°C</span>
          </div>
          {sample ? (
            <PredictionChart
              sequence={sample.sequence}
              prediction={prediction}
            />
          ) : (
            <div className="empty-chart">
              {loadingSample ? "Loading historical sequence…" : "No sequence available"}
            </div>
          )}
          <div className="chart-legend">
            <span><i className="legend-dot history" />Historical inlet mean</span>
            <span><i className="legend-dot persistence" />Persistence baseline</span>
            <span><i className="legend-dot ann" />Regularized Delta ANN</span>
          </div>
        </section>

        <section className="panel sequence-panel">
          <div className="panel-heading">
            <div>
              <div className="eyebrow">MODEL INPUT</div>
              <h2>Latest feature snapshot</h2>
            </div>
            <span className="step-pill">12 × 10</span>
          </div>
          <p className="panel-description">
            Each forecast uses 12 consecutive 10-minute observations. These
            are aggregate features, not distinct physical sensor types.
          </p>
          <div className="feature-list">
            {(sample?.feature_order || []).map((feature, index) => (
              <div className="feature-row" key={feature}>
                <span>{feature.replaceAll("_", " ")}</span>
                <strong>
                  {Number.isFinite(latestFeatures[index])
                    ? latestFeatures[index].toLocaleString(undefined, {
                        maximumFractionDigits: 2,
                      })
                    : "—"}
                </strong>
              </div>
            ))}
          </div>
          {sample && (
            <div className="sequence-source">
              <span>Sample window</span>
              <strong>{formatTimestamp(sample.timestamp_start)}</strong>
              <span>through</span>
              <strong>{formatTimestamp(sample.timestamp_end)}</strong>
              <small>
                Historical data · timezone unspecified · shown as stored
              </small>
            </div>
          )}
        </section>
      </div>

      {prediction && (
        <div className="notice-banner">
          <span className="notice-symbol">i</span>
          <p>{prediction.notice}</p>
        </div>
      )}
    </div>
  );
}

function ForecastCard({ title, prediction, horizon, fallback, tone }) {
  const baseline = prediction?.persistence?.[horizon] ?? fallback;
  const ann = prediction?.regularized_ann?.[horizon];
  return (
    <article className="metric-card">
      <div className="metric-label">{title}</div>
      <div className={`metric-value ${tone}`}>
        {prediction ? formatTemperature(ann) : "—"}
      </div>
      <div className="metric-meta forecast-meta">
        <span>Regularized Delta ANN</span>
        <span className="baseline-value">Baseline {formatTemperature(baseline)}</span>
      </div>
    </article>
  );
}