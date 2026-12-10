import React from "react";

function formatMae(value) {
  return `${Number(value).toFixed(4)}°C`;
}

export default function ModelPerformance({
  metrics,
  modelInfo,
  metricsError,
  modelInfoError,
}) {
  const results = metrics?.results || [];

  return (
    <div className="page-wrap">
      <section className="page-heading">
        <div>
          <div className="eyebrow">EVALUATION · HELD-OUT TEST SET</div>
          <h1>Model performance</h1>
          <p>Compare the reported mean absolute error at both forecast horizons.</p>
        </div>
      </section>

      <div className="performance-callout">
        <span className="callout-check">↗</span>
        <div>
          <strong>Persistence is the overall test-set winner.</strong>
          <p>
            It has lower MAE than each ANN at both 30 and 60 minutes. The
            Regularized Delta ANN is the best-performing ANN, not the overall winner.
          </p>
        </div>
      </div>

      <section className="panel performance-panel">
        <div className="panel-heading">
          <div>
            <div className="eyebrow">MEAN ABSOLUTE ERROR</div>
            <h2>Test-set comparison</h2>
          </div>
          <span className="unit-pill">Lower is better · °C</span>
        </div>
        {metrics ? (
          <div className="table-scroll">
            <table className="metrics-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>30-minute MAE</th>
                  <th>60-minute MAE</th>
                  <th>Result</th>
                </tr>
              </thead>
              <tbody>
                {results.map((row) => (
                  <tr key={row.model}>
                    <td>
                      <span className="model-name">{row.model}</span>
                    </td>
                    <td>{formatMae(row.mae_30min)}</td>
                    <td>{formatMae(row.mae_60min)}</td>
                    <td>
                      <span className={`result-tag ${row.model === metrics.overall_best_model ? "winner" : ""}`}>
                        {row.model === metrics.overall_best_model
                          ? "Overall best"
                          : row.model === "Regularized Delta ANN"
                            ? "Best ANN"
                            : "Compared"}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="table-footnote">
              {metrics.dataset}. Reported values are MAE in degrees Celsius.
            </p>
          </div>
        ) : metricsError ? (
          <div className="empty-chart" role="alert">
            Model metrics unavailable: {metricsError}
          </div>
        ) : (
          <div className="empty-chart">Loading evaluation results…</div>
        )}
      </section>

      <section className="panel scope-panel">
        <div className="panel-heading">
          <div>
            <div className="eyebrow">MODEL SCOPE</div>
            <h2>What this model forecasts</h2>
          </div>
        </div>
        {modelInfoError ? (
          <div className="error-banner" role="alert">
            <strong>Model information unavailable</strong>
            <span>{modelInfoError}</span>
          </div>
        ) : (
          <div className="scope-grid">
            <div>
              <span className="scope-number">
                {modelInfo?.input?.time_steps ?? 12} ×{" "}
                {modelInfo?.input?.feature_order?.length ?? 10}
              </span>
              <strong>Input sequence</strong>
              <p>
                {modelInfo?.input?.time_steps ?? 12} recent time steps with{" "}
                {modelInfo?.input?.feature_order?.length ?? 10} engineered aggregate features.
              </p>
            </div>
            {(modelInfo?.targets || []).map((target) => (
              <div key={target.horizon_minutes}>
                <span className="scope-number">+{target.horizon_minutes} min</span>
                <strong>{target.name}</strong>
                <p>Forecast of average inlet temperature.</p>
              </div>
            ))}
          </div>
        )}
        <div className="limitation-note">
          <strong>Important limitation</strong>
          <p>
            This project has no labeled cooling-system failure data or validated
            failure classifications. It does not predict failures or provide
            validated safety alerts.
          </p>
        </div>
      </section>
    </div>
  );
}