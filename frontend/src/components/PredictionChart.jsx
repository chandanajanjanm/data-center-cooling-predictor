import React from "react";

const WIDTH = 720;
const HEIGHT = 238;
const PLOT = { left: 48, right: 690, top: 20, bottom: 190 };

function format(value) {
  return Number(value).toFixed(1);
}

export default function PredictionChart({ sequence, prediction }) {
  const historical = sequence.map((row) => row[0]);
  const future = prediction
    ? [
        prediction.persistence["30_min"],
        prediction.persistence["60_min"],
        prediction.regularized_ann["30_min"],
        prediction.regularized_ann["60_min"],
      ]
    : [];
  const values = [...historical, ...future].filter(Number.isFinite);
  const min = Math.min(...values);
  const max = Math.max(...values);
  const padding = Math.max((max - min) * 0.22, 0.5);
  const low = min - padding;
  const high = max + padding;
  const y = (value) =>
    PLOT.bottom - ((value - low) / (high - low)) * (PLOT.bottom - PLOT.top);
  const historyX = (index) =>
    PLOT.left + (index / Math.max(historical.length - 1, 1)) * 390;
  const lastX = historyX(historical.length - 1);
  const future30X = lastX + 116;
  const future60X = PLOT.right;
  const lastValue = historical[historical.length - 1];
  const persistence30 = prediction?.persistence["30_min"] ?? lastValue;
  const persistence60 = prediction?.persistence["60_min"] ?? lastValue;
  const ann30 = prediction?.regularized_ann["30_min"];
  const ann60 = prediction?.regularized_ann["60_min"];
  const historyPoints = historical
    .map((value, index) => `${historyX(index)},${y(value)}`)
    .join(" ");
  const gridValues = Array.from({ length: 4 }, (_, index) =>
    high - ((high - low) * index) / 3,
  );

  return (
    <div className="chart-scroll">
      <svg
        className="temperature-chart"
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        role="img"
        aria-label="Historical mean inlet temperature and forecast"
      >
        {gridValues.map((value, index) => (
          <g key={index}>
            <line
              x1={PLOT.left}
              x2={PLOT.right}
              y1={y(value)}
              y2={y(value)}
              className="chart-grid-line"
            />
            <text x="0" y={y(value) + 4} className="chart-axis-label">
              {format(value)}
            </text>
          </g>
        ))}
        <line
          x1={lastX + 10}
          x2={lastX + 10}
          y1={PLOT.top}
          y2={PLOT.bottom}
          className="chart-now-line"
        />
        <polyline points={historyPoints} className="history-line" />
        {historical.map((value, index) => (
          <circle
            key={index}
            cx={historyX(index)}
            cy={y(value)}
            r={index === historical.length - 1 ? 4 : 2}
            className="history-point"
          />
        ))}
        <line
          x1={lastX}
          y1={y(lastValue)}
          x2={future30X}
          y2={y(persistence30)}
          className="persistence-line"
        />
        <line
          x1={future30X}
          y1={y(persistence30)}
          x2={future60X}
          y2={y(persistence60)}
          className="persistence-line"
        />
        <circle cx={future30X} cy={y(persistence30)} r="4" className="persistence-point" />
        <circle cx={future60X} cy={y(persistence60)} r="4" className="persistence-point" />
        {prediction && (
          <>
            <line
              x1={lastX}
              y1={y(lastValue)}
              x2={future30X}
              y2={y(ann30)}
              className="ann-line"
            />
            <line
              x1={future30X}
              y1={y(ann30)}
              x2={future60X}
              y2={y(ann60)}
              className="ann-line"
            />
            <circle cx={future30X} cy={y(ann30)} r="4" className="ann-point" />
            <circle cx={future60X} cy={y(ann60)} r="4" className="ann-point" />
          </>
        )}
        <text x={PLOT.left} y="222" className="chart-axis-label">−110 min</text>
        <text x={lastX - 10} y="222" className="chart-axis-label">now</text>
        <text x={future30X - 12} y="222" className="chart-axis-label">+30 min</text>
        <text x={future60X - 12} y="222" className="chart-axis-label">+60 min</text>
      </svg>
    </div>
  );
}