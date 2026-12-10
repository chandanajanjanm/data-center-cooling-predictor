const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000"
).replace(/\/$/, "");

async function request(path, options) {
  let response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, options);
  } catch (error) {
    throw new Error(
      `Could not connect to the API at ${API_BASE_URL}. Start the backend and try again.`,
      { cause: error },
    );
  }

  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = Array.isArray(body.detail)
      ? body.detail
          .map((issue) => `${issue.loc?.slice(-1)[0] || "request"}: ${issue.msg}`)
          .join("; ")
      : body.detail;
    throw new Error(detail || `API request failed (${response.status})`);
  }
  return body;
}

export function getSampleSequence() {
  return request("/sample-sequence");
}

export function getModelInfo() {
  return request("/model-info");
}

export function getMetrics() {
  return request("/metrics");
}

export function predict(sequence) {
  return request("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sequence }),
  });
}

export function analyzeAnomaly(features) {
  return request("/anomaly/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ features }),
  });
}

export function getAnomalySummary() {
  return request("/anomaly/summary");
}

export function getAnomalyHistory(limit = 180) {
  return request(`/anomaly/history?limit=${limit}`);
}