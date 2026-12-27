import { useCallback, useEffect, useState } from "react";
import "./MonitoringPage.css";

const PSI_THRESHOLD = 0.2;

// Fictional values, only shown when the user asks for them
const EXAMPLE = {
  drift_share: 0.42,
  max_psi: 0.31,
  n_features: 12,
  n_drifted: 5,
  should_retrain: true,
  generated_at: "2026-12-27T02:00:00Z",
  last_retrain_at: null,
  features: {
    brightness_mean: { psi: 0.31, drifted: true },
    sharpness: { psi: 0.27, drifted: true },
    contrast: { psi: 0.02, drifted: false },
  },
};

const formatDate = (value) =>
  value ? new Date(value).toLocaleString("en-GB") : "Never";

export default function MonitoringPage({ apiBase }) {
  const [status, setStatus] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(true);
  const [isExample, setIsExample] = useState(false);

  const load = useCallback(async () => {
    try {
      const response = await fetch(`${apiBase}/monitoring/status`);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      if (typeof data.drift_share !== "number" || !data.features) {
        throw new Error("Unexpected response format");
      }
      setStatus(data);
      setError(null);
      setIsExample(false);
    } catch (err) {
      setError(err.message);
      setStatus(null);
    } finally {
      setLoading(false);
    }
  }, [apiBase]);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect
    load();
  }, [load]);

  const showExample = () => {
    setStatus(EXAMPLE);
    setError(null);
    setIsExample(true);
  };

  if (loading) return <section className="page-content">Loading…</section>;

  if (!status) {
    return (
      <section className="page-content">
        <div className="panel monitoring-panel">
          <h3>Monitoring data unavailable</h3>
          <p>{error}</p>
          <button onClick={load}>Retry</button>
          <button onClick={showExample}>Show example data</button>
        </div>
      </section>
    );
  }

  const features = Object.entries(status.features).sort(
    ([, a], [, b]) => b.psi - a.psi,
  );
  const cards = [
    ["Drift share", `${Math.round(status.drift_share * 100)}%`],
    ["Max PSI", status.max_psi.toFixed(2)],
    ["Drifted features", `${status.n_drifted} / ${status.n_features}`],
    ["Last retraining", formatDate(status.last_retrain_at)],
  ];

  return (
    <section className="page-content">
      {isExample && (
        <div className="monitoring-banner">Example data, not real results.</div>
      )}

      <div className="monitoring-cards">
        {cards.map(([label, value]) => (
          <div className="panel monitoring-panel" key={label}>
            <span>{label}</span>
            <strong>{value}</strong>
          </div>
        ))}
      </div>

      <div className="panel monitoring-panel">
        <h3>
          {status.should_retrain ? "Retraining recommended" : "Model stable"}
        </h3>
        <p>Updated: {formatDate(status.generated_at)}</p>
        {features.map(([name, { psi, drifted }]) => (
          <div className="monitoring-row" key={name}>
            <span>{name}</span>
            <meter
              min="0"
              max="0.5"
              high={PSI_THRESHOLD}
              optimum="0"
              value={psi}
              aria-label={`PSI of ${name}`}
            />
            <span>
              {psi.toFixed(2)} {drifted ? "Drift" : "OK"}
            </span>
          </div>
        ))}
        <button onClick={load}>Refresh</button>
      </div>
    </section>
  );
}
