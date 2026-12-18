import SegmentationOverlay from "./components/SegmentationOverlay";
import WebcamCapture from "./components/WebcamCapture";
import { useEffect, useRef, useState } from "react";
import {
  Activity, AlertTriangle, CheckCircle2, Camera, ClipboardList,
  FileImage, Gauge, LayoutDashboard, LoaderCircle, ScanLine,
  Upload, X, Zap,
} from "lucide-react";
import "./App.css";

const API_BASE = (import.meta.env.VITE_API_URL ?? "/api").replace(/\/$/, "");

function App() {
  const [activePage, setActivePage] = useState("Dashboard");
  const [selectedImage, setSelectedImage] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [annotatedUrl, setAnnotatedUrl] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [confidence, setConfidence] = useState(0.25);
  const [visualMode, setVisualMode] = useState("annotated");
  const [backendStatus, setBackendStatus] = useState("checking");
  const [isLoading, setIsLoading] = useState(false);
  const [predictionError, setPredictionError] = useState(null);
  const [inspectionHistory, setInspectionHistory] = useState([]);
  const [showWebcam, setShowWebcam] = useState(false);
  const [selectedHistory, setSelectedHistory] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef(null);

  useEffect(() => {
    let active = true;
    fetch(`${API_BASE}/health`)
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error("unhealthy"))))
      .then((data) => {
        if (active) {
          setBackendStatus(data?.status === "healthy" ? "ready" : "offline");
        }
      })
      .catch(() => {
        if (active) setBackendStatus("offline");
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  useEffect(() => {
    return () => {
      if (annotatedUrl) URL.revokeObjectURL(annotatedUrl);
    };
  }, [annotatedUrl]);

  const handleFile = (file) => {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setPredictionError("Please select a valid image.");
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      setPredictionError("Image size must be less than 10 MB.");
      return;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    if (annotatedUrl) URL.revokeObjectURL(annotatedUrl);

    setSelectedImage(file);
    setPreviewUrl(URL.createObjectURL(file));
    setPrediction(null);
    setPredictionError(null);
    setAnnotatedUrl(null);
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setIsDragging(false);
    handleFile(event.dataTransfer.files[0]);
  };

  const parseErrorMessage = async (response) => {
    const text = await response.text();
    try {
      const parsed = JSON.parse(text);
      if (parsed?.detail) return parsed.detail;
    } catch {
      // ignore non-JSON error body
    }
    return text || response.statusText;
  };

  const runInspection = async () => {
    if (!selectedImage) {
      setPredictionError("Please select an image first.");
      return;
    }

    setIsLoading(true);
    setPredictionError(null);
    setPrediction(null);

    if (annotatedUrl) {
      URL.revokeObjectURL(annotatedUrl);
      setAnnotatedUrl(null);
    }

    try {
      const jsonFormData = new FormData();
      jsonFormData.append("file", selectedImage);

      const visualFormData = new FormData();
      visualFormData.append("file", selectedImage);

      const query = `?confidence=${encodeURIComponent(confidence)}`;

      const [predictRes, visualRes] = await Promise.all([
        fetch(`${API_BASE}/predict${query}`, {
          method: "POST",
          body: jsonFormData,
        }),
        fetch(`${API_BASE}/predict/visual${query}`, {
          method: "POST",
          body: visualFormData,
        }),
      ]);

      if (!predictRes.ok) {
        const msg = await parseErrorMessage(predictRes);
        throw new Error(`Backend error (${predictRes.status}): ${msg}`);
      }

      const data = await predictRes.json();
      setPrediction(data);
      setBackendStatus("ready");

      if (visualRes.ok) {
        const blob = await visualRes.blob();
        setAnnotatedUrl(URL.createObjectURL(blob));
      }

      const detections = data.detections || [];

      setInspectionHistory((previous) => [
        {
          id: Date.now(),
          filename: selectedImage.name,
          date: new Date().toLocaleString(),
          detections: data.number_of_detections ?? detections.length,
          latency: data.latency ?? null,
          classes: detections.map(
            (item) => item.class_name || item.class || "Defect"
          ),
          details: data,
        },
        ...previous,
      ]);
    } catch (error) {
      console.error("Inspection error:", error);

      setPredictionError(
        error instanceof TypeError
          ? "Cannot connect to the backend. Check that FastAPI is running and the proxy is configured."
          : `Inspection failed: ${error.message}`
      );
    } finally {
      setIsLoading(false);
    }
  };

  const handleWebcamCapture = (file) => {
    setShowWebcam(false);
    handleFile(file);
    setActivePage("Inspection");
  };

  const navigation = [
    { name: "Dashboard", icon: LayoutDashboard },
    { name: "Inspection", icon: ScanLine },
    { name: "History", icon: ClipboardList },
  ];

  const detectionCount =
    prediction?.number_of_detections ?? prediction?.detections?.length ?? 0;

  const polygons = (prediction?.detections || [])
    .map((item) => item.polygon)
    .filter((poly) => Array.isArray(poly) && poly.length >= 3);

  return (
    <div className="app-container">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon"><ScanLine /></div>
          <div><h2>InspectAI</h2><span>Industrial Inspection</span></div>
        </div>

        <nav className="navigation">
          {navigation.map(({ name, icon: Icon }) => (
            <button
              key={name}
              className={activePage === name ? "nav-item active" : "nav-item"}
              onClick={() => setActivePage(name)}
            >
              <Icon size={19} /> {name}
            </button>
          ))}
        </nav>

        <div className="sidebar-status">
          <span className={`status-dot ${backendStatus === "offline" ? "offline" : ""}`} />
          AI system
          <strong className={backendStatus === "offline" ? "offline" : ""}>
            {backendStatus === "ready"
              ? "Ready"
              : backendStatus === "offline"
                ? "Offline"
                : "Checking..."}
          </strong>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div>
            <h1>{activePage}</h1>
            <p>AI-powered visual quality inspection</p>
          </div>
          <div className="topbar-status"><Activity size={17} /> REAL YOLO PREDICTION</div>
        </header>

        {activePage === "Dashboard" && (
          <section className="page-content">
            <div className="welcome-section">
              <h2>Inspection Dashboard</h2>
              <p>Monitor and analyze industrial product quality.</p>
            </div>

            <div className="stats-grid">
              <div className="stat-card">
                <FileImage />
                <span>Total inspections</span>
                <strong>{inspectionHistory.length}</strong>
              </div>
              <div className="stat-card">
                <AlertTriangle />
                <span>Total detections</span>
                <strong>{inspectionHistory.reduce((sum, item) => sum + item.detections, 0)}</strong>
              </div>
              <div className="stat-card">
                <Gauge />
                <span>Last inference</span>
                <strong>{prediction?.latency != null ? `${prediction.latency} ms` : "—"}</strong>
              </div>
            </div>

            <div className="panel">
              <h3><Zap size={19} /> Quick inspection</h3>
              <p>Upload an image or capture one using your camera.</p>
              <button className="primary-button" onClick={() => setActivePage("Inspection")}>
                <ScanLine size={18} /> Start inspection
              </button>
            </div>

            <div className="panel">
              <h3>Recent inspections</h3>
              {inspectionHistory.length === 0 ? (
                <p>No inspections yet.</p>
              ) : inspectionHistory.slice(0, 5).map((item) => (
                <div className="history-row" key={item.id}>
                  <span>{item.filename}</span>
                  <strong>{item.detections} detections</strong>
                  <small>{item.date}</small>
                </div>
              ))}
            </div>
          </section>
        )}

        {activePage === "Inspection" && (
          <section className="page-content">
            <div className="panel">
              <h2>New inspection</h2>
              <p>Upload an industrial product image to analyze it with YOLO.</p>

              <div
                className={`upload-area ${isDragging ? "dragging" : ""}`}
                onDragOver={(event) => { event.preventDefault(); setIsDragging(true); }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={handleDrop}
                onClick={() => fileInputRef.current?.click()}
              >
                <Upload size={35} />
                <h3>Drop your image here</h3>
                <p>or click to browse (maximum 10 MB)</p>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*"
                  hidden
                  onChange={(event) => {
                    handleFile(event.target.files[0]);
                    event.target.value = "";
                  }}
                />
              </div>

              <div className="inspection-controls">
                <button className="secondary-button" onClick={() => setShowWebcam(true)}>
                  <Camera size={18} /> Capture with webcam
                </button>

                <label className="confidence-control">
                  <span>Confidence threshold: <strong>{confidence.toFixed(2)}</strong></span>
                  <input
                    type="range"
                    min="0.05"
                    max="0.95"
                    step="0.05"
                    value={confidence}
                    onChange={(event) => setConfidence(parseFloat(event.target.value))}
                  />
                </label>
              </div>

              {previewUrl && (
                <div className="image-preview">
                  <h3>Selected image: {selectedImage.name}</h3>
                  <img src={previewUrl} alt="Selected inspection" />
                  <button className="primary-button" onClick={runInspection} disabled={isLoading}>
                    {isLoading ? <><LoaderCircle className="spin" /> Analyzing...</> : <><ScanLine /> Run YOLO inspection</>}
                  </button>
                </div>
              )}

              {predictionError && (
                <div className="error-message"><AlertTriangle /> {predictionError}</div>
              )}
            </div>

            {prediction && (
              <div className="panel results-panel">
                <h2><CheckCircle2 /> Inspection results</h2>
                <div className="stats-grid">
                  <div className="stat-card">
                    <AlertTriangle />
                    <span>Detections</span>
                    <strong>{detectionCount}</strong>
                  </div>
                  <div className="stat-card">
                    <Gauge />
                    <span>Inference latency</span>
                    <strong>{prediction.latency != null ? `${prediction.latency} ms` : "—"}</strong>
                  </div>
                  <div className="stat-card">
                    <FileImage />
                    <span>Resolution</span>
                    <strong>
                      {prediction.image_width && prediction.image_height
                        ? `${prediction.image_width} × ${prediction.image_height}`
                        : "—"}
                    </strong>
                  </div>
                </div>

                {(annotatedUrl || previewUrl) && (
                  <div className="result-image">
                    <div className="result-header">
                      <h3>Visual output</h3>
                      <div className="view-tabs">
                        <button
                          type="button"
                          className={visualMode === "annotated" ? "tab-button active" : "tab-button"}
                          onClick={() => setVisualMode("annotated")}
                          disabled={!annotatedUrl}
                        >
                          YOLO Annotated
                        </button>
                        <button
                          type="button"
                          className={visualMode === "overlay" ? "tab-button active" : "tab-button"}
                          onClick={() => setVisualMode("overlay")}
                          disabled={!previewUrl}
                        >
                          Segmentation Mask
                        </button>
                      </div>
                    </div>

                    {visualMode === "annotated" && annotatedUrl ? (
                      <img src={annotatedUrl} alt="YOLO annotated result" />
                    ) : (
                      <SegmentationOverlay
                        imageUrl={previewUrl}
                        polygons={polygons}
                        imageWidth={prediction.image_width}
                        imageHeight={prediction.image_height}
                      />
                    )}
                  </div>
                )}

                {prediction.detections?.length > 0 ? (
                  <div className="detections-list">
                    <h3>Detected objects</h3>
                    {prediction.detections.map((item, index) => (
                      <div className="history-row" key={index}>
                        <div>
                          <strong>{item.class_name || item.class || "Defect"}</strong>
                          {Array.isArray(item.box) && item.box.length === 4 && (
                            <small className="detection-meta">
                              {" "}· Box [{item.box.map((v) => Math.round(v)).join(", ")}]
                              {Array.isArray(item.polygon) ? ` · ${item.polygon.length} mask pts` : ""}
                            </small>
                          )}
                        </div>
                        <span>Confidence: {item.confidence != null ? `${(item.confidence * 100).toFixed(1)}%` : "—"}</span>
                      </div>
                    ))}
                  </div>
                ) : <p>No defects detected by the model.</p>}
              </div>
            )}
          </section>
        )}

        {activePage === "History" && (
          <section className="page-content">
            <div className="panel">
              <h2><ClipboardList /> Inspection history</h2>
              {inspectionHistory.length === 0 ? <p>No inspection history available.</p> :
                inspectionHistory.map((item) => (
                  <button
                    className="history-row history-button"
                    key={item.id}
                    onClick={() => setSelectedHistory(item)}
                  >
                    <span>{item.filename}</span>
                    <strong>{item.detections} detections</strong>
                    <small>{item.date}</small>
                  </button>
                ))}
            </div>
            {selectedHistory && (
              <div className="panel">
                <button className="close-button" onClick={() => setSelectedHistory(null)}><X /></button>
                <h3>Inspection details</h3>
                <p>File: {selectedHistory.filename}</p>
                <p>Date: {selectedHistory.date}</p>
                <p>Detections: {selectedHistory.detections}</p>
                <p>Latency: {selectedHistory.latency != null ? `${selectedHistory.latency} ms` : "—"}</p>
                <p>Classes: {selectedHistory.classes.join(", ") || "None"}</p>
                {selectedHistory.details?.detections?.length > 0 && (
                  <div className="detections-list">
                    <h4>Detections breakdown</h4>
                    {selectedHistory.details.detections.map((det, idx) => (
                      <div className="history-row" key={idx}>
                        <strong>{det.class_name || "Defect"}</strong>
                        <span>{det.confidence != null ? `${(det.confidence * 100).toFixed(1)}%` : "—"}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </section>
        )}
      </main>

      {showWebcam && (
        <div className="modal-backdrop">
          <div className="webcam-modal">
            <WebcamCapture onCapture={handleWebcamCapture} onClose={() => setShowWebcam(false)} />
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
