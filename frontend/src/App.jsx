
import SegmentationOverlay from "./components/SegmentationOverlay";
import WebcamCapture from "./components/WebcamCapture";
import MonitoringPage from "./components/MonitoringPage";

import { useEffect, useRef, useState } from "react";

import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Camera,
  ChevronRight,
  ClipboardList,
  Clock3,
  Cpu,
  FileImage,
  Gauge,
  LayoutDashboard,
  LoaderCircle,
  ScanLine,
  Search,
  ShieldCheck,
  Upload,
  X,
  Zap,
  RefreshCw,
  Eye,
  Image as ImageIcon,
  ArrowUpRight,
  CircleDot,
} from "lucide-react";

import "./App.css";

const API_BASE = (
  import.meta.env.VITE_API_URL ?? "/api"
).replace(/\/$/, "");

function App() {
  const [activePage, setActivePage] = useState("Dashboard");

  const [selectedImage, setSelectedImage] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [annotatedUrl, setAnnotatedUrl] = useState(null);

  const [prediction, setPrediction] = useState(null);
  const [confidence, setConfidence] = useState(0.25);
  const [visualMode, setVisualMode] = useState("annotated");

  const [isLoading, setIsLoading] = useState(false);
  const [predictionError, setPredictionError] = useState(null);

  const [inspectionHistory, setInspectionHistory] = useState([]);
  const [selectedHistory, setSelectedHistory] = useState(null);

  const [showWebcam, setShowWebcam] = useState(false);
  const [isDragging, setIsDragging] = useState(false);

  const [searchTerm, setSearchTerm] = useState("");

  const fileInputRef = useRef(null);

  // Cleanup image URLs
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

  // Navigation
  const navigation = [
    { name: "Dashboard", icon: LayoutDashboard },
    { name: "Inspection", icon: ScanLine },
    { name: "History", icon: ClipboardList },
    { name: "Monitoring", icon: Activity },
  ];

  // File selection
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
    setVisualMode("annotated");
    setSelectedHistory(null);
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
      // Non-JSON error response
    }

    return text || response.statusText;
  };

  // YOLO inspection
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
        const message = await parseErrorMessage(predictRes);

        throw new Error(
          `Backend error (${predictRes.status}): ${message}`
        );
      }

      const data = await predictRes.json();

      setPrediction(data);

      if (visualRes.ok) {
        const blob = await visualRes.blob();
        setAnnotatedUrl(URL.createObjectURL(blob));
      }

      const detections = data.detections || [];

      const historyItem = {
        id: Date.now(),
        filename: selectedImage.name,
        date: new Date().toLocaleString(),
        detections:
          data.number_of_detections ?? detections.length,
        latency: data.latency ?? null,
        classes: detections.map(
          (item) => item.class_name || item.class || "Defect"
        ),
        details: data,
      };

      setInspectionHistory((previous) => [
        historyItem,
        ...previous,
      ]);

    } catch (error) {
      console.error("Inspection error:", error);

      setPredictionError(
        error instanceof TypeError
          ? "Cannot connect to the backend. Check FastAPI and the proxy configuration."
          : `Inspection failed: ${error.message}`
      );
    } finally {
      setIsLoading(false);
    }
  };

  // Webcam
  const handleWebcamCapture = (file) => {
    setShowWebcam(false);
    handleFile(file);
    setActivePage("Inspection");
  };

  // Derived data
  const detectionCount =
    prediction?.number_of_detections ??
    prediction?.detections?.length ??
    0;

  const totalDetections = inspectionHistory.reduce(
    (sum, item) => sum + item.detections,
    0
  );

  const averageLatency = inspectionHistory.length
    ? Math.round(
        inspectionHistory.reduce(
          (sum, item) => sum + (item.latency || 0),
          0
        ) / inspectionHistory.length
      )
    : 0;

  const polygons = (prediction?.detections || [])
    .map((item) => item.polygon)
    .filter(
      (polygon) =>
        Array.isArray(polygon) && polygon.length >= 3
    );

  const filteredHistory = inspectionHistory.filter((item) =>
    item.filename.toLowerCase().includes(searchTerm.toLowerCase())
  );

  const pageDescriptions = {
    Dashboard: "Overview of inspection activity and performance.",
    Inspection: "Analyze industrial images using YOLO AI.",
    History: "Review your previous inspection results.",
    Monitoring: "Track data drift and retraining status.",
  };

  const openInspection = () => {
    setActivePage("Inspection");
    setSelectedHistory(null);
  };

  const resetInspection = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    if (annotatedUrl) URL.revokeObjectURL(annotatedUrl);

    setSelectedImage(null);
    setPreviewUrl(null);
    setAnnotatedUrl(null);
    setPrediction(null);
    setPredictionError(null);
    setSelectedHistory(null);

    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  return (
    <div className="app-container">

      {/* SIDEBAR */}

      <aside className="sidebar">

        <div className="brand">
          <div className="brand-icon">
            <ScanLine size={25} />
          </div>

          <div className="brand-text">
            <h2>Inspect<span>AI</span></h2>
            <p>INDUSTRIAL INTELLIGENCE</p>
          </div>
        </div>

        <div className="sidebar-label">WORKSPACE</div>

        <nav className="navigation">
          {navigation.map(({ name, icon: Icon }) => (
            <button
              key={name}
              className={
                activePage === name
                  ? "nav-item active"
                  : "nav-item"
              }
              onClick={() => {
                setActivePage(name);
                setSelectedHistory(null);
              }}
            >
              <Icon size={19} />
              <span>{name}</span>

              {activePage === name && (
                <ChevronRight size={15} className="nav-arrow" />
              )}
            </button>
          ))}
        </nav>

        <div className="sidebar-spacer" />

      </aside>

      {/* MAIN CONTENT */}

      <main className="main-content">

        {/* TOPBAR */}

        <header className="topbar">

          <div className="topbar-left">
            <div className="breadcrumb">
              WORKSPACE <ChevronRight size={13} />
              <span>{activePage.toUpperCase()}</span>
            </div>

            <h1>{activePage}</h1>

            <p>{pageDescriptions[activePage]}</p>
          </div>

        </header>

        {/* DASHBOARD */}

        {activePage === "Dashboard" && (

          <section className="page-content">

            <div className="welcome-section">

              <div>
                <span className="eyebrow">
                  <Activity size={14} />
                  OVERVIEW
                </span>

                <h2>
                  Inspection <span>Overview</span>
                </h2>

                <p>
                  Your industrial quality control center.
                  Monitor inspections and AI performance.
                </p>
              </div>

              <button
                className="primary-button"
                onClick={openInspection}
              >
                <ScanLine size={18} />
                New inspection
                <ArrowUpRight size={16} />
              </button>

            </div>

            {/* KPI CARDS */}

            <div className="stats-grid">

              <div className="stat-card blue-card">

                <div className="stat-top">
                  <div className="stat-icon blue-icon">
                    <FileImage size={21} />
                  </div>
                  <span className="stat-tag">TOTAL</span>
                </div>

                <span className="stat-label">
                  Total inspections
                </span>

                <strong>{inspectionHistory.length}</strong>

                <div className="stat-bottom">
                  <span>Completed analyses</span>
                  <Activity size={16} />
                </div>

              </div>

              <div className="stat-card orange-card">

                <div className="stat-top">
                  <div className="stat-icon orange-icon">
                    <AlertTriangle size={21} />
                  </div>
                  <span className="stat-tag">YOLO</span>
                </div>

                <span className="stat-label">
                  Detected objects
                </span>

                <strong>{totalDetections}</strong>

                <div className="stat-bottom">
                  <span>Across all inspections</span>
                  <Eye size={16} />
                </div>

              </div>

              <div className="stat-card cyan-card">

                <div className="stat-top">
                  <div className="stat-icon cyan-icon">
                    <Gauge size={21} />
                  </div>
                  <span className="stat-tag">AVERAGE</span>
                </div>

                <span className="stat-label">
                  Inference latency
                </span>

                <strong>
                  {averageLatency ? `${averageLatency}` : "—"}
                  <small>{averageLatency ? " ms" : ""}</small>
                </strong>

                <div className="stat-bottom">
                  <span>Average processing time</span>
                  <Zap size={16} />
                </div>

              </div>

            </div>

            {/* DASHBOARD GRID */}

            <div className="dashboard-grid">

              <div className="panel activity-panel">

                <div className="panel-heading">
                  <div>
                    <span className="eyebrow">ACTIVITY</span>
                    <h3>Inspection activity</h3>
                  </div>

                  <span className="live-badge">
                    <span className="status-dot" />
                    LIVE SESSION
                  </span>
                </div>

                <div className="activity-chart">

                  <div className="chart-summary">
                    <div>
                      <strong>{inspectionHistory.length}</strong>
                      <span> inspections recorded</span>
                    </div>

                    <span className="chart-period">
                      CURRENT SESSION
                    </span>
                  </div>

                  {inspectionHistory.length === 0 ? (

                    <div className="empty-chart">
                      <Activity size={30} />
                      <strong>No activity yet</strong>
                      <span>
                        Run your first inspection to see activity here.
                      </span>
                    </div>

                  ) : (

                    <div className="bar-chart">
                      {inspectionHistory
                        .slice(0, 8)
                        .reverse()
                        .map((item) => (
                          <div
                            className="chart-column"
                            key={item.id}
                          >
                            <div className="bar-value">
                              {item.detections}
                            </div>

                            <div className="bar-track">
                              <div
                                className="bar-fill"
                                style={{
                                  height: `${
                                    Math.max(
                                      8,
                                      (item.detections /
                                        Math.max(
                                          ...inspectionHistory.map(
                                            (x) => x.detections
                                          ),
                                          1
                                        )) * 100
                                    )
                                  }%`,
                                }}
                              />
                            </div>

                            <span>
                              {item.filename.length > 9
                                ? item.filename.slice(0, 8) + "…"
                                : item.filename}
                            </span>
                          </div>
                        ))}
                    </div>

                  )}

                </div>

              </div>

              <div className="panel engine-panel">

                <div className="panel-heading">
                  <div>
                    <span className="eyebrow">SYSTEM</span>
                    <h3>AI Engine</h3>
                  </div>

                  <div className="engine-icon">
                    <Cpu size={22} />
                  </div>
                </div>

                <div className="engine-status">
                  <div className="engine-status-icon">
                    <ShieldCheck size={26} />
                  </div>

                  <div>
                    <strong>YOLO Inference</strong>
                    <span>Prediction interface configured</span>
                  </div>

                  <span className="ready-label">READY</span>
                </div>

                <div className="engine-details">

                  <div>
                    <span>Model</span>
                    <strong>YOLO11 Segmentation</strong>
                  </div>

                  <div>
                    <span>Confidence threshold</span>
                    <strong>{confidence.toFixed(2)}</strong>
                  </div>

                  <div>
                    <span>API endpoint</span>
                    <strong>/api/predict</strong>
                  </div>

                  <div>
                    <span>Input format</span>
                    <strong>Image</strong>
                  </div>

                </div>

                <button
                  className="secondary-button full-button"
                  onClick={openInspection}
                >
                  Open inspection workspace
                  <ChevronRight size={17} />
                </button>

              </div>

            </div>

            {/* RECENT ACTIVITY */}

            <div className="panel recent-panel">

              <div className="panel-heading">
                <div>
                  <span className="eyebrow">LATEST RECORDS</span>
                  <h3>Recent inspections</h3>
                </div>

                <button
                  className="text-button"
                  onClick={() => setActivePage("History")}
                >
                  View all <ArrowUpRight size={15} />
                </button>
              </div>

              {inspectionHistory.length === 0 ? (

                <div className="empty-state">
                  <div className="empty-icon">
                    <ImageIcon size={26} />
                  </div>
                  <strong>No inspections recorded</strong>
                  <p>
                    Your inspection history will appear here.
                  </p>
                  <button
                    className="secondary-button"
                    onClick={openInspection}
                  >
                    Start your first inspection
                  </button>
                </div>

              ) : (

                <div className="recent-list">

                  {inspectionHistory.slice(0, 5).map((item) => (

                    <div className="recent-row" key={item.id}>

                      <div className="file-icon">
                        <FileImage size={19} />
                      </div>

                      <div className="recent-file">
                        <strong>{item.filename}</strong>
                        <span>{item.date}</span>
                      </div>

                      <div className="recent-detections">
                        <strong>{item.detections}</strong>
                        <span>detections</span>
                      </div>

                      <span className="completed-badge">
                        <CheckCircle2 size={14} />
                        Completed
                      </span>

                    </div>

                  ))}

                </div>

              )}

            </div>

          </section>

        )}

        {/* INSPECTION PAGE */}

        {activePage === "Inspection" && (

          <section className="page-content">

            <div className="welcome-section">
              <div>
                <span className="eyebrow">
                  <ScanLine size={14} />
                  COMPUTER VISION
                </span>

                <h2>
                  New <span>Inspection</span>
                </h2>

                <p>
                  Upload an image and let the AI model analyze
                  your industrial product.
                </p>
              </div>
            </div>

            <div className="inspection-layout">

              {/* UPLOAD PANEL */}

              <div className="panel upload-panel">

                <div className="panel-heading">
                  <div>
                    <span className="eyebrow">STEP 01</span>
                    <h3>Image input</h3>
                  </div>

                  <ImageIcon size={22} className="heading-icon" />
                </div>

                <p className="panel-description">
                  Select an industrial product image for
                  AI-powered defect detection.
                </p>

                <div
                  className={`upload-area ${
                    isDragging ? "dragging" : ""
                  } ${previewUrl ? "has-image" : ""}`}
                  onDragOver={(event) => {
                    event.preventDefault();
                    setIsDragging(true);
                  }}
                  onDragLeave={() => setIsDragging(false)}
                  onDrop={handleDrop}
                  onClick={() => fileInputRef.current?.click()}
                >

                  {!previewUrl ? (

                    <div className="upload-content">
                      <div className="upload-icon">
                        <Upload size={30} />
                      </div>

                      <h3>Drop your image here</h3>

                      <p>
                        Drag and drop your image or{" "}
                        <span>browse files</span>
                      </p>

                      <div className="upload-formats">
                        JPG <span>·</span> PNG <span>·</span> WEBP
                      </div>

                      <small>Maximum file size: 10 MB</small>
                    </div>

                  ) : (

                    <div className="preview-container">
                      <img
                        src={previewUrl}
                        alt="Selected inspection"
                      />

                      <div className="preview-overlay">
                        <span>
                          <CheckCircle2 size={15} />
                          Image selected
                        </span>
                      </div>
                    </div>

                  )}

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

                {previewUrl && (

                  <div className="selected-file">

                    <div className="file-icon">
                      <FileImage size={19} />
                    </div>

                    <div className="selected-file-info">
                      <strong>{selectedImage.name}</strong>
                      <span>
                        {(selectedImage.size / (1024 * 1024)).toFixed(2)}
                        {" "}MB · Ready for analysis
                      </span>
                    </div>

                    <button
                      className="icon-button"
                      onClick={(event) => {
                        event.stopPropagation();
                        resetInspection();
                      }}
                      title="Remove image"
                    >
                      <X size={18} />
                    </button>

                  </div>

                )}

                <div className="upload-divider">
                  <span>OR</span>
                </div>

                <button
                  className="secondary-button camera-button"
                  onClick={() => setShowWebcam(true)}
                >
                  <Camera size={18} />
                  Capture using webcam
                </button>

                <div className="confidence-box">

                  <div className="confidence-heading">
                    <div>
                      <span className="eyebrow">MODEL SETTINGS</span>
                      <strong>Confidence threshold</strong>
                    </div>

                    <span className="confidence-value">
                      {confidence.toFixed(2)}
                    </span>
                  </div>

                  <input
                    className="confidence-slider"
                    type="range"
                    min="0.05"
                    max="0.95"
                    step="0.05"
                    value={confidence}
                    onChange={(event) =>
                      setConfidence(parseFloat(event.target.value))
                    }
                  />

                  <div className="slider-labels">
                    <span>0.05 · More detections</span>
                    <span>0.95 · Stricter</span>
                  </div>

                  <p>
                    Adjust the minimum confidence score used
                    by the YOLO model.
                  </p>

                </div>

                <button
                  className="primary-button run-button"
                  onClick={runInspection}
                  disabled={!selectedImage || isLoading}
                >

                  {isLoading ? (
                    <>
                      <LoaderCircle className="spin" size={19} />
                      Analyzing image...
                    </>
                  ) : (
                    <>
                      <Zap size={19} />
                      Run AI inspection
                      <ArrowUpRight size={17} />
                    </>
                  )}

                </button>

                {predictionError && (
                  <div className="error-message">
                    <AlertTriangle size={19} />
                    <span>{predictionError}</span>
                  </div>
                )}

              </div>

              {/* RESULTS PANEL */}

              <div className="panel results-workspace">

                <div className="panel-heading">
                  <div>
                    <span className="eyebrow">STEP 02</span>
                    <h3>Analysis results</h3>
                  </div>

                  <div className="results-indicator">
                    <span className="pulse-dot" />
                    AI OUTPUT
                  </div>
                </div>

                {!prediction ? (

                  <div className="results-placeholder">

                    <div className="scan-illustration">
                      <ScanLine size={55} />
                      <span className="scan-corner top-left" />
                      <span className="scan-corner top-right" />
                      <span className="scan-corner bottom-left" />
                      <span className="scan-corner bottom-right" />
                    </div>

                    <h3>Waiting for inspection</h3>

                    <p>
                      Your detection results and segmentation
                      visualization will appear here.
                    </p>

                    <div className="placeholder-steps">
                      <span><CircleDot size={14} /> Upload image</span>
                      <ChevronRight size={15} />
                      <span><CircleDot size={14} /> Run model</span>
                      <ChevronRight size={15} />
                      <span><CircleDot size={14} /> View results</span>
                    </div>

                  </div>

                ) : (

                  <div className="result-content">

                    <div className="result-summary">

                      <div>
                        <span className="eyebrow">
                          INSPECTION COMPLETED
                        </span>
                        <h3>Detection summary</h3>
                      </div>

                      <span className="completed-badge">
                        <CheckCircle2 size={14} />
                        Completed
                      </span>

                    </div>

                    <div className="result-stats">

                      <div className="result-stat">
                        <AlertTriangle size={19} />
                        <span>Detections</span>
                        <strong>{detectionCount}</strong>
                      </div>

                      <div className="result-stat">
                        <Gauge size={19} />
                        <span>Latency</span>
                        <strong>
                          {prediction.latency != null
                            ? `${prediction.latency} ms`
                            : "—"}
                        </strong>
                      </div>

                      <div className="result-stat">
                        <ImageIcon size={19} />
                        <span>Resolution</span>
                        <strong className="resolution-value">
                          {prediction.image_width &&
                          prediction.image_height
                            ? `${prediction.image_width} × ${prediction.image_height}`
                            : "—"}
                        </strong>
                      </div>

                    </div>

                    {/* VISUALIZATION */}

                    {(annotatedUrl || previewUrl) && (

                      <div className="visualization-section">

                        <div className="visual-header">
                          <h4>Visual inspection</h4>

                          <div className="view-tabs">

                            <button
                              type="button"
                              className={
                                visualMode === "annotated"
                                  ? "tab-button active"
                                  : "tab-button"
                              }
                              onClick={() =>
                                setVisualMode("annotated")
                              }
                              disabled={!annotatedUrl}
                            >
                              <Eye size={14} />
                              Annotated
                            </button>

                            <button
                              type="button"
                              className={
                                visualMode === "overlay"
                                  ? "tab-button active"
                                  : "tab-button"
                              }
                              onClick={() =>
                                setVisualMode("overlay")
                              }
                              disabled={!previewUrl}
                            >
                              <ScanLine size={14} />
                              Segmentation
                            </button>

                          </div>
                        </div>

                        <div className="visual-stage">

                          {visualMode === "annotated" &&
                          annotatedUrl ? (

                            <img
                              src={annotatedUrl}
                              alt="YOLO annotated result"
                            />

                          ) : (

                            <SegmentationOverlay
                              imageUrl={previewUrl}
                              polygons={polygons}
                              imageWidth={prediction.image_width}
                              imageHeight={prediction.image_height}
                            />

                          )}

                        </div>

                      </div>

                    )}

                    {/* DETECTION DETAILS */}

                    <div className="detections-section">

                      <div className="visual-header">
                        <h4>Detected objects</h4>
                        <span className="detection-count">
                          {detectionCount} FOUND
                        </span>
                      </div>

                      {prediction.detections?.length > 0 ? (

                        prediction.detections.map((item, index) => (

                          <div
                            className="detection-row"
                            key={index}
                          >

                            <div className="detection-number">
                              {String(index + 1).padStart(2, "0")}
                            </div>

                            <div className="detection-information">
                              <strong>
                                {item.class_name ||
                                  item.class ||
                                  "Defect"}
                              </strong>

                              <span>
                                {Array.isArray(item.box) &&
                                item.box.length === 4
                                  ? `Bounding box: ${item.box
                                      .map((v) =>
                                        Math.round(v)
                                      )
                                      .join(", ")}`
                                  : "Object detected"}
                              </span>
                            </div>

                            <div className="detection-confidence">
                              <strong>
                                {item.confidence != null
                                  ? `${(
                                      item.confidence * 100
                                    ).toFixed(1)}%`
                                  : "—"}
                              </strong>

                              <span>Confidence</span>
                            </div>

                          </div>

                        ))

                      ) : (

                        <div className="no-defects">
                          <CheckCircle2 size={24} />
                          <div>
                            <strong>No defects detected</strong>
                            <span>
                              The model did not identify any objects
                              above the selected threshold.
                            </span>
                          </div>
                        </div>

                      )}

                    </div>

                    <button
                      className="secondary-button full-button"
                      onClick={resetInspection}
                    >
                      <RefreshCw size={16} />
                      Start new inspection
                    </button>

                  </div>

                )}

              </div>

            </div>

          </section>

        )}

        {/* MONITORING PAGE */}

        {activePage === "Monitoring" && (
          <MonitoringPage apiBase={API_BASE} />
        )}

        {/* HISTORY PAGE */}

        {activePage === "History" && (

          <section className="page-content">

            <div className="welcome-section">

              <div>
                <span className="eyebrow">
                  <ClipboardList size={14} />
                  RECORD MANAGEMENT
                </span>

                <h2>
                  Inspection <span>History</span>
                </h2>

                <p>
                  Browse and review your previous AI inspections.
                </p>
              </div>

              <div className="history-total">
                <FileImage size={19} />
                <strong>{inspectionHistory.length}</strong>
                <span>Records</span>
              </div>

            </div>

            <div className="panel history-panel">

              <div className="panel-heading history-heading">

                <div>
                  <span className="eyebrow">INSPECTION RECORDS</span>
                  <h3>All inspections</h3>
                </div>

                <div className="history-search">
                  <Search size={17} />
                  <input
                    type="text"
                    placeholder="Search by filename..."
                    value={searchTerm}
                    onChange={(event) =>
                      setSearchTerm(event.target.value)
                    }
                  />
                </div>

              </div>

              {inspectionHistory.length === 0 ? (

                <div className="empty-state">
                  <div className="empty-icon">
                    <ClipboardList size={27} />
                  </div>

                  <strong>No inspection history</strong>

                  <p>
                    Completed inspections will be listed here.
                  </p>

                  <button
                    className="primary-button"
                    onClick={openInspection}
                  >
                    <ScanLine size={17} />
                    Start inspection
                  </button>
                </div>

              ) : filteredHistory.length === 0 ? (

                <div className="empty-state">
                  <Search size={28} />
                  <strong>No matching inspections</strong>
                  <p>Try another filename.</p>
                </div>

              ) : (

                <div className="history-table-wrapper">

                  <table className="history-table">

                    <thead>
                      <tr>
                        <th>IMAGE / FILE</th>
                        <th>DATE</th>
                        <th>DETECTIONS</th>
                        <th>LATENCY</th>
                        <th>STATUS</th>
                        <th>ACTION</th>
                      </tr>
                    </thead>

                    <tbody>

                      {filteredHistory.map((item) => (

                        <tr key={item.id}>

                          <td>
                            <div className="table-file">
                              <div className="file-icon">
                                <FileImage size={18} />
                              </div>

                              <strong>{item.filename}</strong>
                            </div>
                          </td>

                          <td>
                            <span className="table-date">
                              <Clock3 size={14} />
                              {item.date}
                            </span>
                          </td>

                          <td>
                            <span className="table-detection">
                              {item.detections}
                            </span>
                          </td>

                          <td>
                            {item.latency != null
                              ? `${item.latency} ms`
                              : "—"}
                          </td>

                          <td>
                            <span className="completed-badge">
                              <CheckCircle2 size={13} />
                              Completed
                            </span>
                          </td>

                          <td>
                            <button
                              className="table-action"
                              onClick={() =>
                                setSelectedHistory(item)
                              }
                              title="View details"
                            >
                              <Eye size={17} />
                            </button>
                          </td>

                        </tr>

                      ))}

                    </tbody>

                  </table>

                </div>

              )}

            </div>

            {/* HISTORY DETAILS */}

            {selectedHistory && (

              <div className="panel history-details">

                <div className="panel-heading">

                  <div>
                    <span className="eyebrow">
                      RECORD DETAILS
                    </span>
                    <h3>Inspection information</h3>
                  </div>

                  <button
                    className="icon-button"
                    onClick={() => setSelectedHistory(null)}
                  >
                    <X size={20} />
                  </button>

                </div>

                <div className="history-detail-grid">

                  <div>
                    <span>Filename</span>
                    <strong>{selectedHistory.filename}</strong>
                  </div>

                  <div>
                    <span>Date</span>
                    <strong>{selectedHistory.date}</strong>
                  </div>

                  <div>
                    <span>Detections</span>
                    <strong>{selectedHistory.detections}</strong>
                  </div>

                  <div>
                    <span>Inference latency</span>
                    <strong>
                      {selectedHistory.latency != null
                        ? `${selectedHistory.latency} ms`
                        : "—"}
                    </strong>
                  </div>

                </div>

                <h4 className="details-subtitle">
                  Detection breakdown
                </h4>

                {selectedHistory.details?.detections?.length > 0 ? (

                  selectedHistory.details.detections.map(
                    (det, index) => (

                      <div
                        className="detection-row"
                        key={index}
                      >

                        <div className="detection-number">
                          {String(index + 1).padStart(2, "0")}
                        </div>

                        <div className="detection-information">
                          <strong>
                            {det.class_name ||
                              det.class ||
                              "Defect"}
                          </strong>
                          <span>Detected object</span>
                        </div>

                        <div className="detection-confidence">
                          <strong>
                            {det.confidence != null
                              ? `${(
                                  det.confidence * 100
                                ).toFixed(1)}%`
                              : "—"}
                          </strong>
                          <span>Confidence</span>
                        </div>

                      </div>

                    )
                  )

                ) : (

                  <p className="muted-text">
                    No detection details available.
                  </p>

                )}

              </div>

            )}

          </section>

        )}

        {/* FOOTER */}

        <footer className="app-footer">
          <span>INSPECTAI © 2026</span>

          <span>
            <span className="footer-dot" />
            AI-POWERED INDUSTRIAL QUALITY INSPECTION
          </span>
        </footer>

      </main>

      {/* WEBCAM MODAL */}

      {showWebcam && (

        <div
          className="modal-backdrop"
          onClick={() => setShowWebcam(false)}
        >

          <div
            className="webcam-modal"
            onClick={(event) => event.stopPropagation()}
          >

            <WebcamCapture
              onCapture={handleWebcamCapture}
              onClose={() => setShowWebcam(false)}
            />

          </div>

        </div>

      )}

    </div>
  );
}

export default App;

