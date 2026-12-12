
import SegmentationOverlay from "./components/SegmentationOverlay";
import { useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  ClipboardList,
  FileImage,
  Gauge,
  LayoutDashboard,
  LoaderCircle,
  ScanLine,
  Settings,
  ShieldCheck,
  Upload,
  X,
  Zap,
} from "lucide-react";

import "./App.css";

function App() {
  const [activePage, setActivePage] = useState("Dashboard");
  const [selectedImage, setSelectedImage] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [annotatedUrl, setAnnotatedUrl] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef(null);

  const [prediction, setPrediction] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [predictionError, setPredictionError] = useState(null);
  const [totalInspections, setTotalInspections] = useState(0);

  // Create and clean up the image preview URL
  useEffect(() => {
    if (!selectedImage) {
      setPreviewUrl(null);
      return;
    }

    const url = URL.createObjectURL(selectedImage);
    setPreviewUrl(url);

    return () => URL.revokeObjectURL(url);
  }, [selectedImage]);

  // Clean up the annotated image URL
  useEffect(() => {
    return () => {
      if (annotatedUrl) {
        URL.revokeObjectURL(annotatedUrl);
      }
    };
  }, [annotatedUrl]);

  // Validate and select an image
  const handleFile = (file) => {
    if (!file) return;

    if (!file.type.startsWith("image/")) {
      alert("Please select a valid image.");
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      alert("Image size must be less than 10 MB.");
      return;
    }

    setSelectedImage(file);
    setPrediction(null);
    setPredictionError(null);
    setAnnotatedUrl(null);
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setIsDragging(false);

    const file = event.dataTransfer.files[0];
    handleFile(file);
  };

  const navigation = [
    { name: "Dashboard", icon: LayoutDashboard },
    { name: "Inspection", icon: ScanLine },
    { name: "History", icon: ClipboardList },
  ];

  // Run a real inspection using the FastAPI backend
  const handleInspection = async () => {
    if (!selectedImage || isLoading) return;

    setIsLoading(true);
    setPredictionError(null);
    setPrediction(null);
    setAnnotatedUrl(null);

    try {
      const startTime = performance.now();

      // 1. Request structured prediction data (JSON)
      const predictionForm = new FormData();
      predictionForm.append("file", selectedImage);

      const predictionResponse = await fetch(
        "/api/predict?confidence=0.05",
        {
          method: "POST",
          body: predictionForm,
        }
      );

      if (!predictionResponse.ok) {
        const errorText = await predictionResponse.text();

        throw new Error(
          `Prediction API error (${predictionResponse.status}): ${errorText}`
        );
      }

      const predictionData = await predictionResponse.json();

      // 2. Request the annotated image
      const visualForm = new FormData();
      visualForm.append("file", selectedImage);

      const visualResponse = await fetch(
        "/api/predict/visual?confidence=0.05",
        {
          method: "POST",
          body: visualForm,
        }
      );

      if (!visualResponse.ok) {
        const errorText = await visualResponse.text();

        throw new Error(
          `Visual API error (${visualResponse.status}): ${errorText}`
        );
      }

      const imageBlob = await visualResponse.blob();
      const imageObjectUrl = URL.createObjectURL(imageBlob);

      const processingTime = Math.round(
        performance.now() - startTime
      );

      setPrediction({
        ...predictionData,
        latency: processingTime,
      });

      setAnnotatedUrl(imageObjectUrl);

      setTotalInspections((previous) => previous + 1);

    } catch (error) {
      setPredictionError(
        error.message || "An unexpected error occurred."
      );

    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="app-layout">

      {/* SIDEBAR */}
      <aside className="sidebar">

        <div className="brand">
          <div className="brand-icon">
            <ScanLine size={25} />
          </div>

          <div>
            <h2>Inspect<span>AI</span></h2>
            <p>INDUSTRIAL INTELLIGENCE</p>
          </div>
        </div>

        <div className="sidebar-section">
          <p className="section-label">WORKSPACE</p>

          <nav>
            {navigation.map(({ name, icon: Icon }) => (
              <button
                key={name}
                className={`nav-item ${
                  activePage === name ? "active" : ""
                }`}
                onClick={() => setActivePage(name)}
              >
                <Icon size={19} />
                <span>{name}</span>

                {activePage === name && (
                  <div className="active-indicator" />
                )}
              </button>
            ))}
          </nav>
        </div>

        <div className="sidebar-bottom">
          <button className="nav-item">
            <Settings size={19} />
            <span>Settings</span>
          </button>

          <div className="system-status">
            <div className="status-indicator" />
            <div>
              <p>System status</p>
              <span>Ready for inspection</span>
            </div>
          </div>
        </div>

      </aside>

      {/* MAIN CONTENT */}
      <main className="main-content">

        {/* HEADER */}
        <header className="topbar">
          <div>
            <p className="breadcrumb">
              WORKSPACE / {activePage.toUpperCase()}
            </p>
            <h1>{activePage}</h1>
          </div>

          <div className="topbar-right">
            <div className="model-status">
              <div className="status-indicator" />
              <span>AI ENGINE READY</span>
            </div>

            <div className="user-avatar">S</div>
          </div>
        </header>

        {/* DASHBOARD */}
        <div className="dashboard-content">

          <section className="welcome-section">
            <div>
              <p className="eyebrow">
                INTELLIGENT QUALITY CONTROL
              </p>

              <h2>Visual Inspection Workspace</h2>

              <p className="welcome-description">
                Analyze industrial surfaces and identify defects
                using AI-powered visual inspection.
              </p>
            </div>

            <div className="inspection-badge">
              <Zap size={16} />
              <span>AI POWERED INSPECTION</span>
            </div>
          </section>

          {/* STATISTICS */}
          <section className="stats-grid">

            <StatCard
              icon={Activity}
              label="Total Inspections"
              value={totalInspections}
              description="Completed inspections"
            />

            <StatCard
              icon={AlertTriangle}
              label="Defects Detected"
              value={prediction?.number_of_detections ?? 0}
              description="Detected anomalies"
            />

            <StatCard
              icon={Gauge}
              label="Model Confidence"
              value={
                prediction
                  ? prediction.detections.length > 0
                    ? `${(
                        Math.max(
                          ...prediction.detections.map(
                            (detection) => detection.confidence
                          )
                        ) * 100
                      ).toFixed(0)}%`
                    : "N/A"
                  : "--"
              }
              description="Prediction confidence"
            />

            <StatCard
              icon={ShieldCheck}
              label="System Status"
              value="Ready"
              description="Awaiting inspection"
            />

          </section>

          {/* INSPECTION WORKSPACE */}
          <section className="workspace-grid">

            <div className="panel upload-panel">

              <div className="panel-header">
                <div>
                  <h3>Image Inspection</h3>
                  <p>
                    Upload an image to start analyzing defects.
                  </p>
                </div>

                <FileImage size={21} className="panel-icon" />
              </div>

              <div
                className={`upload-zone ${
                  isDragging ? "dragging" : ""
                } ${previewUrl ? "has-image" : ""}`}
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDragging(true);
                }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={handleDrop}
                onClick={() => {
                  if (!previewUrl) {
                    fileInputRef.current?.click();
                  }
                }}
              >

                {previewUrl ? (
                  <div className="image-preview">
                    <img
                      src={previewUrl}
                      alt="Inspection preview"
                    />

                    <div className="image-overlay">
                      <span>IMAGE READY FOR INSPECTION</span>
                    </div>
                  </div>
                ) : (
                  <>
                    <div className="upload-icon">
                      <Upload size={28} />
                    </div>

                    <h4>Drop your image here</h4>

                    <p>
                      or <span>browse files</span> from your computer
                    </p>

                    <div className="file-info">
                      PNG · JPG · WEBP · MAX 10 MB
                    </div>
                  </>
                )}

                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/png,image/jpeg,image/webp"
                  hidden
                  onChange={(e) => handleFile(e.target.files[0])}
                />

              </div>

              {selectedImage && (
                <div className="selected-file">
                  <div className="file-details">
                    <FileImage size={19} />

                    <div>
                      <strong>{selectedImage.name}</strong>
                      <span>
                        {(
                          selectedImage.size / (1024 * 1024)
                        ).toFixed(2)} MB
                      </span>
                    </div>
                  </div>

                  <button
                    className="remove-image"
                    onClick={() => {
                      setSelectedImage(null);
                      setPrediction(null);
                      setPredictionError(null);
                      setAnnotatedUrl(null);

                      if (fileInputRef.current) {
                        fileInputRef.current.value = "";
                      }
                    }}
                    aria-label="Remove image"
                  >
                    <X size={18} />
                  </button>
                </div>
              )}

              <div className="upload-actions">
                <button
                  className="primary-button"
                  disabled={!selectedImage || isLoading}
                  onClick={handleInspection}
                >
                  {isLoading ? (
                    <>
                      <LoaderCircle
                        className="spinning"
                        size={18}
                      />
                      Analyzing image...
                    </>
                  ) : (
                    <>
                      <ScanLine size={18} />
                      Start Inspection
                    </>
                  )}
                </button>

                <button
                  className="secondary-button"
                  onClick={() => fileInputRef.current?.click()}
                >
                  <Upload size={17} />
                  Browse
                </button>
              </div>

            </div>

            {/* RESULTS PANEL */}
            <div className="panel results-panel">

              <div className="panel-header">
                <div>
                  <h3>Inspection Results</h3>
                  <p>
                    Defect detection and segmentation output.
                  </p>
                </div>

                <Activity size={21} className="panel-icon" />
              </div>

              {isLoading ? (
                <div className="empty-results">
                  <LoaderCircle
                    className="spinning"
                    size={42}
                  />

                  <h4>Analyzing image...</h4>

                  <p>
                    Running YOLO11 defect detection and segmentation.
                  </p>
                </div>

              ) : predictionError ? (
                <div className="empty-results">
                  <AlertTriangle size={42} color="#ef4444" />

                  <h4>Inspection failed</h4>

                  <p>{predictionError}</p>
                </div>

              ) : prediction ? (
                <div className="prediction-results">

                  <div className="prediction-status">
                    <CheckCircle2 size={17} />
                    REAL YOLO11 PREDICTION
                  </div>

                  <SegmentationOverlay
                    imageUrl={annotatedUrl || previewUrl}
                    polygons={[]}
                    imageWidth={prediction.image_width}
                    imageHeight={prediction.image_height}
                  />

                  <div className="prediction-details">

                    <div className="prediction-class">
                      <span>DETECTED DEFECT</span>

                      <h3>
                        {prediction.number_of_detections > 0
                          ? [
                              ...new Set(
                                prediction.detections.map(
                                  (detection) => detection.class_name
                                )
                              ),
                            ].join(", ")
                          : "No defect detected"}
                      </h3>
                    </div>

                    <div className="confidence-value">
                      <span>CONFIDENCE</span>

                      <h3>
                        {prediction.detections.length > 0
                          ? `${(
                              Math.max(
                                ...prediction.detections.map(
                                  (detection) => detection.confidence
                                )
                              ) * 100
                            ).toFixed(0)}%`
                          : "N/A"}
                      </h3>
                    </div>

                  </div>

                  <div className="prediction-meta">
                    <span>Processing time</span>
                    <strong>{prediction.latency} ms</strong>
                  </div>

                </div>

              ) : (
                <div className="empty-results">

                  <div className="results-illustration">
                    <ScanLine size={42} />
                  </div>

                  <h4>No inspection available</h4>

                  <p>
                    Upload an industrial image and start an inspection.
                    Results will appear here.
                  </p>

                  <div className="results-features">
                    <div>
                      <CheckCircle2 size={16} />
                      Defect classification
                    </div>

                    <div>
                      <CheckCircle2 size={16} />
                      Confidence score
                    </div>

                    <div>
                      <CheckCircle2 size={16} />
                      Segmentation mask
                    </div>
                  </div>

                </div>
              )}

            </div>

          </section>

          <footer className="dashboard-footer">
            <span>INSPECTAI · VISUAL QUALITY CONTROL</span>
            <span>LIVE YOLO11 MODEL · FASTAPI BACKEND</span>
          </footer>

        </div>
      </main>
    </div>
  );
}

// Reusable statistics component
function StatCard({ icon: Icon, label, value, description }) {
  return (
    <div className="stat-card">
      <div className="stat-card-top">
        <span>{label}</span>
        <Icon size={19} />
      </div>

      <h3>{value}</h3>
      <p>{description}</p>
    </div>
  );
}

export default App;
