import SegmentationOverlay from "./components/SegmentationOverlay";
import { mockPrediction } from "./mocks/mockPredictions";
import { useEffect, useRef, useState } from "react";
import WebcamCapture from "./components/WebcamCapture";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  ClipboardList,
  FileImage,
  Gauge,
  Camera,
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
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef(null);
  const [prediction, setPrediction] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [predictionError, setPredictionError] = useState(null);
  const [totalInspections, setTotalInspections] = useState(0);
  const [inspectionHistory, setInspectionHistory] = useState([]);
  const [showWebcam, setShowWebcam] = useState(false);
  const [selectedHistory, setSelectedHistory] = useState(null);
  const [historyImageUrl, setHistoryImageUrl] = useState(null);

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


const openHistoryDetails = (item) => {
  // Release the previous image URL
  if (historyImageUrl) {
    URL.revokeObjectURL(historyImageUrl);
  }

  // Create a URL for the selected inspection image
  const imageUrl = item.imageFile
    ? URL.createObjectURL(item.imageFile)
    : null;

  setHistoryImageUrl(imageUrl);
  setSelectedHistory(item);
  };

  const closeHistoryDetails = () => {
    if (historyImageUrl) {
      URL.revokeObjectURL(historyImageUrl);
    }

    setHistoryImageUrl(null);
    setSelectedHistory(null);
  };


  const handleInspection = async () => {
      if (!selectedImage || isLoading) return;

      setIsLoading(true);
      setPredictionError(null);
      setPrediction(null);

      try {
        const result = await mockPrediction(selectedImage);

        setPrediction(result);

        
        const historyItem = {
          id: `INS-${Date.now()}`,

          // Original image
          imageName: selectedImage.name,
          imageFile: selectedImage,

          // Prediction information
          prediction: result.prediction,
          inspection: result.inspection,
          defects: result.defects,

          // Segmentation information
          segmentation: {
            detected: result.segmentation.detected,
            areaPercentage: result.segmentation.areaPercentage,
            polygons: result.segmentation.polygons,
          },

          // Performance information
          latency: result.latency,

          // Inspection date
          timestamp: result.timestamp,
        };

        setInspectionHistory((previous) => [
          historyItem,
          ...previous,
        ]);
        setTotalInspections((previous) => previous + 1);

      } catch (error) {
        setPredictionError(error.message);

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
            <p className="breadcrumb">WORKSPACE / {activePage.toUpperCase()}</p>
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


        {activePage === "History" ? (
          <section className="history-page">

            <div className="history-heading">
              <div>
                <p className="eyebrow">INSPECTION RECORDS</p>
                <h2>Inspection History</h2>
                <p>Review your previous defect detection results.</p>
              </div>

              <div className="history-count">
                <ClipboardList size={20} />
                {inspectionHistory.length} inspections
              </div>
            </div>

            {inspectionHistory.length === 0 ? (
              <div className="panel history-empty">
                <ClipboardList size={42} />
                <h3>No inspection history yet</h3>
                <p>
                  Completed inspections will appear here automatically.
                </p>

                <button
                  className="primary-button"
                  onClick={() => setActivePage("Dashboard")}
                >
                  Start an inspection
                </button>
              </div>
            ) : (
              <div className="panel history-panel">

                <div className="history-table-wrapper">
                  <table className="history-table">
                    <thead>
                      <tr>
                        <th>Inspection ID</th>
                        <th>Image</th>
                        <th>Detected defect</th>
                        <th>Decision</th>
                        <th>Confidence</th>
                        <th>Severity</th>
                        <th>Defect area</th>
                        <th>Processing</th>
                        <th>Date</th>
                        <th>Details</th>
                      </tr>
                    </thead>

                    <tbody>
                      {inspectionHistory.map((item) => (
                        <tr key={item.id}>
                          <td className="history-id">{item.id}</td>

                          <td>{item.imageName}</td>

                          <td>{item.prediction.label}</td>

                          <td>
                            <span className={`decision-badge ${item.inspection.status}`}>
                              {item.inspection.status.toUpperCase()}
                            </span>
                          </td>

                          <td className="history-confidence">
                            {(item.prediction.confidence * 100).toFixed(0)}%
                          </td>

                          <td>
                            <span className={`severity severity-${item.prediction.severity}`}>
                              {item.prediction.severity.toUpperCase()}
                            </span>
                          </td>

                          <td>{item.segmentation.areaPercentage}%</td>

                          <td>{item.latency} ms</td>

                          <td>{new Date(item.timestamp).toLocaleString()}</td>

                          <td>
                            <button
                              className="history-view-button"
                              onClick={() => openHistoryDetails(item)}
                            >
                              View Details
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

              </div>
            )}

            {/* INSPECTION DETAILS MODAL */}
            {selectedHistory && (
              <div className="history-modal-overlay">

                <div className="history-modal">

                  {/* Modal Header */}
                  <div className="history-modal-header">
                    <div>
                      <p className="eyebrow">INSPECTION DETAILS</p>
                      <h2>{selectedHistory.id}</h2>
                    </div>

                    <button
                      className="history-modal-close"
                      onClick={closeHistoryDetails}
                      aria-label="Close inspection details"
                    >
                      <X size={21} />
                    </button>
                  </div>

                  {/* Decision */}
                  <div
                    className={`inspection-decision ${
                      selectedHistory.inspection.status
                    }`}
                  >
                    {selectedHistory.inspection.status === "pass" ? (
                      <CheckCircle2 size={24} />
                    ) : (
                      <AlertTriangle size={24} />
                    )}

                    <div>
                      <span>INSPECTION DECISION</span>
                      <h3>
                        {selectedHistory.inspection.status.toUpperCase()}
                      </h3>
                      <p>{selectedHistory.inspection.message}</p>
                    </div>
                  </div>

                  {/* Original Image and Segmentation */}
                  <div className="history-modal-image-section">
                    <h3>Segmentation Results</h3>

                    {historyImageUrl ? (
                      <SegmentationOverlay
                        imageUrl={historyImageUrl}
                        polygons={
                          selectedHistory.segmentation.polygons || []
                        }
                      />
                    ) : (
                      <div className="history-image-unavailable">
                        <FileImage size={32} />
                        <p>Original image is unavailable.</p>
                      </div>
                    )}
                  </div>

                  {/* Defect Information */}
                  <div className="history-modal-section">
                    <h3>Defect Information</h3>

                    <div className="history-detail-grid">

                      <div className="history-detail-card">
                        <span>DEFECT CLASS</span>
                        <strong>
                          {selectedHistory.prediction.label}
                        </strong>
                      </div>

                      <div className="history-detail-card">
                        <span>CONFIDENCE</span>
                        <strong>
                          {(selectedHistory.prediction.confidence * 100).toFixed(0)}%
                        </strong>
                      </div>

                      <div className="history-detail-card">
                        <span>SEVERITY</span>
                        <strong>
                          {selectedHistory.prediction.severity.toUpperCase()}
                        </strong>
                      </div>

                      <div className="history-detail-card">
                        <span>DEFECT COUNT</span>
                        <strong>
                          {selectedHistory.inspection.defectCount}
                        </strong>
                      </div>

                      <div className="history-detail-card">
                        <span>DEFECT AREA</span>
                        <strong>
                          {selectedHistory.segmentation.areaPercentage}%
                        </strong>
                      </div>

                      <div className="history-detail-card">
                        <span>PROCESSING TIME</span>
                        <strong>{selectedHistory.latency} ms</strong>
                      </div>

                    </div>
                  </div>

                  {/* Image and Timestamp Information */}
                  <div className="history-modal-section">
                    <h3>Inspection Metadata</h3>

                    <div className="history-metadata">
                      <div>
                        <span>IMAGE NAME</span>
                        <strong>{selectedHistory.imageName}</strong>
                      </div>

                      <div>
                        <span>INSPECTION DATE</span>
                        <strong>
                          {new Date(
                            selectedHistory.timestamp
                          ).toLocaleString()}
                        </strong>
                      </div>

                      <div>
                        <span>INSPECTION ID</span>
                        <strong>{selectedHistory.id}</strong>
                      </div>
                    </div>
                  </div>

                  {/* Footer */}
                  <div className="history-modal-footer">
                    <button
                      className="secondary-button"
                      onClick={closeHistoryDetails}
                    >
                      Close Details
                    </button>
                  </div>

                </div>
              </div>
            )}

          </section>
          ) : (
          <>
                        {/* WELCOME SECTION */}
              <section className="welcome-section">
                <div>
                  <p className="eyebrow">INTELLIGENT QUALITY CONTROL</p>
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
                  value={prediction?.segmentation.detected ? 1 : 0}
                  description="Detected anomalies"
                />

                <StatCard
                  icon={Gauge}
                  label="Model Confidence"
                  value={
                    prediction
                      ? `${(prediction.prediction.confidence * 100).toFixed(0)}%`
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
                      <p>Upload an image to start analyzing defects.</p>
                    </div>

                    <FileImage size={21} className="panel-icon" />
                  </div>

                  
                {showWebcam ? (
                  <WebcamCapture
                    onCapture={(file) => {
                      handleFile(file);
                      setShowWebcam(false);
                    }}
                    onClose={() => setShowWebcam(false)}
                  />
                ) : (
                  <>
                    {/* IMAGE UPLOAD ZONE */}
                    <div
                      className={`upload-zone ${isDragging ? "dragging" : ""}`}
                      onDragOver={(event) => {
                        event.preventDefault();
                        setIsDragging(true);
                      }}
                      onDragLeave={(event) => {
                        event.preventDefault();
                        setIsDragging(false);
                      }}
                      onDrop={handleDrop}
                      onClick={() => fileInputRef.current?.click()}
                    >
                      {previewUrl ? (
                        <div className="image-preview">
                          <img src={previewUrl} alt="Inspection preview" />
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
                    </div>

                    {/* HIDDEN FILE INPUT */}
                    <input
                      ref={fileInputRef}
                      type="file"
                      accept="image/png,image/jpeg,image/webp"
                      hidden
                      onChange={(event) => {
                        handleFile(event.target.files[0]);
                        event.target.value = "";
                      }}
                    />

                    {/* SELECTED IMAGE */}
                    {selectedImage && (
                      <div className="selected-file">
                        <div className="file-details">
                          <FileImage size={19} />
                          <div>
                            <strong>{selectedImage.name}</strong>
                            <span>
                              {(selectedImage.size / (1024 * 1024)).toFixed(2)} MB
                            </span>
                          </div>
                        </div>

                        <button
                          className="remove-image"
                          onClick={() => {
                            setSelectedImage(null);
                            setPrediction(null);
                            setPredictionError(null);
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

                    {/* ACTION BUTTONS */}
                    <div className="upload-actions">
                      <button
                        className="primary-button"
                        disabled={!selectedImage || isLoading}
                        onClick={handleInspection}
                      >
                        {isLoading ? (
                          <>
                            <LoaderCircle className="spinning" size={18} />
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

                      <button
                        className="secondary-button"
                        onClick={() => setShowWebcam(true)}
                      >
                        <Camera size={17} />
                        Use Webcam
                      </button>
                    </div>
                  </>
                )}
                </div>
                {/* RESULTS PANEL */}
                <div className="panel results-panel">

                  <div className="panel-header">
                    <div>
                      <h3>Inspection Results</h3>
                      <p>Defect detection and segmentation output.</p>
                    </div>

                    <Activity size={21} className="panel-icon" />
                  </div>

                  {isLoading ? (
                    <div className="empty-results">
                      <LoaderCircle className="spinning" size={42} />
                      <h4>Analyzing image...</h4>
                      <p>Simulating AI defect detection and segmentation.</p>
                    </div>
                  ) : predictionError ? (
                    <div className="empty-results">
                      <AlertTriangle size={42} color="#ef4444" />
                      <h4>Inspection failed</h4>
                      <p>{predictionError}</p>
                    </div>
                  ) : prediction ? (

                    <div className="prediction-results">

                      {/* Simulation indicator */}
                      <div className="prediction-status">
                        <CheckCircle2 size={17} />
                        SIMULATED PREDICTION
                      </div>

                      {/* Inspection decision */}
                      <div className={`inspection-decision ${prediction.inspection.status}`}>
                        {prediction.inspection.status === "pass" ? (
                          <CheckCircle2 size={22} />
                        ) : (
                          <AlertTriangle size={22} />
                        )}

                        <div>
                          <span>INSPECTION DECISION</span>
                          <h3>{prediction.inspection.status.toUpperCase()}</h3>
                          <p>{prediction.inspection.message}</p>
                        </div>
                      </div>

                      {/* Segmentation visualization */}
                      <SegmentationOverlay
                        imageUrl={previewUrl}
                        polygons={prediction.segmentation.polygons}
                      />

                      {/* Defect information */}
                      <div className="prediction-details">

                        <div className="prediction-class">
                          <span>DETECTED DEFECT</span>
                          <h3>{prediction.prediction.label}</h3>
                        </div>

                        <div className="confidence-value">
                          <span>CONFIDENCE</span>
                          <h3>
                            {(prediction.prediction.confidence * 100).toFixed(0)}%
                          </h3>
                        </div>

                      </div>

                      {/* Severity */}
                      <div className={`severity severity-${prediction.prediction.severity}`}>
                        Severity: {prediction.prediction.severity.toUpperCase()}
                      </div>

                      {/* Inspection statistics */}
                      <div className="inspection-stats">

                        <div className="inspection-stat">
                          <span>DEFECT COUNT</span>
                          <h3>{prediction.inspection.defectCount}</h3>
                        </div>

                        <div className="inspection-stat">
                          <span>DEFECT AREA</span>
                          <h3>{prediction.segmentation.areaPercentage}%</h3>
                        </div>

                        <div className="inspection-stat">
                          <span>PROCESSING TIME</span>
                          <h3>{prediction.latency} ms</h3>
                        </div>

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
                        <div><CheckCircle2 size={16} /> Defect classification</div>
                        <div><CheckCircle2 size={16} /> Confidence score</div>
                        <div><CheckCircle2 size={16} /> Segmentation mask</div>
                      </div>

                    </div>
                  )}

                </div>

              </section>

              <footer className="dashboard-footer">
                <span>INSPECTAI · VISUAL QUALITY CONTROL</span>
                <span>DEVELOPMENT MODE · MOCK PREDICTIONS PENDING</span>
              </footer>
              </>
            )}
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
