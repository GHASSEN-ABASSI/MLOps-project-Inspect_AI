
import { useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  Camera,
  CheckCircle2,
  ClipboardList,
  FileImage,
  Gauge,
  LayoutDashboard,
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
              value="--"
              description="Session statistics"
            />

            <StatCard
              icon={AlertTriangle}
              label="Defects Detected"
              value="--"
              description="Detected anomalies"
            />

            <StatCard
              icon={Gauge}
              label="Model Confidence"
              value="--"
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
                  if (!previewUrl) fileInputRef.current?.click();
                }}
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
                        {(selectedImage.size / (1024 * 1024)).toFixed(2)} MB
                      </span>
                    </div>
                  </div>

                  <button
                    className="remove-image"
                    onClick={() => {
                      setSelectedImage(null);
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
                  disabled={!selectedImage}
                  onClick={() => alert("Simulated prediction comes in the next step!")}
                >
                  <ScanLine size={18} />
                  Start Inspection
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
                  <p>Defect detection and segmentation output.</p>
                </div>

                <Activity size={21} className="panel-icon" />
              </div>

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

            </div>

          </section>

          <footer className="dashboard-footer">
            <span>INSPECTAI · VISUAL QUALITY CONTROL</span>
            <span>DEVELOPMENT MODE · MOCK PREDICTIONS PENDING</span>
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
