
import SegmentationOverlay from "./components/SegmentationOverlay";
import WebcamCapture from "./components/WebcamCapture";
import { useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Camera,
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