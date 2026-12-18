
import { useEffect, useRef, useState } from "react";
import { Camera, CameraOff, RefreshCw, X } from "lucide-react";

function WebcamCapture({ onCapture, onClose }) {
  const videoRef = useRef(null);
  const streamRef = useRef(null);

  const [isStarting, setIsStarting] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [cameraError, setCameraError] = useState("");

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }

    setIsStreaming(false);
  };

  const startCamera = async () => {
    setIsStarting(true);
    setCameraError("");

    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error(
          "Camera access is unavailable. Use localhost or HTTPS."
        );
      }

      stopCamera();

      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: "environment",
        },
        audio: false,
      });

      streamRef.current = stream;

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setIsStreaming(true);
    } catch (error) {
      setIsStreaming(false);
      setCameraError(
        error.name === "NotAllowedError"
          ? "Camera permission was denied. Please allow camera access."
          : error.name === "NotFoundError"
            ? "No camera was found on this device."
            : error.message || "Unable to access the camera."
      );
    } finally {
      setIsStarting(false);
    }
  };

  const captureImage = () => {
    const video = videoRef.current;

    if (!video || !video.videoWidth) {
      setCameraError("Camera is not ready yet.");
      return;
    }

    const canvas = document.createElement("canvas");

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const context = canvas.getContext("2d");

    if (!context) {
      setCameraError("Unable to capture the image.");
      return;
    }

    context.drawImage(video, 0, 0);

    canvas.toBlob((blob) => {
      if (!blob) {
        setCameraError("Image conversion failed.");
        return;
      }

      const file = new File(
        [blob],
        `inspection-${Date.now()}.jpg`,
        { type: "image/jpeg" }
      );

      stopCamera();
      onCapture(file);
    }, "image/jpeg", 0.92);
  };

  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, []);

  return (
    <div className="webcam-container">

      <div className="webcam-header">
        <div>
          <Camera size={19} />
          <span>LIVE CAMERA</span>
        </div>

        <button onClick={onClose} aria-label="Close camera">
          <X size={18} />
        </button>
      </div>

      <video
        ref={videoRef}
        className="webcam-video"
        autoPlay
        muted
        playsInline
      />

      {cameraError && (
        <div className="webcam-error">
          {cameraError}
        </div>
      )}

      <div className="webcam-actions">

        <button
          className="secondary-button"
          onClick={startCamera}
          disabled={isStarting}
        >
          <RefreshCw size={16} />
          {isStarting ? "Starting..." : "Start camera"}
        </button>

        <button
          className="primary-button"
          onClick={captureImage}
          disabled={!isStreaming}
        >
          <Camera size={17} />
          Capture image
        </button>

        <button
          className="camera-stop-button"
          onClick={stopCamera}
          disabled={!isStreaming}
        >
          <CameraOff size={17} />
          Stop
        </button>

      </div>
    </div>
  );
}

export default WebcamCapture;
