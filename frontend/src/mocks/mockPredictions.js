
const mockDefects = [
  {
    className: "surface_scratch",
    label: "Surface Scratch",
    confidence: 0.94,
    severity: "medium",
  },
  {
    className: "surface_crack",
    label: "Surface Crack",
    confidence: 0.97,
    severity: "high",
  },
  {
    className: "surface_stain",
    label: "Surface Stain",
    confidence: 0.89,
    severity: "low",
  },
];

export const mockPrediction = async (image) => {
  if (!image) {
    throw new Error("No image provided.");
  }

  // Simulate backend processing time
  await new Promise((resolve) => setTimeout(resolve, 1500));

  const defect =
    mockDefects[Math.floor(Math.random() * mockDefects.length)];

  // Simulation rule: medium and high severity = FAIL
  const inspectionStatus =
    defect.severity === "low" ? "pass" : "fail";

  return {
    success: true,
    mode: "simulation",

    imageName: image.name,

    // Existing prediction structure
    prediction: {
      className: defect.className,
      label: defect.label,
      confidence: defect.confidence,
      severity: defect.severity,
    },

    // New inspection information
    inspection: {
      status: inspectionStatus,
      defectCount: 1,
      message:
        inspectionStatus === "pass"
          ? "Product passed the simulated inspection."
          : "Defect detected. Product failed the simulated inspection.",
    },

    // List of detected defects
    defects: [
      {
        className: defect.className,
        label: defect.label,
        confidence: defect.confidence,
        severity: defect.severity,
      },
    ],

    segmentation: {
      detected: true,

      // Simulated area percentage
      areaPercentage: 8.4,

      // Normalized polygon coordinates (0 to 1)
      polygons: [
        [
          { x: 0.30, y: 0.35 },
          { x: 0.55, y: 0.30 },
          { x: 0.68, y: 0.48 },
          { x: 0.52, y: 0.65 },
          { x: 0.34, y: 0.58 },
        ],
      ],
    },

    latency: 1500,
    timestamp: new Date().toISOString(),
  };
};
