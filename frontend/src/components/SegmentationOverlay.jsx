
function SegmentationOverlay({
  imageUrl,
  polygons,
  imageWidth,
  imageHeight,
}) {
  const validPolygons = (polygons || []).filter(
    (polygon) => Array.isArray(polygon) && polygon.length >= 3
  );

  return (
    <div className="segmentation-stage">
      <img
        src={imageUrl}
        alt="Inspected industrial surface"
        className="segmentation-image"
      />

      <svg
        className="segmentation-svg"
        viewBox={`0 0 ${imageWidth} ${imageHeight}`}
        preserveAspectRatio="none"
      >
        {validPolygons.map((polygon, index) => (
          <polygon
            key={index}
            points={polygon
              .map(([x, y]) => `${x},${y}`)
              .join(" ")}
            fill="rgba(239, 68, 68, 0.30)"
            stroke="#ef4444"
            strokeWidth="3"
            vectorEffect="non-scaling-stroke"
          />
        ))}
      </svg>
    </div>
  );
}

export default SegmentationOverlay;
