
function SegmentationOverlay({ imageUrl, polygons }) {
  return (
    <div className="segmentation-stage">
      <img
        src={imageUrl}
        alt="Inspected industrial surface"
        className="segmentation-image"
      />

      <svg
        className="segmentation-svg"
        viewBox="0 0 1000 1000"
        preserveAspectRatio="none"
      >
        {polygons.map((polygon, index) => {
          const points = polygon
            .map((point) => `${point.x * 1000},${point.y * 1000}`)
            .join(" ");

          return (
            <polygon
              key={index}
              points={points}
              fill="rgba(239, 68, 68, 0.30)"
              stroke="#ef4444"
              strokeWidth="5"
              vectorEffect="non-scaling-stroke"
            />
          );
        })}
      </svg>
    </div>
  );
}

export default SegmentationOverlay;
