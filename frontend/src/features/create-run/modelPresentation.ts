export function formatModelRiskMethod(value: string | null | undefined): string {
  switch (value) {
    case "lius": return "LIUS";
    case "tta_relative_disagreement": return "TTA Relative Disagreement";
    case "tta_detection_disagreement": return "TTA Detection Disagreement";
    case "pixel_entropy_gmm_all": return "Pixel Entropy + GMM-All";
    default:
      return value ? value.split("_").map((part) => part ? part[0].toUpperCase() + part.slice(1) : part).join(" ") : "—";
  }
}
