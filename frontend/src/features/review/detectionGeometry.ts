export interface ImageRectangle { left: number; top: number; width: number; height: number; }
export interface DetectionGeometry { left: number; top: number; width: number; height: number; }

export function xyxyPixelGeometry(
  bbox: readonly number[], naturalWidth: number, naturalHeight: number, image: ImageRectangle, stage: ImageRectangle,
): DetectionGeometry | null {
  if (bbox.length !== 4 || !bbox.every(Number.isFinite) || naturalWidth <= 0 || naturalHeight <= 0 || image.width <= 0 || image.height <= 0) return null;
  const [x1, y1, x2, y2] = bbox;
  if (x2 < x1 || y2 < y1) return null;
  return {
    left: image.left - stage.left + x1 * image.width / naturalWidth,
    top: image.top - stage.top + y1 * image.height / naturalHeight,
    width: (x2 - x1) * image.width / naturalWidth,
    height: (y2 - y1) * image.height / naturalHeight,
  };
}
