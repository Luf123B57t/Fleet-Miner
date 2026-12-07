"""Pure grammar for the existing YOLO Detection TXT annotation format."""

from __future__ import annotations

from dataclasses import dataclass

YOLO_DETECTION_TXT_V1 = "YOLO_DETECTION_TXT_V1"


@dataclass(frozen=True, slots=True)
class YoloDetectionRow:
    """One normalized YOLO Detection TXT row without filesystem context."""

    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float


class YoloDetectionSyntaxError(ValueError):
    """Raised when a nonblank YOLO row does not meet the frozen grammar."""

    def __init__(self, line_number: int) -> None:
        super().__init__(f"invalid YOLO row at line {line_number}")
        self.line_number = line_number


def parse_yolo_detection_rows(text: str) -> tuple[YoloDetectionRow, ...]:
    """Parse the legacy YOLO TXT row grammar without I/O or image validation."""

    rows: list[YoloDetectionRow] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise YoloDetectionSyntaxError(line_number)
        try:
            class_id = int(fields[0])
            x_center, y_center, width, height = (float(value) for value in fields[1:])
        except ValueError as error:
            raise YoloDetectionSyntaxError(line_number) from error
        if class_id < 0 or not all(0 <= value <= 1 for value in (x_center, y_center, width, height)):
            raise YoloDetectionSyntaxError(line_number)
        rows.append(YoloDetectionRow(class_id, x_center, y_center, width, height))
    return tuple(rows)
