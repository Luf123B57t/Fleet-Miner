import pytest

from fleet_miner.data.annotations.yolo_txt import (
    YOLO_DETECTION_TXT_V1,
    YoloDetectionSyntaxError,
    parse_yolo_detection_rows,
)


def test_format_identifier_is_frozen() -> None:
    assert YOLO_DETECTION_TXT_V1 == "YOLO_DETECTION_TXT_V1"


@pytest.mark.parametrize("text", ["", " \t\n \n"])
def test_empty_or_whitespace_only_text_has_no_rows(text: str) -> None:
    assert parse_yolo_detection_rows(text) == ()


def test_parses_one_valid_row() -> None:
    rows = parse_yolo_detection_rows("2 0.5 0.25 0.0 1.0\n")

    assert rows[0].class_id == 2
    assert (rows[0].x_center, rows[0].y_center, rows[0].width, rows[0].height) == (0.5, 0.25, 0.0, 1.0)


def test_parses_multiple_and_duplicate_valid_rows_without_deduplication() -> None:
    text = "0 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.2 0.2\n1 0 1 1 0\n"

    rows = parse_yolo_detection_rows(text)

    assert [row.class_id for row in rows] == [0, 0, 1]
    assert rows[0] == rows[1]


@pytest.mark.parametrize(
    ("text", "line_number"),
    [
        ("0 0.5 0.5 0.2\n", 1),
        ("class 0.5 0.5 0.2 0.2\n", 1),
        ("-1 0.5 0.5 0.2 0.2\n", 1),
        ("0 invalid 0.5 0.2 0.2\n", 1),
        ("0 nan 0.5 0.2 0.2\n", 1),
        ("0 +inf 0.5 0.2 0.2\n", 1),
        ("0 -inf 0.5 0.2 0.2\n", 1),
        ("0 1.1 0.5 0.2 0.2\n", 1),
        ("0 0.5 -0.1 0.2 0.2\n", 1),
        ("# comment\n", 1),
    ],
)
def test_rejects_the_existing_invalid_nonblank_row_forms(text: str, line_number: int) -> None:
    with pytest.raises(YoloDetectionSyntaxError) as raised:
        parse_yolo_detection_rows(text)

    assert raised.value.line_number == line_number


def test_accepts_trailing_whitespace_and_blank_lines_between_rows() -> None:
    rows = parse_yolo_detection_rows("\n0 0.5 0.5 0.2 0.2  \t\n\t\n1 1 0 0 0\n")

    assert [row.class_id for row in rows] == [0, 1]
