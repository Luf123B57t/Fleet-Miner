#!/usr/bin/env python3
"""Export genuine nuScenes camera Ground Truth as YOLO detection labels.

The source is the nuScenes metadata already stored locally; this tool never
uses model predictions or synthesizes boxes.  It projects each annotated 3D
box into one camera image using that sample's ego pose and calibrated camera.
Only categories with an unambiguous COCO/YOLO11 class equivalent are emitted.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


# COCO class ids used by the local YOLO11 checkpoint.  Categories without an
# equivalent (for example barrier/trailer) are intentionally skipped rather
# than assigned an invented class.
NUSCENES_TO_COCO = {
    "human.pedestrian.adult": 0,
    "human.pedestrian.child": 0,
    "human.pedestrian.construction_worker": 0,
    "human.pedestrian.personal_mobility": 0,
    "human.pedestrian.police_officer": 0,
    "human.pedestrian.stroller": 0,
    "human.pedestrian.wheelchair": 0,
    "vehicle.bicycle": 1,
    "vehicle.car": 2,
    "vehicle.motorcycle": 3,
    "vehicle.bus.bendy": 5,
    "vehicle.bus.rigid": 5,
    "vehicle.truck": 7,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True, help="nuScenes root containing v1.0-mini/ and samples/")
    parser.add_argument("--version", default="v1.0-mini", help="metadata directory below dataset root")
    parser.add_argument("--camera-channel", default="CAM_FRONT", help="camera channel, normally CAM_FRONT")
    parser.add_argument("--output-dir", type=Path, default=None, help="labels root; default is <dataset-root>/labels")
    parser.add_argument("--overwrite", action="store_true", help="replace existing generated label files")
    args = parser.parse_args()

    root = args.dataset_root.expanduser().resolve()
    metadata = root / args.version
    output = (args.output_dir or root / "labels").expanduser().resolve()
    if not root.is_dir() or not metadata.is_dir():
        raise SystemExit(f"nuScenes root/version is unavailable: {root} / {metadata}")

    tables = {name: _load(metadata / f"{name}.json") for name in (
        "sample_data", "sample_annotation", "calibrated_sensor", "ego_pose", "instance", "category",
    )}
    category_name = {row["token"]: row["name"] for row in tables["category"]}
    instance_category = {
        row["token"]: category_name.get(row["category_token"], "") for row in tables["instance"]
    }
    annotations_by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for annotation in tables["sample_annotation"]:
        annotations_by_sample[annotation["sample_token"]].append(annotation)
    calibrated = {row["token"]: row for row in tables["calibrated_sensor"]}
    ego_poses = {row["token"]: row for row in tables["ego_pose"]}

    written = skipped_existing = skipped_boxes = 0
    for sample_data in tables["sample_data"]:
        filename = str(sample_data["filename"])
        if not sample_data["is_key_frame"] or f"/CAM_{args.camera_channel.removeprefix('CAM_')}/" not in f"/{filename}":
            continue
        image_path = root / filename
        if not image_path.is_file():
            continue
        relative = Path(filename).with_suffix(".txt")
        label_path = output / relative
        if label_path.exists() and not args.overwrite:
            skipped_existing += 1
            continue
        camera = calibrated[sample_data["calibrated_sensor_token"]]
        intrinsic = camera.get("camera_intrinsic")
        if not isinstance(intrinsic, list) or len(intrinsic) != 3:
            continue
        pose = ego_poses[sample_data["ego_pose_token"]]
        rows: list[str] = []
        for annotation in annotations_by_sample.get(sample_data["sample_token"], []):
            class_id = NUSCENES_TO_COCO.get(instance_category.get(annotation["instance_token"], ""))
            if class_id is None:
                continue
            box = _project_box(annotation, ego_pose=pose, camera=camera, intrinsic=intrinsic,
                               image_width=int(sample_data["width"]), image_height=int(sample_data["height"]))
            if box is None:
                skipped_boxes += 1
                continue
            center_x, center_y, width, height = box
            rows.append(f"{class_id} {center_x:.8f} {center_y:.8f} {width:.8f} {height:.8f}")
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
        written += 1

    print(json.dumps({
        "dataset_root": str(root), "output_dir": str(output), "camera_channel": args.camera_channel,
        "label_files_written": written, "existing_files_skipped": skipped_existing,
        "boxes_skipped_outside_image": skipped_boxes, "class_mapping": NUSCENES_TO_COCO,
    }, indent=2, sort_keys=True))
    return 0


def _load(path: Path) -> list[dict[str, Any]]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"Cannot read nuScenes metadata {path}: {error}") from error
    if not isinstance(value, list):
        raise SystemExit(f"Expected a JSON list in {path}")
    return value


def _project_box(annotation: dict[str, Any], *, ego_pose: dict[str, Any], camera: dict[str, Any], intrinsic: list[Any],
                 image_width: int, image_height: int) -> tuple[float, float, float, float] | None:
    corners_global = _box_corners(annotation)
    corners_camera = [
        _inverse_transform(_inverse_transform(point, ego_pose), camera)
        for point in corners_global
    ]
    # Skipping boxes that cross the camera plane avoids invalid 2D rectangles;
    # their fully visible occurrences in adjacent keyframes remain available.
    if any(point[2] <= 1e-6 for point in corners_camera):
        return None
    projected = [_project(point, intrinsic) for point in corners_camera]
    xs = [point[0] for point in projected]
    ys = [point[1] for point in projected]
    x1, x2 = max(0.0, min(xs)), min(float(image_width), max(xs))
    y1, y2 = max(0.0, min(ys)), min(float(image_height), max(ys))
    if x2 <= x1 or y2 <= y1:
        return None
    return ((x1 + x2) / 2 / image_width, (y1 + y2) / 2 / image_height,
            (x2 - x1) / image_width, (y2 - y1) / image_height)


def _box_corners(annotation: dict[str, Any]) -> list[tuple[float, float, float]]:
    width, length, height = (float(value) for value in annotation["size"])
    local = [
        (x * width / 2, y * length / 2, z * height / 2)
        for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)
    ]
    translation = tuple(float(value) for value in annotation["translation"])
    return [_add(_rotate(tuple(annotation["rotation"]), point), translation) for point in local]


def _inverse_transform(point: tuple[float, float, float], transform: dict[str, Any]) -> tuple[float, float, float]:
    translation = tuple(float(value) for value in transform["translation"])
    return _rotate(_conjugate(tuple(transform["rotation"])), _subtract(point, translation))


def _project(point: tuple[float, float, float], intrinsic: list[Any]) -> tuple[float, float]:
    matrix = [[float(value) for value in row] for row in intrinsic]
    x, y, z = point
    return ((matrix[0][0] * x + matrix[0][1] * y + matrix[0][2] * z) / z,
            (matrix[1][0] * x + matrix[1][1] * y + matrix[1][2] * z) / z)


def _rotate(quaternion: tuple[float, ...], point: tuple[float, float, float]) -> tuple[float, float, float]:
    w, x, y, z = (float(value) for value in quaternion)
    px, py, pz = point
    # q * p * q^-1, expanded to avoid a third-party quaternion dependency.
    dot = x * px + y * py + z * pz
    cross = (y * pz - z * py, z * px - x * pz, x * py - y * px)
    return (
        2 * dot * x + (w * w - x * x - y * y - z * z) * px + 2 * w * cross[0],
        2 * dot * y + (w * w - x * x - y * y - z * z) * py + 2 * w * cross[1],
        2 * dot * z + (w * w - x * x - y * y - z * z) * pz + 2 * w * cross[2],
    )


def _conjugate(quaternion: tuple[float, ...]) -> tuple[float, float, float, float]:
    w, x, y, z = (float(value) for value in quaternion)
    return w, -x, -y, -z


def _add(left: tuple[float, float, float], right: tuple[float, float, float]) -> tuple[float, float, float]:
    return left[0] + right[0], left[1] + right[1], left[2] + right[2]


def _subtract(left: tuple[float, float, float], right: tuple[float, float, float]) -> tuple[float, float, float]:
    return left[0] - right[0], left[1] - right[1], left[2] - right[2]


if __name__ == "__main__":
    raise SystemExit(main())
