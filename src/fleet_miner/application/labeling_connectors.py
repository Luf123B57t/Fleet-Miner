"""Provider-neutral labeling connector contracts and HTTP adapters."""

from __future__ import annotations

import base64
import io
import json
import time
import zipfile
from dataclasses import dataclass, field
from typing import Any, Protocol
from xml.etree import ElementTree

import httpx


@dataclass(frozen=True, slots=True)
class ConnectionSnapshot:
    provider: str
    reachable: bool
    message: str | None = None


@dataclass(frozen=True, slots=True)
class ProjectSnapshot:
    project_id: str
    name: str
    capabilities: tuple[str, ...] = ()
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True, slots=True)
class CapabilitySnapshot:
    task: str
    supported: bool
    reason: str | None = None
    code: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class AssetPayload:
    frame_id: str
    filename: str
    content: bytes
    media_type: str


@dataclass(frozen=True, slots=True)
class ExternalJobSpec:
    job_id: str
    batch_id: str
    provider: str
    project_id: str
    task: str
    correlation_id: str


@dataclass(frozen=True, slots=True)
class ProviderJobResult:
    external_job_id: str
    state: str = "ACTIVE"
    external_url: str | None = None
    mappings: dict[str, str] = field(default_factory=dict)
    rejected_frames: tuple[str, ...] = ()
    raw_status: str | None = None


@dataclass(frozen=True, slots=True)
class ProviderStatusSnapshot:
    state: str
    raw_status: str | None = None


@dataclass(frozen=True, slots=True)
class ProviderAnnotation:
    external_item_id: str
    annotation_id: str
    version: str | None
    payload: dict[str, Any]
    fingerprint: str
    updated_at: str | None = None


class LabelingConnector(Protocol):
    provider: str

    def test_connection(self) -> ConnectionSnapshot: ...
    def list_projects(self) -> tuple[ProjectSnapshot, ...]: ...
    def validate_project(self, project_id: str) -> ProjectSnapshot: ...
    def capabilities(self, project_id: str) -> tuple[CapabilitySnapshot, ...]: ...
    def create_or_reconcile_job(self, spec: ExternalJobSpec, assets: tuple[AssetPayload, ...]) -> ProviderJobResult: ...
    def refresh_job(self, external_identity: dict[str, Any]) -> ProviderStatusSnapshot: ...
    def fetch_annotations(
        self, external_identity: dict[str, Any], item_ids: tuple[str, ...]
    ) -> tuple[ProviderAnnotation, ...]: ...


class HttpLabelingConnector:
    provider = ""

    def __init__(self, url: str, token: str, *, verify_tls: bool = True, timeout: float = 120.0, auth_scheme: str = "Token") -> None:
        if not url or not token:
            raise ValueError(f"{self.provider} labeling integration is not configured")
        self.url = url.rstrip("/")
        self._token = token
        self._auth_scheme = auth_scheme
        self._headers = {"Authorization": f"{auth_scheme} {token}"}
        httpx_timeout = httpx.Timeout(connect=30.0, read=timeout, write=timeout, pool=30.0)
        self._client = httpx.Client(base_url=self.url, headers=self._headers, verify=verify_tls, timeout=httpx_timeout, follow_redirects=True)

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        response = self._client.request(method, path, **kwargs)
        response.raise_for_status()
        return response

    def test_connection(self) -> ConnectionSnapshot:
        try:
            self._request("GET", self._projects_path())
            return ConnectionSnapshot(self.provider, True)
        except Exception:
            return ConnectionSnapshot(self.provider, False, "provider is unreachable")

    def list_projects(self) -> tuple[ProjectSnapshot, ...]:
        payload = self._request("GET", self._projects_path()).json()
        values = payload.get("results", payload) if isinstance(payload, dict) else payload
        if not isinstance(values, list):
            return ()
        return tuple(self._project(item) for item in values if isinstance(item, dict) and item.get("id") is not None)

    def validate_project(self, project_id: str) -> ProjectSnapshot:
        for path in (f"{self._projects_path()}/{project_id}", f"{self._projects_path()}/{project_id}/"):
            try:
                detail = self._request("GET", path).json()
                if isinstance(detail, dict) and detail.get("id") is not None:
                    return self._project(detail)
            except Exception:
                pass
        for project in self.list_projects():
            if project.project_id == project_id:
                return project
        raise ValueError("provider project is unavailable")

    def capabilities(self, project_id: str) -> tuple[CapabilitySnapshot, ...]:
        try:
            self.validate_project(project_id)
        except Exception as error:
            return (
                CapabilitySnapshot("detection", False, str(error)),
                CapabilitySnapshot("segmentation", False, str(error)),
                CapabilitySnapshot("depth", False, _depth_reason()),
            )
        return (
            CapabilitySnapshot("detection", True, None),
            CapabilitySnapshot("segmentation", True, None),
            CapabilitySnapshot("depth", False, _depth_reason()),
        )

    def _project(self, item: dict[str, Any]) -> ProjectSnapshot:
        labels: list[str] = []
        for key in ("labels", "label_types", "capabilities"):
            value = item.get(key)
            if isinstance(value, list):
                for entry in value:
                    if isinstance(entry, dict):
                        if entry.get("type"):
                            labels.append(str(entry["type"]))
                        if entry.get("sub_type"):
                            labels.append(str(entry["sub_type"]))
                        if entry.get("name"):
                            labels.append(str(entry["name"]))
                    else:
                        labels.append(str(entry))
        config = item.get("parsed_label_config")
        if isinstance(config, dict):
            labels.extend(str(value.get("type", key)) for key, value in config.items() if isinstance(value, dict))
        return ProjectSnapshot(
            str(item["id"]), str(item.get("name", item.get("title", item["id"]))), tuple(labels), item
        )

    def _projects_path(self) -> str:
        return "/api/projects"


def _normalize_provider_state(value: object) -> str:
    text = str(value).upper()
    if text in {"COMPLETED", "COMPLETE", "FINISHED", "DONE"}:
        return "COMPLETED"
    if text in {"FAILED", "ERROR", "CANCELED", "CANCELLED"}:
        return "FAILED"
    if text in {"PARTIAL", "WARNING"}:
        return "PARTIAL"
    return "ACTIVE"


def _depth_reason() -> str:
    return (
        "Fleet Miner hiện chưa hỗ trợ gửi tác vụ Depth sang CVAT/Label Studio vì "
        "hai connector chưa có workflow chuẩn để tạo dense depth map H×W. "
        "Detection và Segmentation vẫn được hỗ trợ."
    )


def _labels_from_cvat_project(project: ProjectSnapshot) -> list[dict[str, Any]]:
    labels = project.raw.get("labels")
    return [item for item in labels if isinstance(item, dict) and str(item.get("name", "")).strip()] if isinstance(labels, list) else []


def _label_studio_config(project: ProjectSnapshot) -> tuple[ElementTree.Element | None, dict[str, str], list[ElementTree.Element]]:
    raw = project.raw.get("label_config")
    if not isinstance(raw, str) or not raw.strip():
        return None, {}, []
    try:
        root = ElementTree.fromstring(raw)
    except ElementTree.ParseError:
        return None, {}, []
    images = {
        str(item.get("name")): str(item.get("value"))[1:]
        for item in root.iter()
        if item.tag == "Image"
        and isinstance(item.get("name"), str)
        and isinstance(item.get("value"), str)
        and str(item.get("value")).startswith("$")
    }
    return root, images, list(root.iter())


class CvatConnector(HttpLabelingConnector):
    provider = "CVAT"

    def __init__(self, url: str, token: str, *, verify_tls: bool = True, timeout: float = 120.0, auth_scheme: str = "Token") -> None:
        scheme = "Token" if not auth_scheme or auth_scheme.lower() in ("token", "bearer") else auth_scheme
        super().__init__(url, token, verify_tls=verify_tls, timeout=timeout, auth_scheme=scheme)

    def test_connection(self) -> ConnectionSnapshot:
        schemes = (self._auth_scheme, "Token", "Bearer") if self._auth_scheme else ("Token", "Bearer")
        for scheme in schemes:
            try:
                headers = {"Authorization": f"{scheme} {self._token}"}
                r = self._client.get(self._projects_path(), headers=headers)
                if r.status_code == 200:
                    self._headers = headers
                    self._client.headers.update(headers)
                    user_str = ""
                    try:
                        u = self._client.get("/api/users/self", headers=headers).json()
                        if isinstance(u, dict) and u.get("username"):
                            user_str = f" (User: '{u['username']}')"
                    except Exception:
                        pass
                    return ConnectionSnapshot(self.provider, True, f"Kết nối CVAT thành công{user_str}")
            except httpx.RequestError as net_err:
                return ConnectionSnapshot(self.provider, False, f"Không thể kết nối mạng tới CVAT URL ({self.url}): {net_err}")
            except Exception:
                pass
        return ConnectionSnapshot(self.provider, False, "API Token không hợp lệ hoặc không có quyền truy cập CVAT Cloud (HTTP 401/403)")

    def _projects_path(self) -> str:
        return "/api/projects"

    def capabilities(self, project_id: str) -> tuple[CapabilitySnapshot, ...]:
        try:
            project = self.validate_project(project_id)
        except Exception as error:
            return (
                CapabilitySnapshot("detection", False, str(error)),
                CapabilitySnapshot("segmentation", False, str(error)),
                CapabilitySnapshot("depth", False, _depth_reason()),
            )
        labels = _labels_from_cvat_project(project)
        evidence = {
            "project_id": project.project_id,
            "labels": [{"id": item.get("id"), "name": item.get("name"), "type": item.get("type")} for item in labels],
        }
        if not labels:
            return (
                CapabilitySnapshot("detection", False, "Project CVAT chưa có nhãn khả dụng; hãy cấu hình nhãn trong CVAT trước khi bắt đầu gán nhãn.", "PROJECT_LABELS_MISSING", evidence),
                CapabilitySnapshot(
                    "segmentation",
                    False,
                    "Project CVAT chưa có nhãn cho tác vụ phân đoạn. Hãy cấu hình các lớp cần gán nhãn trên CVAT trước khi gửi batch.",
                    "SEGMENTATION_PROJECT_LABELS_MISSING",
                    evidence,
                ),
                CapabilitySnapshot("depth", False, _depth_reason()),
            )
        # CVAT project labels are usable by masks/polygons unless the provider
        # explicitly reports an incompatible restriction. CVAT's project API
        # does not always expose per-shape restrictions, so do not reject a
        # standard labelled project merely because a restriction is absent.
        return (
            CapabilitySnapshot("detection", True, None, evidence=evidence),
            CapabilitySnapshot("segmentation", True, None, evidence=evidence),
            CapabilitySnapshot("depth", False, _depth_reason()),
        )

    def create_or_reconcile_job(self, spec: ExternalJobSpec, assets: tuple[AssetPayload, ...]) -> ProviderJobResult:
        run_tag = f"[RUN {spec.correlation_id}]"
        print(f"{run_tag} BACKEND START: Creating CVAT Task for project {spec.project_id}")

        project_id_val = int(spec.project_id) if spec.project_id.isdigit() else spec.project_id

        proj_org = None
        try:
            p_res = self._client.get(f"/api/projects/{project_id_val}")
            if p_res.status_code == 200:
                p_json = p_res.json()
                if isinstance(p_json, dict):
                    proj_org = p_json.get("organization") or p_json.get("org")
        except Exception:
            pass

        task_payload: dict[str, Any] = {
            "name": spec.correlation_id,
            "project_id": project_id_val,
        }
        if proj_org:
            task_payload["organization"] = proj_org

        auth_candidates = [
            dict(self._headers),
            {"Authorization": f"Token {self._token}"},
            {"Authorization": f"Bearer {self._token}"},
        ]
        headers_to_try: list[dict[str, str]] = []
        if proj_org:
            for h in auth_candidates:
                headers_to_try.append({**h, "X-Organization": str(proj_org)})
        headers_to_try.extend(auth_candidates)

        response = None
        for h in headers_to_try:
            try:
                r = self._client.post("/api/tasks", json=task_payload, headers=h)
                if r.status_code in (200, 201):
                    self._headers = h
                    self._client.headers.update(h)
                    response = r
                    break
            except Exception:
                pass

        if response is None:
            try:
                response = self._request("POST", "/api/tasks", json=task_payload)
            except httpx.HTTPStatusError as err:
                detail = err.response.text if err.response is not None else str(err)
                raise RuntimeError(f"CVAT API Error {err.response.status_code if err.response else ''}: {detail}") from err

        task = response.json()
        external_id = str(task.get("id"))
        print(f"{run_tag} CVAT TASK CREATED: ID {external_id}")
        if assets:
            zip_buf = io.BytesIO()
            uploaded_names: dict[str, str] = {}
            with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for idx, asset in enumerate(assets):
                    ext = ".png" if "png" in asset.media_type.lower() or asset.filename.endswith(".png") else ".jpg"
                    filename = f"frame_{idx:04d}{ext}"
                    zf.writestr(filename, asset.content)
                    uploaded_names[filename] = asset.frame_id

            zip_bytes = zip_buf.getvalue()
            print(f"{run_tag} ZIP BUILT: {len(assets)} items, size = {len(zip_bytes)} bytes")
            files = [
                ("client_files[0]", ("dataset.zip", zip_bytes, "application/zip")),
                ("client_files", ("dataset.zip", zip_bytes, "application/zip")),
            ]
            data_payload = {
                "image_quality": "70",
                "use_zip_chunks": "false",
                "use_cache": "true",
                "sorting_method": "lexicographical",
            }
            data_response = self._request("POST", f"/api/tasks/{external_id}/data/", data=data_payload, files=files)
            request_id = data_response.json().get("rq_id") if isinstance(data_response.json(), dict) else None
            print(f"{run_tag} CVAT UPLOAD DISPATCHED: HTTP {data_response.status_code}, rq_id={request_id}")
            for attempt in range(60):
                time.sleep(1.0)
                try:
                    task_check = self._request("GET", f"/api/tasks/{external_id}").json()
                    current_size = task_check.get("size", 0)
                    print(f"{run_tag} DATA POLL #{attempt + 1}: task_size={current_size}/{len(assets)}")
                    if current_size == len(assets):
                        break
                    st_res = self._request("GET", f"/api/tasks/{external_id}/data/status").json()
                    st = str(st_res.get("state") or st_res.get("status") or "").lower()
                    if st in ("failed", "error"):
                        msg = st_res.get("message") or "CVAT data processing failed"
                        raise ValueError(f"CVAT data processing failed: {msg}")
                except Exception as err:
                    if "failed" in str(err).lower():
                        raise

            # Final Assertion: Check Task size directly on CVAT
            task_detail = self._request("GET", f"/api/tasks/{external_id}").json()
            task_size = task_detail.get("size", 0)
            print(f"{run_tag} CVAT TASK VERIFIED: ID {external_id}, size = {task_size}")
            if task_size != len(assets):
                raise RuntimeError(f"CVAT task incomplete: expected {len(assets)}, got {task_size}")

            mappings = self._frame_mappings(external_id, uploaded_names)
            if len(mappings) != len(assets):
                raise RuntimeError("CVAT did not return a provider frame identity for every uploaded asset")
            external_url = f"{self.url}/tasks/{external_id}"
            return ProviderJobResult(
                external_id,
                "ACTIVE",
                external_url=external_url,
                mappings=mappings,
                raw_status=str(request_id) if request_id else None,
            )
        return ProviderJobResult(external_id, "ACTIVE", external_url=f"{self.url}/tasks/{external_id}")

    def _frame_mappings(self, task_id: str, uploaded_names: dict[str, str]) -> dict[str, str]:
        payload = self._request("GET", f"/api/tasks/{task_id}/data/meta").json()
        frames = payload.get("frames") if isinstance(payload, dict) else None
        if not isinstance(frames, list):
            return {}
        mappings: dict[str, str] = {}
        for index, item in enumerate(frames):
            if isinstance(item, dict):
                name = item.get("name") or item.get("filename")
                frame = item.get("frame", item.get("id", index))
            else:
                name, frame = item, index
            if isinstance(name, str) and name in uploaded_names:
                mappings[uploaded_names[name]] = str(frame)
        return mappings

    def refresh_job(self, external_identity: dict[str, Any]) -> ProviderStatusSnapshot:
        try:
            task = self._request("GET", f"/api/tasks/{external_identity['external_job_id']}").json()
            return ProviderStatusSnapshot(
                _normalize_provider_state(task.get("status", "ACTIVE")), str(task.get("status", "ACTIVE"))
            )
        except Exception:
            return ProviderStatusSnapshot("FAILED", "task unavailable or deleted on provider")

    def fetch_annotations(
        self, external_identity: dict[str, Any], item_ids: tuple[str, ...]
    ) -> tuple[ProviderAnnotation, ...]:
        payload = self._request("GET", f"/api/tasks/{external_identity['external_job_id']}/annotations/").json()
        if not isinstance(payload, dict):
            return ()
        requested = set(item_ids)
        grouped: dict[str, dict[str, list[dict[str, Any]]]] = {key: {"shapes": [], "tracks": [], "tags": []} for key in requested}
        for item in payload.get("shapes", []):
            if isinstance(item, dict) and (frame := str(item.get("frame", ""))) in grouped:
                grouped[frame]["shapes"].append(item)
        for track in payload.get("tracks", []):
            if not isinstance(track, dict) or not isinstance(track.get("shapes"), list):
                continue
            for shape in track["shapes"]:
                if not isinstance(shape, dict) or (frame := str(shape.get("frame", ""))) not in grouped:
                    continue
                grouped[frame]["shapes"].append({**shape, "label_id": track.get("label_id", shape.get("label_id"))})
        for item in payload.get("tags", []):
            if isinstance(item, dict) and (frame := str(item.get("frame", ""))) in grouped:
                grouped[frame]["tags"].append(item)
        version = str(payload.get("version", "")) or None
        return tuple(
            ProviderAnnotation(
                item_id,
                f"cvat-task-{external_identity['external_job_id']}-frame-{item_id}",
                version,
                grouped[item_id],
                json.dumps(grouped[item_id], sort_keys=True),
                None,
            )
            for item_id in item_ids
        )


class LabelStudioConnector(HttpLabelingConnector):
    provider = "LABEL_STUDIO"

    def __init__(self, url: str, token: str, *, verify_tls: bool = True, timeout: float = 15.0) -> None:
        super().__init__(url, token, verify_tls=verify_tls, timeout=timeout, auth_scheme="Token")

    def _projects_path(self) -> str:
        return "/api/projects/"

    def _get_working_headers(self) -> dict[str, str]:
        raw_token = self._token.strip()
        clean_token = raw_token
        if clean_token.lower().startswith("token "):
            clean_token = clean_token[6:].strip()
        elif clean_token.lower().startswith("bearer "):
            clean_token = clean_token[7:].strip()

        # 1. If token is JWT PAT starting with eyJ, try exchanging via /api/token/refresh
        if clean_token.startswith("eyJ"):
            try:
                ref_res = self._client.post("/api/token/refresh", json={"refresh": clean_token})
                if ref_res.status_code == 200:
                    access_token = ref_res.json().get("access")
                    if access_token:
                        headers = {"Authorization": f"Bearer {access_token}"}
                        print("[LABEL STUDIO] JWT PAT refresh exchange successful. Using Bearer access token.")
                        return headers
            except Exception as e:
                print(f"[LABEL STUDIO] JWT PAT refresh attempt failed: {e}")

        # 2. Try direct scheme candidates: Bearer, Token, raw
        for scheme in ("Bearer", "Token", ""):
            try:
                auth_val = f"{scheme} {clean_token}".strip()
                headers = {"Authorization": auth_val}
                r = self._client.get(self._projects_path(), headers=headers)
                if r.status_code == 200:
                    return headers
            except Exception:
                pass

        return {"Authorization": f"Token {clean_token}"}

    def test_connection(self) -> ConnectionSnapshot:
        headers = self._get_working_headers()
        try:
            r = self._client.get(self._projects_path(), headers=headers)
            if r.status_code == 200:
                self._headers = headers
                self._client.headers.update(headers)
                user_str = ""
                try:
                    u = self._client.get("/api/current-user/whoami", headers=headers).json()
                    if isinstance(u, dict) and u.get("email"):
                        user_str = f" (User: '{u['email']}')"
                except Exception:
                    pass
                return ConnectionSnapshot(self.provider, True, f"Kết nối Label Studio thành công{user_str}")

            detail = None
            try:
                res_json = r.json()
                if isinstance(res_json, dict) and res_json.get("detail"):
                    detail = res_json["detail"]
            except Exception:
                pass

            error_msg = f"Label Studio từ chối xác thực (HTTP {r.status_code}): {detail}" if detail else "API Token không hợp lệ hoặc đã hết hạn trên Label Studio (HTTP 401)"
            return ConnectionSnapshot(self.provider, False, error_msg)
        except httpx.RequestError as net_err:
            return ConnectionSnapshot(
                self.provider,
                False,
                f"Không thể kết nối mạng tới Label Studio ({self.url}). Vui lòng đảm bảo Label Studio đang chạy trên port 8080: {net_err}",
            )
        except Exception as error:
            return ConnectionSnapshot(self.provider, False, f"Không thể kết nối Label Studio: {error}")

    def _get_image_value_key(self, project_id: str) -> str:
        project = self.validate_project(project_id)
        _, images, _ = _label_studio_config(project)
        if len(images) != 1:
            raise ValueError("Label Studio project must define exactly one Image with a $data value")
        return next(iter(images.values()))

    def capabilities(self, project_id: str) -> tuple[CapabilitySnapshot, ...]:
        try:
            project = self.validate_project(project_id)
        except Exception as error:
            return (
                CapabilitySnapshot("detection", False, str(error)),
                CapabilitySnapshot("segmentation", False, str(error)),
                CapabilitySnapshot("depth", False, _depth_reason()),
            )
        _, images, controls = _label_studio_config(project)
        valid_image_names = set(images)
        targeted = [item for item in controls if item.get("toName") in valid_image_names]
        types = {item.tag for item in targeted}
        evidence = {"image_names": sorted(valid_image_names), "controls": sorted(types)}
        detection = "RectangleLabels" in types
        segmentation_types = {"BrushLabels", "BitmaskLabels", "PolygonLabels"}
        segmentation = sorted(types.intersection(segmentation_types))
        invalid = not valid_image_names
        unsupported_reason = (
            "Project Label Studio hiện chưa được cấu hình cho phân đoạn ảnh. "
            "Hãy dùng BrushLabels, BitmaskLabels hoặc PolygonLabels cho ảnh."
        )
        return (
            CapabilitySnapshot(
                "detection", detection and not invalid,
                None if detection and not invalid else "Project Label Studio chưa có RectangleLabels gắn với Image.",
                None if detection and not invalid else "DETECTION_PROJECT_CONFIG_UNSUPPORTED",
                evidence,
            ),
            CapabilitySnapshot(
                "segmentation", bool(segmentation) and not invalid,
                None if segmentation and not invalid else unsupported_reason,
                None if segmentation and not invalid else "SEGMENTATION_PROJECT_CONFIG_UNSUPPORTED",
                {**evidence, "segmentation_controls": segmentation},
            ),
            CapabilitySnapshot("depth", False, _depth_reason()),
        )

    def create_or_reconcile_job(self, spec: ExternalJobSpec, assets: tuple[AssetPayload, ...]) -> ProviderJobResult:
        run_tag = f"[RUN {spec.correlation_id}]"
        project_id = spec.project_id
        print(f"{run_tag} LABEL STUDIO START: Importing {len(assets)} assets to project {project_id}")

        if assets:
            image_key = self._get_image_value_key(project_id)
            tasks_payload = []

            # Prepare ZIP buffer & Base64 JSON fallback payload
            zip_buf = io.BytesIO()
            with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for idx, asset in enumerate(assets):
                    ext = ".png" if "png" in asset.media_type.lower() or asset.filename.endswith(".png") else ".jpg"
                    filename = f"frame_{idx:04d}{ext}"
                    zf.writestr(filename, asset.content)
                    media_type = asset.media_type or ("image/png" if ext == ".png" else "image/jpeg")
                    b64_str = base64.b64encode(asset.content).decode("ascii")
                    data_url = f"data:{media_type};base64,{b64_str}"
                    tasks_payload.append(
                        {
                            "data": {
                                image_key: data_url,
                                "fleet_miner_frame_id": asset.frame_id,
                                "fleet_miner_correlation_id": spec.correlation_id,
                            }
                        }
                    )

            import_res = None

            existing = self._project_task_mappings(project_id, spec.correlation_id)
            missing = [item for item in tasks_payload if str(item["data"]["fleet_miner_frame_id"]) not in existing]
            if missing:
                r_json = self._client.post(f"/api/projects/{project_id}/import", json=missing, headers=self._headers)
                if r_json.status_code not in (200, 201):
                    raise RuntimeError(f"Label Studio Import Error (HTTP {r_json.status_code}): {r_json.text}")
                import_res = r_json.json()
            mappings = self._project_task_mappings(project_id, spec.correlation_id)
            if set(mappings) != {asset.frame_id for asset in assets}:
                raise RuntimeError("Label Studio did not return a provider task ID for every imported Fleet Miner frame")

            external_url = f"{self.url}/projects/{project_id}/data"
            return ProviderJobResult(
                f"ls-project-{project_id}",
                "ACTIVE",
                external_url=external_url,
                mappings=mappings,
                raw_status=json.dumps(import_res) if isinstance(import_res, dict | list) else str(import_res),
            )

        return ProviderJobResult(f"ls-project-{project_id}", "ACTIVE", external_url=f"{self.url}/projects/{project_id}/data")

    def refresh_job(self, external_identity: dict[str, Any]) -> ProviderStatusSnapshot:
        return ProviderStatusSnapshot("ACTIVE", "import status requires provider-specific polling")

    def fetch_annotations(
        self, external_identity: dict[str, Any], item_ids: tuple[str, ...]
    ) -> tuple[ProviderAnnotation, ...]:
        result: list[ProviderAnnotation] = []
        for item_id in item_ids:
            payload = self._request("GET", f"/api/tasks/{item_id}/").json()
            result.append(
                ProviderAnnotation(
                    item_id,
                    str(payload.get("id", item_id)),
                    str(payload.get("updated_at", "")) or None,
                    payload,
                    json.dumps(payload, sort_keys=True),
                    payload.get("updated_at"),
                )
            )
        return tuple(result)

    def _project_task_mappings(self, project_id: str, correlation_id: str) -> dict[str, str]:
        payload = self._request("GET", f"/api/projects/{project_id}/tasks", params={"page_size": 1000}).json()
        tasks = payload.get("tasks", payload.get("results", payload)) if isinstance(payload, dict) else payload
        if not isinstance(tasks, list):
            return {}
        mappings: dict[str, str] = {}
        for task in tasks:
            if not isinstance(task, dict) or task.get("id") is None:
                continue
            data = task.get("data")
            if isinstance(data, dict) and data.get("fleet_miner_correlation_id") == correlation_id:
                frame_id = data.get("fleet_miner_frame_id")
                if isinstance(frame_id, str) and frame_id:
                    mappings[frame_id] = str(task["id"])
        return mappings
