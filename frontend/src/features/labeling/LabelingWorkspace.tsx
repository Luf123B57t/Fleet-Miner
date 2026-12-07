import { useEffect, useMemo, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import {
  configureLabelingProvider, createLabelingJob, listLabelingBatches, listLabelingJobs, listLabelingProjects,
  listLabelingProviders, preflightLabelingJob, refreshLabelingJob, syncLabelingJob, testLabelingConnection,
} from "../../api/labeling";
import type {
  LabelingBatchResponse, LabelingConnectionResponse, LabelingJobResponse, LabelingPreflightResponse,
  LabelingProjectResponse, LabelingProvider, LabelingProviderResponse, LabelingSyncResponse,
} from "../../types/api";
import { useRole } from "../../contexts/RoleContext";

const providerLabel: Record<LabelingProvider, string> = { CVAT: "CVAT", LABEL_STUDIO: "Label Studio" };

type PreflightBlocker = { code: string; message: string };
type PreflightCapability = NonNullable<LabelingPreflightResponse["capabilities"]>[number];

function isBlocker(value: unknown): value is PreflightBlocker {
  return Boolean(value) && typeof value === "object" && typeof (value as PreflightBlocker).code === "string" && typeof (value as PreflightBlocker).message === "string";
}

function isCapability(value: unknown): value is PreflightCapability {
  return Boolean(value) && typeof value === "object" && typeof (value as PreflightCapability).task === "string";
}

export function labelingPreflightDisplay(preflight: LabelingPreflightResponse | null) {
  const capabilities = Array.isArray(preflight?.capabilities) ? preflight.capabilities.filter(isCapability) : [];
  const blockers = Array.isArray(preflight?.blockers) ? preflight.blockers.filter(isBlocker) : [];
  const capability = capabilities.find((item) => item.task === "segmentation");
  const evidence = capability?.evidence && typeof capability.evidence === "object" ? capability.evidence : {};
  const controls = evidence.segmentation_controls;
  const segmentationControls = Array.isArray(controls) ? controls.filter((item): item is string => typeof item === "string") : [];
  const depthUnsupported = preflight?.task === "depth" && blockers.some((item) => item.code.includes("UNSUPPORTED"));
  return { blockers, depthUnsupported, segmentationControls };
}

export function canPushLabelingJob(role: string, busy: boolean, preflight: LabelingPreflightResponse | null) {
  return role === "reviewer" && !busy && (preflight?.can_push ?? preflight?.ready) === true;
}

export function LabelingPreflightStatus({ preflight }: { preflight: LabelingPreflightResponse }) {
  const display = labelingPreflightDisplay(preflight);
  const canPush = preflight.can_push ?? preflight.ready;
  const warnings = Array.isArray(preflight.warnings) ? preflight.warnings.filter(isBlocker) : [];
  return <div className={canPush ? "ready-box" : "blocked-box"}>
    <strong>{canPush ? "Sẵn sàng gửi" : "Chưa sẵn sàng"}</strong>
    <span>{preflight.approved_count} APPROVE · {preflight.asset_ready_count} asset sẵn sàng</span>
    {canPush && warnings.map((warning) => <small key={warning.code}>{warning.message}</small>)}
    {canPush && preflight.task === "segmentation" && <small>Project hỗ trợ phân đoạn ảnh theo cấu hình thực tế của provider{display.segmentationControls.length ? `: ${display.segmentationControls.join(", ")}` : ""}.</small>}
    {display.depthUnsupported ? <small>Depth hiện chưa hỗ trợ gán nhãn qua CVAT/Label Studio.</small> : display.blockers.map((blocker) => <small key={blocker.code}>{blocker.code}: {blocker.message}</small>)}
  </div>;
}

export function LabelingWorkspace() {
  const { role, setRole } = useRole();
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const requestedBatchId = params.get("batch_id");
  const [provider, setProvider] = useState<LabelingProvider>("CVAT");
  const [providers, setProviders] = useState<LabelingProviderResponse[]>([]);
  const [batches, setBatches] = useState<LabelingBatchResponse[]>([]);
  const [batchId, setBatchId] = useState<string | null>(null);
  const [baseUrl, setBaseUrl] = useState("");
  const [apiToken, setApiToken] = useState("");
  const [projects, setProjects] = useState<LabelingProjectResponse[]>([]);
  const [projectId, setProjectId] = useState("");
  const [connection, setConnection] = useState<LabelingConnectionResponse | null>(null);
  const [preflight, setPreflight] = useState<LabelingPreflightResponse | null>(null);
  const [jobs, setJobs] = useState<LabelingJobResponse[]>([]);
  const [sync, setSync] = useState<LabelingSyncResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const selectedProvider = useMemo(() => providers.find((item) => item.provider === provider), [providers, provider]);
  const selectedBatch = useMemo(() => batches.find((item) => item.batch_id === batchId), [batches, batchId]);

  useEffect(() => {
    void Promise.all([listLabelingProviders(), listLabelingBatches()]).then(([providerItems, batchItems]) => {
      setProviders(providerItems);
      setBatches(batchItems);
      const selected = requestedBatchId && batchItems.some((item) => item.batch_id === requestedBatchId)
        ? requestedBatchId : batchItems[0]?.batch_id ?? null;
      setBatchId(selected);
      if (selected && selected !== requestedBatchId) {
        const next = new URLSearchParams(params);
        next.set("batch_id", selected);
        setParams(next, { replace: true });
      }
    }).catch((reason: Error) => setError(reason.message));
    // Discovery intentionally does not request external projects.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!batchId) { setJobs([]); return; }
    void listLabelingJobs(batchId).then(setJobs).catch((reason: Error) => setError(reason.message));
  }, [batchId]);

  function resetProviderSession(nextProvider: LabelingProvider) {
    setProvider(nextProvider); setBaseUrl(""); setApiToken(""); setProjects([]); setProjectId("");
    setConnection(null); setPreflight(null); setError(null);
  }

  function chooseBatch(nextBatchId: string) {
    setBatchId(nextBatchId || null); setPreflight(null); setSync(null); setJobs([]);
    const next = new URLSearchParams(params);
    if (nextBatchId) next.set("batch_id", nextBatchId); else next.delete("batch_id");
    setParams(next);
  }

  async function loadProjects() {
    const items = await listLabelingProjects(provider);
    setProjects(items);
    setProjectId((current) => items.some((item) => item.project_id === current) ? current : (items[0]?.project_id ?? ""));
  }

  async function configure() {
    if (!baseUrl || !apiToken) return;
    setBusy(true); setError(null);
    try {
      const result = await configureLabelingProvider(provider, { base_url: baseUrl, api_token: apiToken, verify_tls: true });
      setApiToken("");
      setConnection({ provider: result.provider, reachable: result.reachable, message: result.message });
      setProviders(await listLabelingProviders());
      await loadProjects();
    } catch (reason) { setError((reason as Error).message); } finally { setBusy(false); }
  }

  async function checkConnection() {
    if (!selectedProvider?.configured) return;
    setBusy(true); setError(null);
    try {
      const result = await testLabelingConnection(provider);
      setConnection(result);
      if (result.reachable) await loadProjects();
    } catch (reason) { setConnection(null); setError((reason as Error).message); } finally { setBusy(false); }
  }

  async function runPreflight() {
    if (!batchId || !projectId) return;
    setBusy(true); setError(null);
    try { setPreflight(await preflightLabelingJob(batchId, { provider, external_project_id: projectId }));
    } catch (reason) { setError((reason as Error).message); } finally { setBusy(false); }
  }

  async function push() {
    if (role !== "reviewer" || !batchId || !projectId || !preflight?.ready) return;
    setBusy(true); setError(null);
    try {
      const job = await createLabelingJob(
        batchId,
        { provider, external_project_id: projectId },
        `labeling-${batchId}-${provider}-${projectId}-${Date.now()}`
      );
      setJobs((items) => [job, ...items]);
    } catch (reason) { setError((reason as Error).message); } finally { setBusy(false); }
  }

  async function refresh(job: LabelingJobResponse) {
    if (role !== "reviewer") return;
    setBusy(true);
    try {
      const updated = await refreshLabelingJob(job.labeling_job_id);
      setJobs((items) => items.map((item) => item.labeling_job_id === updated.labeling_job_id ? updated : item));
    } catch (reason) { setError((reason as Error).message); } finally { setBusy(false); }
  }

  async function doSync(job: LabelingJobResponse) {
    if (role !== "reviewer") return;
    setBusy(true);
    try { setSync(await syncLabelingJob(job.labeling_job_id, `sync-${job.labeling_job_id}-${Date.now()}`));
    } catch (reason) { setError((reason as Error).message); } finally { setBusy(false); }
  }

  return <section className="labeling-page">
    <header className="page-header"><div><p className="eyebrow">Fleet Miner</p><h1>Gán nhãn &amp; Đồng bộ</h1><p>Chọn batch đã khóa, kết nối provider trong phiên hiện tại và chỉ gửi item APPROVE.</p></div></header>
    <div className="labeling-tabs">{(["CVAT", "LABEL_STUDIO"] as const).map((item) => <button key={item} className={provider === item ? "active" : ""} onClick={() => resetProviderSession(item)}>{providerLabel[item]}</button>)}</div>

    <section className="labeling-card"><h2>1. Kết nối provider</h2><p className="labeling-helper">URL và token chỉ dùng trong phiên này; token không được lưu.</p>
      <div className="labeling-form-grid"><label>Provider URL<input value={baseUrl} onChange={(event) => setBaseUrl(event.target.value)} placeholder={provider === "CVAT" ? "https://cvat.example.com" : "https://labelstudio.example.com"} /></label><label>API token<input type="password" autoComplete="off" value={apiToken} onChange={(event) => setApiToken(event.target.value)} placeholder={provider === "CVAT" ? "Personal access token" : "Label Studio API token"} /></label></div>
      {provider === "CVAT" && <p className="labeling-helper">CVAT runtime dùng Bearer PAT; cấu hình môi trường cũ vẫn dùng Token.</p>}
      {selectedProvider?.configured && <p className="labeling-helper">Đang có cấu hình {selectedProvider.configuration_source === "RUNTIME" ? "runtime" : "môi trường"}{selectedProvider.base_url ? `: ${selectedProvider.base_url}` : ""}.</p>}
      <div className="button-row"><button className="primary" disabled={busy || !baseUrl || !apiToken} onClick={() => void configure()}>{busy ? "Đang kết nối" : "Lưu runtime & kiểm tra"}</button><button className="secondary" disabled={busy || !selectedProvider?.configured} onClick={() => void checkConnection()}>Kiểm tra cấu hình hiện có</button></div>
      {connection && <div className={connection.reachable ? "ready-box" : "blocked-box"}>{connection.reachable ? "Provider đã sẵn sàng." : (connection.message ?? "Không thể kết nối provider.")}</div>}
    </section>

    <section className="labeling-card"><h2>2. Batch đã khóa</h2><label>Batch<select value={batchId ?? ""} onChange={(event) => chooseBatch(event.target.value)}><option value="">Chọn batch</option>{batches.map((item) => <option key={item.batch_id} value={item.batch_id}>{item.batch_id} · {item.approved_count}/{item.selected_count} APPROVE{item.eligible ? "" : " · chưa đủ điều kiện"}</option>)}</select></label>
      {selectedBatch ? <div className={selectedBatch.eligible ? "ready-box" : "blocked-box"}><strong>{selectedBatch.dataset_name ?? selectedBatch.dataset_id}</strong><span>{selectedBatch.approved_count} APPROVE / {selectedBatch.selected_count} đã chọn · {selectedBatch.task ?? "không rõ task"}</span>{selectedBatch.blockers.map((blocker) => <small key={blocker.code}>{blocker.message}</small>)}<div className="button-row"><button className="secondary" onClick={() => navigate(`/runs/${encodeURIComponent(selectedBatch.run_id)}/batch`)}>Mở batch</button></div></div> : <p className="labeling-helper">Chưa tìm thấy batch LOCKED.</p>}
    </section>

    <section className="labeling-card"><h2>3. Project &amp; preflight</h2><label>Project<select value={projectId} disabled={!connection?.reachable || !selectedBatch?.eligible} onChange={(event) => { setProjectId(event.target.value); setPreflight(null); }}><option value="">{connection?.reachable ? "Chọn project" : "Kết nối provider trước"}</option>{projects.map((item) => <option key={item.project_id} value={item.project_id}>{item.name} ({item.project_id})</option>)}</select></label>
      <div className="button-row"><button className="secondary" disabled={busy || !selectedBatch?.eligible || !connection?.reachable || !projectId} onClick={() => void runPreflight()}>Kiểm tra preflight</button><button className="primary" disabled={!canPushLabelingJob(role, busy, preflight)} onClick={() => void push()}>Gửi batch đã duyệt</button></div>
      {role !== "reviewer" && <p className="labeling-helper" style={{ color: "#d97706", fontWeight: "bold" }}>⚠️ Vai trò hiện tại ({role.toUpperCase()}) không có quyền gửi. <button className="secondary" style={{ marginLeft: 8, padding: "2px 8px" }} onClick={() => setRole("reviewer")}>Chuyển sang vai trò Reviewer ngay</button></p>}
       {preflight && <LabelingPreflightStatus preflight={preflight} />}
    </section>

    <section className="labeling-card"><h2>4. External jobs</h2>{!batchId ? <p>Chọn batch để xem các job thực tế.</p> : jobs.length === 0 ? <p>Chưa có job thực tế cho batch này.</p> : jobs.map((job) => <article className="job-row" key={job.labeling_job_id}><div><strong>{job.provider} · {job.state}</strong><span>{job.external_project_name ?? job.external_project_id} · {job.item_count} items · {job.updated_at}</span></div><div className="button-row">{job.external_url && <a className="secondary" href={job.external_url} target="_blank" rel="noreferrer">Mở provider</a>}<button className="secondary" disabled={role !== "reviewer" || busy} onClick={() => void refresh(job)}>Làm mới</button><button className="secondary" disabled={role !== "reviewer" || busy} onClick={() => void doSync(job)}>Đồng bộ annotation</button></div></article>)}</section>
    {sync && <section className="labeling-card"><h2>Kết quả đồng bộ</h2><p>IMPORTED {sync.imported_count} · UNCHANGED {sync.unchanged_count} · WARNING {sync.warning_count} · FAILED {sync.failed_count}</p></section>}
    {error && <div className="error-banner">{error}</div>}
  </section>;
}
