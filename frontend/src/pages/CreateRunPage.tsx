import { useEffect, useRef, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { getModelCatalog, verifyModel } from "../api/models";
import { getDataset, getDatasetReuseConfig, getKnownReferenceBuild, indexDataset, listDatasets, prepareDatasetPartition, startKnownReferenceBuild } from "../api/datasets";
import { createRun, preflightRun, startRun } from "../api/runs";
import { ErrorState } from "../components/ErrorState";
import { PageHeader } from "../components/PageHeader";
import { Stepper } from "../components/Stepper";
import { useRole } from "../contexts/RoleContext";
import { DatasetStep } from "../features/create-run/DatasetStep";
import { ModelStep } from "../features/create-run/ModelStep";
import { ReviewStep } from "../features/create-run/ReviewStep";
import { SelectionStep } from "../features/create-run/SelectionStep";
import { createThenStart, retryExistingStart } from "../features/create-run/runLifecycle";
import { RequestGate } from "../features/create-run/requestGate";
import { acceptsWorkflowResponse, cancelWorkflowRequest } from "../features/create-run/requestLifecycle";
import { clearCreateRunDraft, invalidateCreateRunDependencies, loadCreateRunDraft, restoredCreateRunStep, saveCreateRunDraft } from "../features/create-run/draft";
import { buildCreateRunRequest, buildDatasetIndexRequest, datasetDraftFromReuse, defaultDatasetDraft, defaultModelDraft, defaultSelectionDraft, isRunnableModelDraft, joinServerPath, preflightRequestKey, reconcileModelForDatasetCapabilities, referenceDependencyChanged, taskCapabilitiesLabel, taskCapabilityLabel, validateSelection, verificationRequestKey, type DatasetDraft, type ModelDraft, type SelectionDraft, type SelectionPoolContext } from "../features/create-run/workflow";
import { normalizeUserPathInput } from "../pathInput";
import type { DatasetIndexResponse, DatasetPartitionResponse, DatasetRecordResponse, KnownReferenceBuildResponse, KnownReferenceResponse, ModelCatalogResponse, RunPreflightResponse, VerifyModelResponse } from "../types/api";

const newKey = () => globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random()}`;
const VERIFY_TIMEOUT_MS = 240_000;
const PREFLIGHT_TIMEOUT_MS = 75_000;
type PreflightSnapshot = { key: string; request: ReturnType<typeof buildCreateRunRequest>; response: RunPreflightResponse };
type VerificationSnapshot = { key: string; response: VerifyModelResponse };
const isAbortError = (reason: unknown) => reason instanceof Error && reason.name === "AbortError";

export function CreateRunPage() {
  const { role } = useRole();
  const navigate = useNavigate();
  const [params] = useSearchParams();
  const handoffDatasetId = params.get("dataset_id");
  const [restoredDraft] = useState(() => loadCreateRunDraft());
  const [step, setStep] = useState(() => restoredCreateRunStep(restoredDraft, { verified: false, partitionReady: false, preflightReady: false }));
  const [catalog, setCatalog] = useState<ModelCatalogResponse | null>(null);
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const [catalogPending, setCatalogPending] = useState(true);
  const [model, setModel] = useState<ModelDraft>(() => restoredDraft?.model ?? defaultModelDraft);
  const modelRef = useRef(model);
  const [verification, setVerification] = useState<VerificationSnapshot | null>(null);
  const [verifyPending, setVerifyPending] = useState(false);
  const [verifyError, setVerifyError] = useState<string | null>(null);
  const [dataset, setDataset] = useState<DatasetDraft>(() => restoredDraft?.dataset ?? defaultDatasetDraft);
  const [handoffDataset, setHandoffDataset] = useState<DatasetRecordResponse | null>(null);
  const [indexed, setIndexed] = useState<DatasetIndexResponse | null>(null);
  const [indexPending, setIndexPending] = useState(false);
  const [indexError, setIndexError] = useState<string | null>(null);
  const [partition, setPartition] = useState<DatasetPartitionResponse | null>(null);
  const [partitionPending, setPartitionPending] = useState(false);
  const [partitionError, setPartitionError] = useState<string | null>(null);
  const [selection, setSelection] = useState<SelectionDraft>(() => restoredDraft?.selection ?? defaultSelectionDraft);
  const [referenceDatasets, setReferenceDatasets] = useState<DatasetRecordResponse[]>([]);
  const [knownReference, setKnownReference] = useState<KnownReferenceResponse | null>(null);
  const [referencePending, setReferencePending] = useState(false);
  const [referenceProgress, setReferenceProgress] = useState<KnownReferenceBuildResponse | null>(null);
  const [referenceError, setReferenceError] = useState<string | null>(null);
  const [preflight, setPreflight] = useState<PreflightSnapshot | null>(null);
  const [preflightPending, setPreflightPending] = useState(false);
  const [preflightError, setPreflightError] = useState<string | null>(null);
  const [createError, setCreateError] = useState<string | null>(null);
  const [createdRunId, setCreatedRunId] = useState<string | null>(() => restoredDraft?.pendingStartRunId ?? null);
  const [startError, setStartError] = useState<string | null>(() => restoredDraft?.pendingStartRunId ? "A previous session recorded this run for Start retry. Retry Start to confirm its current backend state." : null);
  const [creating, setCreating] = useState(false);
  const [starting, setStarting] = useState(false);
  const indexGeneration = useRef(0);
  const referenceAttempt = useRef(0);
  const preflightGate = useRef(new RequestGate());
  const verificationGate = useRef(new RequestGate());
  const verificationAbort = useRef<AbortController | null>(null);
  const preflightAbort = useRef<AbortController | null>(null);
  const verificationPendingRef = useRef(false);
  const preflightPendingRef = useRef(false);
  const createLock = useRef(false);
  const startLock = useRef(false);
  const skipNextDraftSave = useRef(false);
  const activeDatasetId = indexed?.dataset_id ?? handoffDataset?.dataset_id ?? null;
  const activeFrameCount = indexed?.valid_frame_count ?? handoffDataset?.frame_count ?? null;
  const selectionPool: SelectionPoolContext | null = activeDatasetId && partition
    ? {
      dataset_id: activeDatasetId,
      indexed_frame_count: activeFrameCount,
      labeled_frame_count: partition.labeled_frame_ids.length,
      unlabeled_frame_count: partition.unlabeled_frame_ids.length,
      organization: partition.organization,
    }
    : null;

  const invalidatePreflight = () => {
    preflightAbort.current = cancelWorkflowRequest(preflightGate.current, preflightAbort.current);
    preflightPendingRef.current = false; setPreflight(null); setPreflightError(null); setPreflightPending(false);
  };
  const loadCatalog = async () => { setCatalogPending(true); setCatalogError(null); try { setCatalog(await getModelCatalog()); } catch (reason) { setCatalogError(reason instanceof Error ? reason.message : "Không thể tải model catalog."); } finally { setCatalogPending(false); } };
  useEffect(() => { void loadCatalog(); }, []);
  useEffect(() => () => {
    referenceAttempt.current += 1;
    verificationAbort.current = cancelWorkflowRequest(verificationGate.current, verificationAbort.current);
    preflightAbort.current = cancelWorkflowRequest(preflightGate.current, preflightAbort.current);
    verificationPendingRef.current = false;
    preflightPendingRef.current = false;
  }, []);
  useEffect(() => { void listDatasets(0, 100).then((page) => setReferenceDatasets(page.datasets)).catch(() => setReferenceDatasets([])); }, []);
  useEffect(() => {
    if (skipNextDraftSave.current) { skipNextDraftSave.current = false; return; }
    saveCreateRunDraft({ step, model, dataset, selection, ...(createdRunId ? { pendingStartRunId: createdRunId } : {}) });
  }, [step, model, dataset, selection, createdRunId]);
  const clearVerification = () => {
    verificationAbort.current = cancelWorkflowRequest(verificationGate.current, verificationAbort.current);
    verificationPendingRef.current = false; setVerification(null); setVerifyError(null); setVerifyPending(false);
  };
  const clearPartition = () => { setPartition(null); setPartitionError(null); };
  const updateModel = (next: ModelDraft) => { setModel(next); invalidateCreateRunDependencies("model", { clearVerification, clearPartition, clearPreflight: invalidatePreflight }); };
  const updateDataset = (next: DatasetDraft) => { indexGeneration.current += 1; referenceAttempt.current += 1; setDataset(next); setKnownReference(null); setReferenceProgress(null); setReferenceError(null); setIndexed(null); setIndexError(null); invalidateCreateRunDependencies("dataset", { clearVerification, clearPartition, clearPreflight: invalidatePreflight }); };
  const updateSelection = (next: SelectionDraft) => { if (referenceDependencyChanged(selection, next)) { referenceAttempt.current += 1; setKnownReference(null); setReferenceProgress(null); setReferenceError(null); } setSelection(next); invalidateCreateRunDependencies("selection", { clearVerification, clearPartition, clearPreflight: invalidatePreflight }); };
  useEffect(() => { modelRef.current = model; }, [model]);
  useEffect(() => {
    if (!handoffDatasetId) { setHandoffDataset(null); return; }
    let active = true;
    Promise.all([getDataset(handoffDatasetId), getDatasetReuseConfig(handoffDatasetId)]).then(([record, reuse]) => {
      if (!active) return;
      setHandoffDataset(record);
      setDataset((current) => datasetDraftFromReuse(current, reuse));
      const nextModel = reconcileModelForDatasetCapabilities(modelRef.current, record.task_capabilities);
      if (nextModel !== modelRef.current) {
        modelRef.current = nextModel;
        setModel(nextModel);
        setStep(1);
        invalidateCreateRunDependencies("model", { clearVerification, clearPartition, clearPreflight: invalidatePreflight });
      }
    }).catch(() => active && setHandoffDataset(null));
    return () => { active = false; };
  }, [handoffDatasetId]);

  const validateModel = async () => {
    if (!isRunnableModelDraft(catalog, model)) { setVerifyError("Chọn exact model được hỗ trợ và nhập checkpoint trước khi kiểm tra."); return null; }
    if (verificationPendingRef.current) return null;
    const request = { model_id: model.modelId, checkpoint_ref: normalizeUserPathInput(model.checkpointRef), device: model.device, perception_task: model.task };
    const key = verificationRequestKey(request); const ticket = verificationGate.current.begin(key);
    const controller = new AbortController(); verificationAbort.current?.abort(); verificationAbort.current = controller;
    let timedOut = false; const timeout = globalThis.setTimeout(() => { timedOut = true; controller.abort(); }, VERIFY_TIMEOUT_MS);
    verificationPendingRef.current = true; setVerifyPending(true); setVerifyError(null); setVerification(null);
    try {
      const result = await verifyModel(request, controller.signal);
      if (!acceptsWorkflowResponse(verificationGate.current, ticket)) return null;
      setVerification({ key, response: result });
      return result;
    } catch (reason) {
      if (!acceptsWorkflowResponse(verificationGate.current, ticket) || isAbortError(reason) && !timedOut) return null;
      setVerifyError(timedOut ? "Kiểm tra model mất quá nhiều thời gian. Hãy kiểm tra checkpoint, bộ nhớ máy và thử lại." : reason instanceof Error ? reason.message : "Không thể kiểm tra model.");
      return null;
    } finally {
      globalThis.clearTimeout(timeout);
      if (acceptsWorkflowResponse(verificationGate.current, ticket)) { verificationAbort.current = null; verificationPendingRef.current = false; setVerifyPending(false); }
    }
  };

  const validateDataset = async () => {
    indexGeneration.current += 1; const generation = indexGeneration.current;
    setIndexed(null); setIndexError(null); setPartition(null); setPartitionError(null); invalidatePreflight(); setIndexPending(true);
    try {
      if (handoffDatasetId) {
        const [record] = await Promise.all([getDataset(handoffDatasetId), getDatasetReuseConfig(handoffDatasetId)]);
        if (record.frame_count <= 0) throw new Error("Saved dataset has no persisted FrameRecords.");
        if (generation === indexGeneration.current) setHandoffDataset(record);
      } else {
        const response = await indexDataset(buildDatasetIndexRequest(dataset));
        if (generation === indexGeneration.current) setIndexed(response);
      }
    }
    catch (reason) { if (generation === indexGeneration.current) setIndexError(reason instanceof Error ? reason.message : "Không thể kiểm tra dữ liệu."); }
    finally { if (generation === indexGeneration.current) setIndexPending(false); }
  };

  const preparePartition = async () => {
    if (!activeDatasetId || !currentVerification?.verified) return;
    const supportedTasks = handoffDataset?.task_capabilities ?? [];
    if (supportedTasks.length > 0 && !supportedTasks.includes(model.task)) {
      setPartitionError(
        `Dataset đã lưu có Ground Truth cho tác vụ ${taskCapabilitiesLabel(supportedTasks)}, nhưng lượt chạy hiện tại yêu cầu ${taskCapabilityLabel(model.task)}. Hãy chọn model phù hợp với dataset hoặc dùng dataset khác.`,
      );
      return;
    }
    setPartitionPending(true); setPartitionError(null); setPartition(null); invalidatePreflight();
    try {
      setPartition(await prepareDatasetPartition(activeDatasetId, {
        perception_task: model.task,
        organization: dataset.organization,
        labeled_source_dataset_id: dataset.organization === "SEPARATE" ? dataset.labeledSourceDatasetId.trim() : null,
        production_eligible: true,
      }));
    } catch (reason) { setPartitionError(reason instanceof Error ? reason.message : "Không thể chuẩn bị L/U."); }
    finally { setPartitionPending(false); }
  };

  const prepareKnownReference = async (referenceDatasetId: string) => {
    if (!activeDatasetId) return;
    const attempt = referenceAttempt.current + 1;
    referenceAttempt.current = attempt;
    setReferencePending(true); setKnownReference(null); setReferenceProgress(null); setReferenceError(null);
    try {
      let build = await startKnownReferenceBuild(referenceDatasetId, activeDatasetId);
      while (referenceAttempt.current === attempt) {
        setReferenceProgress(build);
        if (build.state === "COMPLETED") {
          if (!build.result) throw new Error("Known Reference build completed without a result.");
          setKnownReference(build.result);
          return;
        }
        if (build.state === "FAILED") throw new Error(build.error ?? "Không thể chuẩn bị Known Reference.");
        await new Promise<void>((resolve) => globalThis.setTimeout(resolve, 750));
        if (referenceAttempt.current !== attempt) return;
        build = await getKnownReferenceBuild(referenceDatasetId, build.build_id);
      }
    } catch (reason) {
      if (referenceAttempt.current === attempt) setReferenceError(reason instanceof Error ? reason.message : "Không thể chuẩn bị Known Reference.");
    } finally {
      if (referenceAttempt.current === attempt) setReferencePending(false);
    }
  };
  const prepareNewKnownReference = async () => {
    if (!selection.newReferenceName.trim() || !selection.newReferenceRootPath.trim() || referencePending) return;
    setReferencePending(true); setReferenceProgress(null); setReferenceError(null);
    try {
      const reference = await indexDataset({ name: selection.newReferenceName.trim(), root_uri: joinServerPath(selection.newReferenceRootPath, "images"), source_type: "FOLDER", camera: "FRONT", schema_version: "1.0", skip_invalid_items: true, metadata_mapping: {} });
      if (reference.valid_frame_count <= 0) throw new Error("Không tìm thấy ảnh trong root/images. Known Reference dùng Fleet Miner Folder Dataset v1.");
      const refreshed = await listDatasets(0, 100); setReferenceDatasets(refreshed.datasets);
      setReferencePending(false);
      await prepareKnownReference(reference.dataset_id);
    } catch (reason) {
      setReferenceError(reason instanceof Error ? reason.message : "Không thể chuẩn bị Known Reference.");
      setReferencePending(false);
    }
  };
  const currentVerificationKey = verificationRequestKey({ model_id: model.modelId, checkpoint_ref: model.checkpointRef, device: model.device, perception_task: model.task });
  const currentVerification = verification?.key === currentVerificationKey ? verification.response : null;
  const requestForCurrentDraft = () => activeDatasetId && partition && currentVerification?.verified && isRunnableModelDraft(catalog, model) && (selection.referenceMode === "none" || knownReference) ? buildCreateRunRequest(dataset, activeDatasetId, model, selection, partition.partition_id, knownReference) : null;
  const currentRequest = requestForCurrentDraft();
  const currentKey = currentRequest ? preflightRequestKey(currentRequest) : null;
  const currentReadiness = preflight?.key === currentKey ? preflight.response : null;
  const selectionError = validateSelection(selection, selectionPool);

  const runPreflight = async (advance = false) => {
    const request = requestForCurrentDraft();
    if (!request) { setPreflightError("Xác thực model và chuẩn bị partition L/U trước khi kiểm tra sẵn sàng."); return null; }
    if (selectionError) { setPreflightError(selectionError); return null; }
    const key = preflightRequestKey(request); if (preflightPendingRef.current) return null;
    const ticket = preflightGate.current.begin(key); const controller = new AbortController(); preflightAbort.current?.abort(); preflightAbort.current = controller;
    let timedOut = false; const timeout = globalThis.setTimeout(() => { timedOut = true; controller.abort(); }, PREFLIGHT_TIMEOUT_MS);
    preflightPendingRef.current = true; setPreflightError(null); setPreflightPending(true);
    try { const response = await preflightRun(request, controller.signal); if (!acceptsWorkflowResponse(preflightGate.current, ticket)) return null; setPreflight({ key, request, response }); if (advance && response.ready) setStep(4); return response; }
    catch (reason) { if (acceptsWorkflowResponse(preflightGate.current, ticket) && !(isAbortError(reason) && !timedOut)) setPreflightError(timedOut ? "Kiểm tra sẵn sàng quá thời gian. Hãy thử lại; model đã xác thực sẽ được tái sử dụng nếu checkpoint không thay đổi." : reason instanceof Error ? reason.message : "Không thể kiểm tra sẵn sàng."); return null; }
    finally { globalThis.clearTimeout(timeout); if (acceptsWorkflowResponse(preflightGate.current, ticket)) { preflightAbort.current = null; preflightPendingRef.current = false; setPreflightPending(false); } }
  };

  const startExistingRun = async (runId: string) => { if (startLock.current) return; startLock.current = true; setStartError(null); setStarting(true); try { await retryExistingStart({ create: createRun, start: startRun }, runId, newKey()); clearCreateRunDraft(); navigate(`/runs/${encodeURIComponent(runId)}`); } catch (reason) { setStartError(reason instanceof Error ? reason.message : "Không thể khởi động run đã tạo."); } finally { startLock.current = false; setStarting(false); } };
  const submit = async () => {
    const validatedRequest = preflight?.key === currentKey ? preflight.request : null;
    if (createLock.current || createdRunId || !validatedRequest || !currentReadiness?.ready) return;
    createLock.current = true; setCreateError(null); setCreating(true);
    try { const result = await createThenStart({ create: createRun, start: startRun }, validatedRequest, newKey(), newKey(), (run) => setCreatedRunId(run.run_id), () => setStarting(true), clearCreateRunDraft); if ("startError" in result) setStartError(result.startError instanceof Error ? result.startError.message : "Không thể khởi động run đã tạo."); else navigate(`/runs/${encodeURIComponent(result.run.run_id)}`); setStarting(false); }
    catch (reason) { setCreateError(reason instanceof Error ? reason.message : "Không thể tạo lượt chạy."); invalidatePreflight(); }
    finally { createLock.current = false; setCreating(false); }
  };

  const next = async () => {
    if (step === 1) { if (currentVerification?.verified) setStep(2); }
    else if (step === 2) { if (partition) setStep(3); else if (activeDatasetId && !partitionPending) await preparePartition(); }
    else if (step === 3) void runPreflight(true);
  };
  const canNext = step === 1 ? currentVerification?.verified === true : step === 2 ? Boolean(partition || (activeDatasetId && !indexPending && !partitionPending)) : step === 3 ? !selectionError && !preflightPending && (selection.referenceMode === "none" || knownReference !== null) : false;
  const canCreate = Boolean(currentReadiness?.ready) && !creating && !starting && !createdRunId;
  const goBack = () => {
    if (step === 3) invalidatePreflight();
    setStep((current) => Math.max(1, current - 1));
  };
  const reset = () => {
    skipNextDraftSave.current = true; clearCreateRunDraft(); indexGeneration.current += 1; referenceAttempt.current += 1; clearVerification(); invalidatePreflight();
    navigate("/runs/new", { replace: true }); setHandoffDataset(null);
    setStep(1); setModel(defaultModelDraft); setDataset(defaultDatasetDraft); setSelection(defaultSelectionDraft); setIndexed(null); setIndexError(null); setPartition(null); setPartitionError(null); setKnownReference(null); setReferenceProgress(null); setReferencePending(false); setReferenceError(null); setCreateError(null); setCreatedRunId(null); setStartError(null);
  };

  return <div className="create-run-page"><PageHeader eyebrow="Fleet Miner" title="Tạo lượt chạy mới" description="Cấu hình pipeline khai thác dữ liệu tự động" /><Stepper current={step} />
    {handoffDataset && <div className="info-card dataset-handoff"><strong>Dataset đã chọn: {handoffDataset.name}</strong><span>{handoffDataset.dataset_id} · {handoffDataset.frame_count} frame</span><small>Fleet Miner sẽ dùng lại index đã lưu và chuẩn bị L/U cho lượt chạy mới. Không index lại FrameRecord.</small></div>}
    {createdRunId && !indexed && <section className="figma-card start-retry-card"><h2>Run cần thử Start lại</h2><p>Run ID: <span className="mono">{createdRunId}</span></p>{startError && <p className="error-copy">{startError}</p>}<button className="secondary" disabled={starting} onClick={() => void startExistingRun(createdRunId)}>{starting ? "Đang khởi động" : "Thử khởi động lại"}</button></section>}
    {catalogError && <section className="figma-card"><ErrorState message={catalogError} /><div className="actions"><button className="secondary" onClick={() => void loadCatalog()}>Thử tải lại catalog</button></div></section>}
    <section className="workflow-stage">
      {step === 1 && <ModelStep catalog={catalog} draft={model} verification={currentVerification} pending={verifyPending || catalogPending} error={verifyError} onChange={updateModel} onVerify={() => void validateModel()} />}
      {step === 2 && <DatasetStep draft={dataset} task={model.task} onChange={updateDataset} result={indexed} savedDataset={handoffDataset} partition={partition} pending={indexPending} partitionPending={partitionPending} error={indexError} partitionError={partitionError} onValidate={() => void validateDataset()} onPreparePartition={() => void preparePartition()} />}
      {step === 3 && <SelectionStep draft={selection} onChange={updateSelection} pool={selectionPool} readiness={currentReadiness} pending={preflightPending} referencePending={referencePending} referenceProgress={referenceProgress} error={preflightError} referenceError={referenceError} datasets={referenceDatasets} knownReference={knownReference} onPrepareSaved={() => void prepareKnownReference(selection.savedReferenceDatasetId)} onPrepareNew={() => void prepareNewKnownReference()} />}
      {step === 4 && activeDatasetId && partition && <ReviewStep partition={partition} datasetDraft={dataset} model={model} selection={selection} readiness={currentReadiness} onEdit={setStep} startFailureRunId={createdRunId} startError={startError} starting={starting} onRetryStart={() => { if (createdRunId) void startExistingRun(createdRunId); }} />}
      {step === 4 && createError && <ErrorState message={createError} />}
      {role !== "engineer" && <p className="helper">Reviewer chỉ xem kết quả và thực hiện quy trình review/batch; tạo run dành cho Kỹ sư.</p>}
      <div className="workflow-footer figma-footer"><button className="text-button" disabled={creating || starting} onClick={reset}>Tạo mới</button><button className="ghost-button" disabled={step === 1 || creating || starting || Boolean(createdRunId)} onClick={goBack}>← Quay lại</button>{step < 4 ? <button className="primary" disabled={role !== "engineer" || !canNext || indexPending || partitionPending || catalogPending} onClick={() => void next()}>{verifyPending || partitionPending || (step === 3 && preflightPending) ? "Đang kiểm tra" : "Tiếp theo →"}</button> : <button className="primary" disabled={role !== "engineer" || !canCreate} onClick={() => void submit()}>{creating ? "Đang tạo lượt chạy" : "✓ Xác nhận & tạo lượt chạy"}</button>}</div>
    </section></div>;
}
