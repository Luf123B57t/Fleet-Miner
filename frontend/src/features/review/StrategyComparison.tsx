import { useEffect, useState } from "react";
import { compareRandomSelection } from "../../api/review";
import type {
  ComparisonMetricValue,
  ComparisonTargetStrategy,
  DistributionSummary,
  SelectionComparisonResponse,
} from "../../types/api";

interface Props { runId: string; visible: boolean; }

const percent = (value: number | null) => value === null ? "—" : `${Math.round(value * 1000) / 10}%`;
const score = (value: number | null) => value === null ? "—" : `${Math.round(value * 100)} / 100`;
const raw = (value: number | null) => value === null ? "—" : value.toFixed(3);
const delta = (value: number | null, percentage = false) => value === null ? "—" : `${value >= 0 ? "+" : ""}${percentage ? `${(value * 100).toFixed(1)}pp` : value.toFixed(3)}`;

function Help({ children }: { children: React.ReactNode }) {
  const [open, setOpen] = useState(false);
  return <span className="comparison-chart-help"><button type="button" aria-label="Giải thích biểu đồ" aria-expanded={open} onClick={() => setOpen((value) => !value)}>?</button>{open && <span className="comparison-chart-help-popover">{children}</span>}</span>;
}

function Chart({ title, children, help, wide = false }: { title: string; children: React.ReactNode; help: React.ReactNode; wide?: boolean }) {
  return <section className={`comparison-chart${wide ? " comparison-chart-wide" : ""}`}><h3 className="comparison-chart-title">{title} <Help>{help}</Help></h3>{children}</section>;
}

function PairBars({ baseline, target, format = raw }: { baseline: number | null; target: number | null; format?: (value: number | null) => string }) {
  const maximum = Math.max(baseline ?? 0, target ?? 0, 0.0001);
  return <div className="comparison-bars" role="img" aria-label={`Random ${format(baseline)}, target ${format(target)}`}>
    <div><span>Random</span><i className="comparison-series-baseline" style={{ width: `${((baseline ?? 0) / maximum) * 100}%` }} /><b>{format(baseline)}</b></div>
    <div><span>Target</span><i className="comparison-series-target" style={{ width: `${((target ?? 0) / maximum) * 100}%` }} /><b>{format(target)}</b></div>
  </div>;
}

function Boxplot({ baseline, target, label }: { baseline: DistributionSummary; target: DistributionSummary; label: string }) {
  const line = (summary: DistributionSummary, className: string) => {
    if (summary.minimum === null || summary.maximum === null || summary.q1 === null || summary.q3 === null || summary.median === null) return <p>Không có dữ liệu</p>;
    const point = (value: number) => 10 + value * 280;
    return <g className={className}><line x1={point(summary.minimum)} x2={point(summary.maximum)} y1="18" y2="18" /><rect x={point(summary.q1)} y="8" width={Math.max(2, point(summary.q3) - point(summary.q1))} height="20" /><line x1={point(summary.median)} x2={point(summary.median)} y1="5" y2="31" /></g>;
  };
  return <div className="comparison-boxplot"><svg className="comparison-svg" viewBox="0 0 310 75" role="img" aria-label={label}><text x="0" y="22">Random</text>{line(baseline, "comparison-series-baseline")}<g transform="translate(0 38)"><text x="0" y="22">Target</text>{line(target, "comparison-series-target")}</g></svg><small>Min / Q1 / median / Q3 / max</small></div>;
}

function MetricRow({ name, value, percentage = false }: { name: string; value: ComparisonMetricValue; percentage?: boolean }) {
  const formatter = percentage ? percent : raw;
  return <tr><th>{name}</th><td>{formatter(value.baseline)}</td><td>{formatter(value.target)}</td><td>{delta(value.delta, percentage)}</td></tr>;
}

export function StrategyComparison({ runId, visible }: Props) {
  const [expanded, setExpanded] = useState(false);
  const [strategy, setStrategy] = useState<ComparisonTargetStrategy>("hybrid");
  const [results, setResults] = useState<Partial<Record<ComparisonTargetStrategy, SelectionComparisonResponse>>>({});
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { setExpanded(false); setResults({}); setError(null); }, [runId]);
  if (!visible) return null;
  const result = results[strategy];
  const run = async () => {
    if (result || loading) return;
    setLoading(true); setError(null);
    try { const next = await compareRandomSelection(runId, strategy); setResults((current) => ({ ...current, [strategy]: next })); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "Không thể chạy so sánh."); }
    finally { setLoading(false); }
  };
  return <section className="strategy-comparison review-card"><button type="button" className="secondary strategy-comparison-toggle" onClick={() => setExpanded((value) => !value)}>Compare</button>
    {expanded && <div className="strategy-comparison-config"><label>Strategy <select value={strategy} onChange={(event) => { setStrategy(event.target.value as ComparisonTargetStrategy); setError(null); }}><option value="hybrid">Hybrid</option><option value="uncertainty">Uncertainty</option></select></label><div className="strategy-comparison-reuse"><span>✓ Dùng lại candidate pool</span><span>✓ Dùng lại inference</span><span>✓ Dùng lại embedding</span><span>✓ Dùng lại U/N/R</span></div><p>Hai strategy sử dụng cùng candidate pool, cùng K và cùng các kết quả đã tính trước. Chỉ bước lựa chọn được chạy lại.</p><button type="button" className="primary" onClick={() => void run()} disabled={loading}>{loading ? "Đang so sánh…" : result ? "Đã có kết quả" : "Chạy so sánh"}</button>{error && <div className="review-inline-error" role="alert">{error} <button type="button" className="secondary" onClick={() => void run()}>Thử lại</button></div>}</div>}
    {result && <ComparisonDashboard result={result} />}
  </section>;
}

export function ComparisonDashboard({ result }: { result: SelectionComparisonResponse }) {
  const targetName = result.target_strategy === "hybrid" ? "Hybrid" : "Uncertainty";
  const signal = (name: "U" | "N" | "R") => result.signals.find((item) => item.signal === name)!;
  const capture = (name: "U" | "N" | "R") => result.high_value_capture.find((item) => item.signal === name)!;
  const u = signal("U");
  return <div className="strategy-comparison-results"><header className="strategy-comparison-summary"><p className="review-kicker">TÓM TẮT KẾT QUẢ</p><h2>RANDOM vs {targetName.toUpperCase()}</h2><p>{targetName} có Model Risk trung bình {u.target_mean === null || u.baseline_mean === null ? "không đủ dữ liệu để so sánh" : u.target_mean >= u.baseline_mean ? "cao hơn" : "thấp hơn"} Random. Đây là các chỉ số proxy cho chất lượng chọn batch, không khẳng định hiệu năng downstream.</p></header>
    <div className="comparison-chart-grid">
      <Chart title="Tín hiệu trung bình của batch" help={<><strong>Đo gì:</strong> trung bình U/N/R của frame đã chọn; điểm cao hơn thường cho thấy batch tập trung nhiều hơn vào tín hiệu đó. Chỉ so sánh khi cùng pool và cùng K.</>}><div className="comparison-signal-list">{result.signals.map((item) => <div key={item.signal}><strong>{item.signal}</strong><PairBars baseline={item.baseline_mean} target={item.target_mean} format={score} /><small>{item.baseline_available} / {result.top_k} · {item.target_available} / {result.top_k} có dữ liệu</small></div>)}</div></Chart>
      <Chart title="Giá trị tổng hợp của batch" help={<><strong>Đo gì:</strong> trung bình tổ hợp U/N/R theo trọng số chẩn đoán của Random. Điểm cao hơn thường tốt hơn cho tín hiệu tổng hợp này. {result.posthoc_value_is_selection_objective_for_target && " Hybrid có thể tối ưu chính tổ hợp U/N/R này, nên biểu đồ này là bằng chứng hỗ trợ hành vi của strategy, không phải một phép đánh giá hoàn toàn độc lập. Hãy xem thêm Capture Rate, Diversity và Overlap."}</>}><PairBars baseline={result.posthoc_batch_value.baseline} target={result.posthoc_batch_value.target} format={score} /></Chart>
      <Chart title="Phân phối giá trị" help={<><strong>Đo gì:</strong> min, Q1, median, Q3, max của giá trị post-hoc. Vị trí cao hơn thường phản ánh giá trị tổng hợp cao hơn; vẫn nên đọc cùng Capture Rate và Diversity.</>} wide><Boxplot baseline={result.value_distribution_baseline} target={result.value_distribution_target} label="Phân phối giá trị Random và target" /></Chart>
      <Chart title="Tỷ lệ bắt được frame giá trị cao" help={<><strong>Đo gì:</strong> phần top 20% của toàn candidate pool được mỗi strategy chọn. Cao hơn thường tốt hơn nếu mục tiêu là thu hồi frame khó, mới hoặc hiếm; đây là so sánh trực tiếp vì dùng chung pool và K.</>}><div className="comparison-capture-list">{result.high_value_capture.map((item) => <div key={item.signal}><strong>High-{item.signal}</strong>{item.available ? <PairBars baseline={item.baseline_capture_rate} target={item.target_capture_rate} format={percent} /> : <span>Không có dữ liệu</span>}</div>)}</div></Chart>
      <Chart title="Độ đa dạng của batch" help={<><strong>Đo gì:</strong> mean nearest-neighbor cosine distance của embedding trong cùng batch. Cao hơn thường tốt hơn: batch ít dư thừa và đa dạng hơn. Đây là metric coverage/diversity, không đo mức khó của model.</>}><PairBars baseline={result.diversity.baseline} target={result.diversity.target} /><small>Mean nearest-neighbor cosine distance</small></Chart>
      <Chart title="Mức độ trùng nhau giữa hai strategy" help={<><strong>Đo gì:</strong> số frame Random-only, shared và target-only; Jaccard là phần giao trên phần hợp. Không có hướng tốt/xấu tuyệt đối: overlap thấp nghĩa là quyết định khác nhau, overlap cao nghĩa là đồng thuận nhiều hơn.</>} wide><div className="comparison-overlap" role="img" aria-label={`Random only ${result.overlap.baseline_only_count}, shared ${result.overlap.shared_count}, target only ${result.overlap.target_only_count}`}><span className="comparison-series-baseline" style={{ flex: result.overlap.baseline_only_count }}>Random only {result.overlap.baseline_only_count}</span><span className="comparison-series-shared" style={{ flex: result.overlap.shared_count }}>Shared {result.overlap.shared_count}</span><span className="comparison-series-target" style={{ flex: result.overlap.target_only_count }}>{targetName} only {result.overlap.target_only_count}</span></div><p>Jaccard = {percent(result.overlap.jaccard)}</p></Chart>
      {result.target_strategy === "uncertainty" && result.model_risk_distribution_baseline && result.model_risk_distribution_target && <Chart title="Phân phối Model Risk" help={<><strong>Đo gì:</strong> phân phối U của các frame được chọn. Cao hơn nghĩa là batch tập trung nhiều hơn vào các frame model không chắc chắn hoặc khó xử lý; đây là metric trực tiếp nhất để kiểm tra Uncertainty có ưu tiên U.</>} wide><Boxplot baseline={result.model_risk_distribution_baseline} target={result.model_risk_distribution_target} label="Phân phối Model Risk Random và Uncertainty" /></Chart>}
    </div>
    <table className="comparison-metric-table"><thead><tr><th>CHỈ SỐ</th><th>Random</th><th>{targetName}</th><th>Δ</th></tr></thead><tbody>{result.signals.map((item) => <tr key={item.signal}><th>{item.signal} mean</th><td>{score(item.baseline_mean)}</td><td>{score(item.target_mean)}</td><td>{item.target_mean === null || item.baseline_mean === null ? "—" : `${item.target_mean >= item.baseline_mean ? "+" : ""}${((item.target_mean - item.baseline_mean) * 100).toFixed(1)}`}</td></tr>)}<MetricRow name="Batch value" value={result.posthoc_batch_value} /><MetricRow name="Diversity" value={result.diversity} />{result.high_value_capture.map((item) => <tr key={`row-${item.signal}`}><th>High-{item.signal} capture</th><td>{percent(item.baseline_capture_rate)}</td><td>{percent(item.target_capture_rate)}</td><td>{item.baseline_capture_rate === null || item.target_capture_rate === null ? "—" : delta(item.target_capture_rate - item.baseline_capture_rate, true)}</td></tr>)}<tr><th>Shared frames</th><td colSpan={3}>{result.overlap.shared_count} / {result.top_k} · Jaccard {percent(result.overlap.jaccard)}</td></tr></tbody></table>
  </div>;
}
