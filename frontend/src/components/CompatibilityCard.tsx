import type { DatasetIndexResponse } from "../types/api";

const fields = ["image_uri", "frame_id", "scene", "timestamp", "camera_channel"];
export function CompatibilityCard({ result }: { result: DatasetIndexResponse }) {
  return <section className="card compatibility-card" aria-live="polite"><div className="card-heading"><div><h2>Dataset Compatibility</h2><p>Measured from validated frame data.</p></div><span className={`compatibility-level ${result.full_compatible ? "full" : "core"}`}>{result.full_compatible ? "FULL" : "CORE"}</span></div>
    <div className="compatibility-grid"><div><h3>✓ CORE Compatible</h3><p>Stable image references and frame identities are available.</p><Field name="image_uri" result={result} /><Field name="frame_id" result={result} /></div><div><h3>{result.full_compatible ? "✓ FULL Compatible" : "⚠ FULL Limited"}</h3><p>{result.full_compatible ? "Temporal filtering and scene-aware coverage are available." : "Optional metadata is incomplete; CORE remains valid."}</p><Field name="scene" result={result} /><Field name="timestamp" result={result} /><Field name="camera_channel" result={result} /></div></div>
    {result.limitations.length > 0 && <div className="limitations"><strong>Limited capabilities</strong>{result.limitations.map((item) => <p key={item}>⚠ {item}</p>)}</div>}
  </section>;
}
function Field({ name, result }: { name: string; result: DatasetIndexResponse }) { const value = result.field_availability[name]; return <p className={value?.available ? "available" : "unavailable"}>{value?.available ? "✓" : "○"} {name} · {value?.valid_frame_count ?? 0} valid frames</p>; }
