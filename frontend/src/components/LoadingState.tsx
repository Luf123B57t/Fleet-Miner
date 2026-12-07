export function LoadingState({ label = "Loading…" }: { label?: string }) { return <div className="state-card" role="status"><span className="spinner" />{label}</div>; }
