import { scoreLevel, scoreTo100 } from "./reviewPresentation";

export function SignalMeter({ label, value, unavailable, helper }: { label: string; value: number | null; unavailable?: string; helper?: string }) {
  const score = scoreTo100(value);
  if (score === null) return <div className="review-signal-row"><div><strong>{label}</strong>{helper && <small title={helper}>ⓘ</small>}</div><span>{unavailable ?? "Không sử dụng"}</span></div>;
  return <div className="review-signal-row"><div className="review-signal-label"><strong>{label}</strong>{helper && <small title={helper}>ⓘ</small>}<div className="review-signal-meter" role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={score}><i className="review-signal-fill" style={{ width: `${score}%` }} /></div></div><span><b>{score} / 100</b><small>{scoreLevel(value)}</small></span></div>;
}
