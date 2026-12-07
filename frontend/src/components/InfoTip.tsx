import { useEffect, useId, useRef, useState } from "react";
import { HelpModal } from "./help/HelpModal";
import { HELP_REGISTRY } from "./help/helpRegistry";

export function InfoTip({ topic, text, side = "top" }: { topic?: string; text?: string; side?: "top" | "bottom" }) {
  const [open, setOpen] = useState(false); const [modalOpen, setModalOpen] = useState(false);
  const ref = useRef<HTMLSpanElement>(null);
  const tooltipId = useId();
  const topicData = topic ? HELP_REGISTRY[topic] : undefined;
  const hint = text ?? topicData?.summary ?? "Xem hướng dẫn";
  useEffect(() => {
    const close = (event: MouseEvent) => { if (!ref.current?.contains(event.target as Node)) setOpen(false); };
    const escape = (event: KeyboardEvent) => { if (event.key === "Escape") setOpen(false); };
    document.addEventListener("mousedown", close); document.addEventListener("keydown", escape);
    return () => { document.removeEventListener("mousedown", close); document.removeEventListener("keydown", escape); };
  }, []);
  return <><span className="info-tip-wrap" ref={ref} onMouseEnter={() => setOpen(true)} onMouseLeave={() => setOpen(false)}><button type="button" className="info-tip" aria-label={topicData?.title ?? hint} aria-describedby={open && !modalOpen ? tooltipId : undefined} aria-expanded={modalOpen} onClick={() => { setModalOpen(true); setOpen(false); }} onFocus={() => setOpen(true)} onBlur={() => setOpen(false)}>?</button>{open && !modalOpen && <span id={tooltipId} className={`info-tip-popover ${side}`} role="tooltip">{hint}</span>}</span>{modalOpen && <HelpModal topicId={topic} customText={text} onClose={() => setModalOpen(false)} />}</>;
}
