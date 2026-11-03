import { useEffect, useState, type ReactNode } from "react";
import { pct, statusLabel } from "../lib/format";

export function StatusMark({ status }: { status: string }) {
  const filled = status === "open" || status === "listing_today" || status === "listed";
  return (
    <span className={`status status-${status}`}>
      <span className="status-glyph" aria-hidden="true">
        {filled ? "■" : "□"}
      </span>
      {statusLabel(status)}
    </span>
  );
}

export function SectionHead({
  index,
  title,
  right,
}: {
  index: string;
  title: string;
  right?: ReactNode;
}) {
  return (
    <div className="sec-head">
      <span>
        <em>{index}</em> {title}
      </span>
      {right ? <span className="sec-right">{right}</span> : null}
    </div>
  );
}

export function RangeGauge({
  p10,
  p50,
  p90,
}: {
  p10: number | null;
  p50: number | null;
  p90: number | null;
}) {
  if (p10 === null || p50 === null || p90 === null) return null;
  const low = Math.min(p10, 0) - 8;
  const high = Math.max(p90, 0) + 8;
  const span = high - low || 1;
  const at = (value: number) => `${((value - low) / span) * 100}%`;
  const bandLeft = Math.max(0, Math.min(100, ((p10 - low) / span) * 100));
  const bandRight = Math.max(0, Math.min(100, ((p90 - low) / span) * 100));

  return (
    <div className="gauge">
      <div className="gauge-track" aria-hidden="true">
        <span className="gauge-band" style={{ left: `${bandLeft}%`, width: `${bandRight - bandLeft}%` }} />
        <span className="gauge-zero" style={{ left: at(0) }} />
        <span className="gauge-p50" style={{ left: at(p50) }} />
      </div>
      <div className="gauge-labels">
        <span>P10 {pct(p10)}</span>
        <span className="gauge-p50-label">P50 {pct(p50)}</span>
        <span>P90 {pct(p90)}</span>
      </div>
    </div>
  );
}

async function writeClipboard(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    /* fall through to the textarea path */
  }
  try {
    const area = document.createElement("textarea");
    area.value = text;
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(area);
    return ok;
  } catch {
    return false;
  }
}

export function CopyButton({ text, label = "COPY" }: { text: string; label?: string }) {
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!copied) return;
    const timer = window.setTimeout(() => setCopied(false), 1400);
    return () => window.clearTimeout(timer);
  }, [copied]);

  return (
    <button
      type="button"
      className="copy"
      onClick={() => {
        void writeClipboard(text).then((ok) => setCopied(ok));
      }}
    >
      {copied ? "COPIED" : label}
    </button>
  );
}

export function LoadingLine({ label }: { label: string }) {
  return (
    <p className="loading" role="status">
      <span className="loading-cursor" aria-hidden="true" />
      {label}
    </p>
  );
}

export function ErrorNote({ title, message, hint }: { title: string; message: string; hint?: string }) {
  return (
    <div className="error-note" role="alert">
      <p className="error-title">{title}</p>
      <p className="error-message">{message}</p>
      {hint ? <p className="error-hint">{hint}</p> : null}
    </div>
  );
}

export function EmptyState({ children }: { children: ReactNode }) {
  return <p className="empty">{children}</p>;
}
