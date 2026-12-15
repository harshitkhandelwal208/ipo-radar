import { ageShort, istTime } from "../lib/format";

export type View = "monitor" | "history" | "system";

const TABS: { id: View; label: string }[] = [
  { id: "monitor", label: "Monitor" },
  { id: "history", label: "History" },
  { id: "system", label: "System" },
];

export function Nav({
  view,
  onChange,
  monitorCount,
  refreshing,
  onRefresh,
  fetchedAt,
  now,
}: {
  view: View;
  onChange: (view: View) => void;
  monitorCount: number | null;
  refreshing: boolean;
  onRefresh: () => void;
  fetchedAt: string | null;
  now: number;
}) {
  return (
    <nav className="nav" aria-label="Views">
      <div className="tabs" role="tablist" aria-label="IPO Radar views">
        {TABS.map((tab) => (
          <button
            key={tab.id}
            type="button"
            role="tab"
            aria-selected={view === tab.id}
            className="tab"
            onClick={() => onChange(tab.id)}
          >
            {tab.label}
            {tab.id === "monitor" && monitorCount !== null ? (
              <span className="tab-count">{monitorCount}</span>
            ) : null}
          </button>
        ))}
      </div>

      <div className="nav-actions">
        {fetchedAt ? (
          <span className="cache">
            Cache {ageShort(fetchedAt, now)} · {istTime(fetchedAt)}
          </span>
        ) : (
          <span className="cache">No cache</span>
        )}
        <button type="button" className="button" onClick={onRefresh} disabled={refreshing}>
          {refreshing ? "Fetching…" : "Fetch live"}
        </button>
      </div>
    </nav>
  );
}
