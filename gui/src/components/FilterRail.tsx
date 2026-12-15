import type { RefObject } from "react";
import type { SourceState } from "../lib/api";

const STATUSES = [
  { id: "all", label: "All issues" },
  { id: "open", label: "Open" },
  { id: "listing_today", label: "Lists today" },
  { id: "upcoming", label: "Upcoming" },
  { id: "closed", label: "Closed" },
  { id: "listed", label: "Listed" },
];

const MARKETS = [
  { id: "all", label: "All markets" },
  { id: "IN_MAIN", label: "Mainboard" },
  { id: "IN_SME", label: "SME" },
];

export function FilterRail({
  status,
  onStatus,
  market,
  onMarket,
  query,
  onQuery,
  counts,
  sources,
  inputRef,
}: {
  status: string;
  onStatus: (value: string) => void;
  market: string;
  onMarket: (value: string) => void;
  query: string;
  onQuery: (value: string) => void;
  counts: Record<string, number>;
  sources: SourceState[];
  inputRef: RefObject<HTMLInputElement | null>;
}) {
  return (
    <aside className="rail" aria-label="Filters">
      <div className="rail-block">
        <h2>Search</h2>
        <label className="search">
          <span className="sr-only">Company name or symbol</span>
          <input
            ref={inputRef}
            value={query}
            onChange={(event) => onQuery(event.target.value)}
            placeholder="Company / symbol"
            type="search"
            spellCheck={false}
            autoComplete="off"
          />
          <kbd>/</kbd>
        </label>
      </div>

      <div className="rail-block">
        <h2>Status</h2>
        <div className="rail-list">
          {STATUSES.map((item) => (
            <button
              key={item.id}
              type="button"
              className="filter"
              aria-pressed={status === item.id}
              onClick={() => onStatus(item.id)}
            >
              <span>{item.label}</span>
              <span className="filter-count">{counts[item.id] ?? 0}</span>
            </button>
          ))}
        </div>
      </div>

      <div className="rail-block">
        <h2>Market</h2>
        <div className="rail-list">
          {MARKETS.map((item) => (
            <button
              key={item.id}
              type="button"
              className="filter"
              aria-pressed={market === item.id}
              onClick={() => onMarket(item.id)}
            >
              <span>{item.label}</span>
            </button>
          ))}
        </div>
      </div>

      <div className="rail-block rail-feed">
        <h2>Feed</h2>
        <ul className="feed-list">
          {sources.length ? (
            sources.map((source) => (
              <li key={source.name}>
                <span className={`feed-dot feed-${source.state}`} aria-hidden="true">
                  ■
                </span>
                <span className="feed-name">{source.name}</span>
                <span className="feed-state">{source.state}</span>
              </li>
            ))
          ) : (
            <li className="feed-empty">No feed yet</li>
          )}
        </ul>
      </div>
    </aside>
  );
}
