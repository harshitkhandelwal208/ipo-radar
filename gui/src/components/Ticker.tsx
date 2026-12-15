import type { Dashboard } from "../lib/api";
import { ageShort, dateShort, istTime, shortName, subTotal, times } from "../lib/format";

export function Ticker({ dashboard, now }: { dashboard: Dashboard | null; now: number }) {
  const ipos = dashboard?.ipos ?? [];
  const open = ipos.filter((ipo) => ipo.status === "open");
  const main = open.filter((ipo) => ipo.market === "IN_MAIN").length;
  const sme = open.filter((ipo) => ipo.market === "IN_SME").length;

  const highest = open.reduce<{ value: number; company: string } | null>((best, ipo) => {
    const value = subTotal(ipo);
    if (value === null) return best;
    if (!best || value > best.value) return { value, company: ipo.company };
    return best;
  }, null);

  const today = ipos[0]?.timeline.today ?? null;
  const closes = open
    .map((ipo) => ipo.timeline.closes)
    .filter((value): value is string => value !== null && value !== undefined && (!today || value >= today))
    .sort();
  const nextClose = closes[0] ?? null;
  const closeCount = nextClose ? closes.filter((value) => value === nextClose).length : 0;

  const listingToday = ipos.filter((ipo) => ipo.status === "listing_today").length;

  return (
    <section className="ticker" aria-label="Market summary">
      <div className="tick">
        <span className="tick-label">Open now</span>
        <strong className="tick-value">{String(open.length).padStart(2, "0")}</strong>
        <span className="tick-detail">
          {main} main / {sme} SME
        </span>
      </div>

      <div className="tick">
        <span className="tick-label">Highest subscription</span>
        <strong className="tick-value">{highest ? times(highest.value) : "—"}</strong>
        <span className="tick-detail">{highest ? shortName(highest.company, 26) : "No open issue"}</span>
      </div>

      <div className="tick">
        <span className="tick-label">Next close</span>
        <strong className="tick-value">{nextClose ? (nextClose === today ? "TODAY" : dateShort(nextClose)) : "—"}</strong>
        <span className="tick-detail">
          {nextClose ? `${closeCount} issue${closeCount === 1 ? "" : "s"}` : "Nothing open"}
        </span>
      </div>

      <div className="tick">
        <span className="tick-label">{listingToday ? "Listing today" : "Feed age"}</span>
        <strong className="tick-value">
          {listingToday ? String(listingToday).padStart(2, "0") : dashboard ? ageShort(dashboard.fetched_at, now) : "—"}
        </strong>
        <span className="tick-detail">
          {dashboard
            ? `${istTime(dashboard.fetched_at)} · ${
                dashboard.cache?.stale || dashboard.mode === "stale_fallback"
                  ? "stale fallback"
                  : dashboard.mode === "refresh"
                    ? "just fetched"
                    : dashboard.mode === "snapshot"
                      ? "saved snapshot"
                      : "cache"
              }`
            : "No feed"}
        </span>
      </div>
    </section>
  );
}
