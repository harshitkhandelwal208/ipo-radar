import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, type Dashboard, type Ipo } from "./lib/api";
import { gmpPct, modelValue, statusRank, subTotal } from "./lib/format";
import { DetailPanel } from "./components/DetailPanel";
import { FilterRail } from "./components/FilterRail";
import { HistoryView } from "./components/HistoryView";
import { IpoTable, type SortKey, type SortState } from "./components/IpoTable";
import { Masthead } from "./components/Masthead";
import { Nav, type View } from "./components/Nav";
import { SystemView } from "./components/SystemView";
import { Ticker } from "./components/Ticker";
import { ErrorNote } from "./components/ui";

function compareText(a: string | null, b: string | null): number {
  if (a === null && b === null) return 0;
  if (a === null) return 1;
  if (b === null) return -1;
  return a.localeCompare(b);
}

function compareNumber(a: number | null, b: number | null): number {
  if (a === null && b === null) return 0;
  if (a === null) return 1;
  if (b === null) return -1;
  return a - b;
}

function messageOf(reason: unknown): string {
  return reason instanceof Error ? reason.message : "Unexpected error";
}

export default function App() {
  const [view, setView] = useState<View>("monitor");
  const [dashboard, setDashboard] = useState<Dashboard | null>(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [dashError, setDashError] = useState<string | null>(null);
  const [statusFilter, setStatusFilter] = useState("all");
  const [marketFilter, setMarketFilter] = useState("all");
  const [query, setQuery] = useState("");
  const [sort, setSort] = useState<SortState>({ key: "status", dir: 1 });
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [now, setNow] = useState(() => Date.now());
  const searchRef = useRef<HTMLInputElement | null>(null);

  const loadDashboard = useCallback(async (refresh: boolean) => {
    if (refresh) setRefreshing(true);
    else setLoading(true);
    setDashError(null);
    try {
      const data = await api.dashboard(refresh);
      setDashboard(data);
    } catch (reason) {
      setDashError(messageOf(reason));
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void loadDashboard(false);
  }, [loadDashboard]);

  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 30_000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target;
      if (event.key === "/" && !(target instanceof HTMLInputElement) && !(target instanceof HTMLTextAreaElement)) {
        event.preventDefault();
        setView("monitor");
        window.setTimeout(() => searchRef.current?.focus(), 0);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const ipos = dashboard?.ipos ?? [];

  const counts = useMemo(() => {
    const result: Record<string, number> = {
      all: ipos.length,
      open: 0,
      listing_today: 0,
      upcoming: 0,
      closed: 0,
      listed: 0,
    };
    for (const ipo of ipos) {
      if (result[ipo.status] !== undefined) result[ipo.status] += 1;
    }
    return result;
  }, [ipos]);

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase();
    const rows = ipos.filter((ipo) => {
      if (statusFilter !== "all" && ipo.status !== statusFilter) return false;
      if (marketFilter !== "all" && ipo.market !== marketFilter) return false;
      if (!needle) return true;
      return `${ipo.company} ${ipo.symbol} ${ipo.ipo_id}`.toLowerCase().includes(needle);
    });

    const value = (ipo: Ipo): number | null => {
      switch (sort.key) {
        case "sub":
          return subTotal(ipo);
        case "gmp":
          return gmpPct(ipo.gmp, ipo.issue);
        case "p50":
          return modelValue(ipo.model);
        default:
          return null;
      }
    };

    rows.sort((a, b) => {
      let result = 0;
      switch (sort.key) {
        case "company":
          result = compareText(a.company, b.company);
          break;
        case "close":
          result = compareText(a.timeline.closes, b.timeline.closes);
          break;
        case "sub":
        case "gmp":
        case "p50":
          result = compareNumber(value(a), value(b));
          break;
        case "status":
        default:
          result =
            statusRank(a.status) - statusRank(b.status) ||
            compareText(a.timeline.closes, b.timeline.closes) ||
            compareText(a.company, b.company);
          break;
      }
      return result * sort.dir;
    });
    return rows;
  }, [ipos, statusFilter, marketFilter, query, sort]);

  useEffect(() => {
    setSelectedId((current) => {
      if (!filtered.length) return null;
      if (current && filtered.some((ipo) => ipo.ipo_id === current)) return current;
      return filtered[0].ipo_id;
    });
  }, [filtered]);

  const onSort = (key: SortKey) => {
    setSort((current) =>
      current.key === key
        ? { key, dir: current.dir === 1 ? -1 : 1 }
        : { key, dir: key === "company" || key === "close" ? 1 : -1 },
    );
  };

  const selected = ipos.find((ipo) => ipo.ipo_id === selectedId) ?? null;
  const orderLabel =
    sort.key === "status"
      ? "status / next close"
      : `${sort.key === "p50" ? "model p50" : sort.key} ${sort.dir === 1 ? "ascending" : "descending"}`;

  return (
    <div className="app">
      <div className="strip">
        <span>Personal research terminal</span>
        <span>Not investment advice</span>
        <span>Model {dashboard?.model?.version || "—"}</span>
      </div>

      <div className="shell">
        <Masthead now={new Date(now)} />
        <Nav
          view={view}
          onChange={setView}
          monitorCount={dashboard ? ipos.length : null}
          refreshing={refreshing}
          onRefresh={() => void loadDashboard(true)}
          fetchedAt={dashboard?.fetched_at ?? null}
          now={now}
        />
        <Ticker dashboard={dashboard} now={now} />

        {view === "monitor" ? (
          <main className="monitor">
            <FilterRail
              status={statusFilter}
              onStatus={setStatusFilter}
              market={marketFilter}
              onMarket={setMarketFilter}
              query={query}
              onQuery={setQuery}
              counts={counts}
              sources={dashboard?.sources ?? []}
              inputRef={searchRef}
            />

            <section className="monitor-main" aria-label="Open issues">
              {dashError ? (
                <ErrorNote
                  title="Feed unavailable"
                  message={dashError}
                  hint="Showing the last cache if one exists. Run `ipo doctor` in a terminal."
                />
              ) : null}

              <div className="monitor-note">
                <span>Select a row for the full profile · press / to search</span>
                <span className="swipe-hint">Swipe the table for GMP, P50 and flags →</span>
                <span>
                  {filtered.length} shown · order {orderLabel}
                </span>
              </div>

              <IpoTable
                rows={filtered}
                selectedId={selectedId}
                onSelect={setSelectedId}
                sort={sort}
                onSort={onSort}
                loading={loading}
              />
            </section>

            <DetailPanel ipo={selected} />
          </main>
        ) : null}

        {view === "history" ? (
          <main className="main-solo">
            <HistoryView />
          </main>
        ) : null}

        {view === "system" ? (
          <main className="main-solo">
            <SystemView />
          </main>
        ) : null}

        <footer className="foot">
          <p>Estimates only — not investment advice. Grey-market data is unofficial and untimed.</p>
          <p>
            IPO Radar 0.1.0 · Model {dashboard?.model?.version || "—"} · Sources NSE / Chittorgarh / GMP
          </p>
        </footer>
      </div>
    </div>
  );
}
