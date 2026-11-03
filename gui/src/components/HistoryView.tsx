import { Fragment, useEffect, useState } from "react";
import { api, type HistoryRow } from "../lib/api";
import {
  count,
  crore,
  dateLong,
  dateShort,
  marketLabel,
  millionToCrore,
  pct,
  rupees,
  times,
} from "../lib/format";
import { CopyButton, EmptyState, ErrorNote, LoadingLine } from "./ui";

const MARKETS = [
  { id: "all", label: "All" },
  { id: "in_main", label: "Main" },
  { id: "in_sme", label: "SME" },
  { id: "us", label: "US" },
  { id: "hk", label: "HK" },
  { id: "other", label: "Other" },
];

const SORTS = [
  { id: "date", label: "Date" },
  { id: "gain", label: "Gain" },
  { id: "subscription", label: "Sub" },
  { id: "size", label: "Size" },
  { id: "name", label: "Name" },
];

function tone(value: number | null): string {
  if (value === null) return "muted";
  return value > 0 ? "pos" : value < 0 ? "neg" : "";
}

export function HistoryView() {
  const [market, setMarket] = useState("all");
  const [sort, setSort] = useState("date");
  const [search, setSearch] = useState("");
  const [debounced, setDebounced] = useState("");
  const [limit, setLimit] = useState(100);
  const [rows, setRows] = useState<HistoryRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [expanded, setExpanded] = useState<string | null>(null);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      setDebounced(search.trim());
      setLimit(100);
    }, 250);
    return () => window.clearTimeout(timer);
  }, [search]);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    api
      .history({ market, sort, search: debounced, limit }, controller.signal)
      .then((result) => setRows(result.rows))
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : "History unavailable");
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [market, sort, debounced, limit]);

  const chooseMarket = (value: string) => {
    setMarket(value);
    setLimit(100);
  };

  const chooseSort = (value: string) => {
    setSort(value);
    setLimit(100);
  };

  return (
    <section className="history" aria-label="Past IPOs">
      <div className="history-controls">
        <label className="search history-search">
          <span className="sr-only">Search past IPOs</span>
          <input
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            placeholder="Search company or symbol"
            type="search"
            spellCheck={false}
            autoComplete="off"
          />
        </label>

        <div className="seg">
          <span className="seg-label">Market</span>
          {MARKETS.map((item) => (
            <button
              key={item.id}
              type="button"
              className="seg-btn"
              aria-pressed={market === item.id}
              onClick={() => chooseMarket(item.id)}
            >
              {item.label}
            </button>
          ))}
        </div>

        <div className="seg">
          <span className="seg-label">Sort</span>
          {SORTS.map((item) => (
            <button
              key={item.id}
              type="button"
              className="seg-btn"
              aria-pressed={sort === item.id}
              onClick={() => chooseSort(item.id)}
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>

      <div className="history-meta">
        <span>
          Showing {count(rows.length)}
          {rows.length === limit ? ` · limit ${count(limit)}` : ""}
        </span>
        <span>
          {market === "all" ? "All markets" : marketLabel(market.toUpperCase())} · sorted by {sort}
        </span>
      </div>

      {error ? (
        <ErrorNote title="History unavailable" message={error} hint="Run `ipo doctor` to check the history table." />
      ) : null}

      <p className="history-swipe">Swipe the table for sub, GMP and gains →</p>

      <div className="table-wrap history-table-wrap">
        <table className="ipo-table history-table">
          <thead>
            <tr>
              <th>Opened</th>
              <th>Company</th>
              <th>Market</th>
              <th className="th-right">Size</th>
              <th className="th-right">Sub</th>
              <th className="th-right">GMP</th>
              <th className="th-right">Open gain</th>
              <th className="th-right">Close gain</th>
            </tr>
          </thead>
          <tbody>
            {loading && !rows.length ? (
              <tr>
                <td colSpan={8} className="table-state">
                  <LoadingLine label="Reading the history table" />
                </td>
              </tr>
            ) : null}

            {!loading && !error && !rows.length ? (
              <tr>
                <td colSpan={8} className="table-state">
                  <EmptyState>No past IPOs match this search.</EmptyState>
                </td>
              </tr>
            ) : null}

            {rows.map((row) => (
              <Fragment key={row.ipo_id}>
                <tr
                  className={expanded === row.ipo_id ? "selected" : undefined}
                  aria-selected={expanded === row.ipo_id}
                  tabIndex={0}
                  onClick={() => setExpanded(expanded === row.ipo_id ? null : row.ipo_id)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" || event.key === " ") {
                      event.preventDefault();
                      setExpanded(expanded === row.ipo_id ? null : row.ipo_id);
                    }
                  }}
                >
                  <td className="cell-window">{dateShort(row.open_date, true)}</td>
                  <td className="cell-company">
                    <span className="company-name">{row.company}</span>
                    <span className="company-meta">
                      {row.symbol || "No symbol"} · {row.exchange || "—"}
                    </span>
                  </td>
                  <td className="cell-market">{marketLabel(row.market)}</td>
                  <td className="num">{millionToCrore(row.issue_size_m)}</td>
                  <td className="num">{times(row.sub_total)}</td>
                  <td className={`num ${tone(row.gmp_pct_last)}`}>{pct(row.gmp_pct_last)}</td>
                  <td className={`num ${tone(row.list_open_gain_pct)}`}>{pct(row.list_open_gain_pct)}</td>
                  <td className={`num ${tone(row.list_close_gain_pct)}`}>{pct(row.list_close_gain_pct)}</td>
                </tr>

                {expanded === row.ipo_id ? (
                  <tr className="expand-row">
                    <td colSpan={8}>
                      <div className="history-detail">
                        <div className="history-group">
                          <h3>Pricing</h3>
                          <dl>
                            <div>
                              <dt>Issue price</dt>
                              <dd>{rupees(row.issue_price)}</dd>
                            </div>
                            <div>
                              <dt>Band</dt>
                              <dd>
                                {row.price_low !== null && row.price_high !== null
                                  ? `${rupees(row.price_low)}–${rupees(row.price_high)}`
                                  : "—"}
                              </dd>
                            </div>
                            <div>
                              <dt>Lot</dt>
                              <dd>{row.lot_size !== null ? `${count(row.lot_size)} sh` : "—"}</dd>
                            </div>
                            <div>
                              <dt>Issue size</dt>
                              <dd>{crore(row.issue_size_m !== null ? row.issue_size_m / 10 : null, 0)}</dd>
                            </div>
                            <div>
                              <dt>Fresh / OFS</dt>
                              <dd>
                                {row.fresh_issue_pct !== null ? `${row.fresh_issue_pct.toFixed(0)}%` : "—"} /{" "}
                                {row.ofs_pct !== null ? `${row.ofs_pct.toFixed(0)}%` : "—"}
                              </dd>
                            </div>
                          </dl>
                        </div>

                        <div className="history-group">
                          <h3>Timeline</h3>
                          <dl>
                            <div>
                              <dt>Open</dt>
                              <dd>{dateLong(row.open_date)}</dd>
                            </div>
                            <div>
                              <dt>Close</dt>
                              <dd>{dateLong(row.close_date)}</dd>
                            </div>
                            <div>
                              <dt>Listing</dt>
                              <dd>{dateLong(row.listing_date)}</dd>
                            </div>
                          </dl>
                        </div>

                        <div className="history-group">
                          <h3>Demand</h3>
                          <dl>
                            {[
                              ["QIB", row.sub_qib],
                              ["NII", row.sub_nii],
                              ["Retail", row.sub_retail],
                              ["Total", row.sub_total],
                            ].map(([label, value]) => (
                              <div key={String(label)}>
                                <dt>{label}</dt>
                                <dd>{times(value as number | null)}</dd>
                              </div>
                            ))}
                          </dl>
                        </div>

                        <div className="history-group">
                          <h3>Performance</h3>
                          <dl>
                            <div>
                              <dt>GMP last</dt>
                              <dd>{pct(row.gmp_pct_last)}</dd>
                            </div>
                            <div>
                              <dt>Open gain</dt>
                              <dd className={tone(row.list_open_gain_pct)}>{pct(row.list_open_gain_pct)}</dd>
                            </div>
                            <div>
                              <dt>High / low</dt>
                              <dd>
                                {pct(row.list_high_gain_pct)} / {pct(row.list_low_gain_pct)}
                              </dd>
                            </div>
                            <div>
                              <dt>Close gain</dt>
                              <dd className={tone(row.list_close_gain_pct)}>{pct(row.list_close_gain_pct)}</dd>
                            </div>
                          </dl>
                        </div>

                        <div className="history-command">
                          <code>ipo show &quot;{row.company}&quot;</code>
                          <CopyButton text={`ipo show "${row.company}"`} />
                        </div>
                      </div>
                    </td>
                  </tr>
                ) : null}
              </Fragment>
            ))}
          </tbody>
        </table>
      </div>

      <div className="history-more">
        {loading && rows.length ? <LoadingLine label="Loading more rows" /> : null}
        {rows.length === limit && limit < 1000 ? (
          <button type="button" className="button" onClick={() => setLimit((value) => value + 100)}>
            Load 100 more
          </button>
        ) : null}
      </div>
    </section>
  );
}
