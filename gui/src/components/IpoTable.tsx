import type { Ipo } from "../lib/api";
import {
  dateShort,
  gmpPct,
  marketLabel,
  modelValue,
  pct,
  rupees,
  subTotal,
  times,
} from "../lib/format";
import { EmptyState, LoadingLine, StatusMark } from "./ui";

export type SortKey = "status" | "company" | "close" | "sub" | "gmp" | "p50";
export type SortState = { key: SortKey; dir: 1 | -1 };

function SortHeader({
  column,
  sort,
  onSort,
  align = "left",
  children,
}: {
  column: SortKey;
  sort: SortState;
  onSort: (key: SortKey) => void;
  align?: "left" | "right";
  children: string;
}) {
  const active = sort.key === column;
  return (
    <th className={`th-${align}`} aria-sort={active ? (sort.dir === 1 ? "ascending" : "descending") : "none"}>
      <button type="button" className={`sort-btn${active ? " active" : ""}`} onClick={() => onSort(column)}>
        {children}
        <span className="sort-arrow" aria-hidden="true">
          {active ? (sort.dir === 1 ? "↑" : "↓") : ""}
        </span>
      </button>
    </th>
  );
}

export function IpoTable({
  rows,
  selectedId,
  onSelect,
  sort,
  onSort,
  loading,
}: {
  rows: Ipo[];
  selectedId: string | null;
  onSelect: (id: string) => void;
  sort: SortState;
  onSort: (key: SortKey) => void;
  loading: boolean;
}) {
  return (
    <div className="table-wrap">
      <table className="ipo-table">
        <thead>
          <tr>
            <SortHeader column="company" sort={sort} onSort={onSort}>
              Company
            </SortHeader>
            <SortHeader column="close" sort={sort} onSort={onSort}>
              Window
            </SortHeader>
            <SortHeader column="sub" sort={sort} onSort={onSort} align="right">
              Sub
            </SortHeader>
            <SortHeader column="gmp" sort={sort} onSort={onSort} align="right">
              GMP
            </SortHeader>
            <SortHeader column="p50" sort={sort} onSort={onSort} align="right">
              P50
            </SortHeader>
            <th className="th-right">Flags</th>
          </tr>
        </thead>
        <tbody>
          {loading && !rows.length ? (
            <tr>
              <td colSpan={6} className="table-state">
                <LoadingLine label="Reading live feed" />
              </td>
            </tr>
          ) : null}

          {!loading && !rows.length ? (
            <tr>
              <td colSpan={6} className="table-state">
                <EmptyState>No issues match this filter.</EmptyState>
              </td>
            </tr>
          ) : null}

          {rows.map((ipo) => {
            const total = subTotal(ipo);
            const premium = ipo.gmp?.median ?? null;
            const premiumPct = gmpPct(ipo.gmp, ipo.issue);
            const estimate = modelValue(ipo.model);
            const flagCount = (ipo.flags?.length ?? 0) + (ipo.warnings?.length ?? 0);
            const selected = selectedId === ipo.ipo_id;
            return (
              <tr
                key={ipo.ipo_id}
                className={selected ? "selected" : undefined}
                aria-selected={selected}
                tabIndex={0}
                onClick={() => onSelect(ipo.ipo_id)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    onSelect(ipo.ipo_id);
                  }
                }}
              >
                <td className="cell-company">
                  <span className="company-line">
                    <StatusMark status={ipo.status} />
                    <span className="company-name">{ipo.company}</span>
                  </span>
                  <span className="company-meta">
                    {ipo.symbol || "No symbol"} · {marketLabel(ipo.market)} · {ipo.segment}
                  </span>
                </td>
                <td className="cell-window">
                  <span className="window-line">
                    {dateShort(ipo.timeline.opens)} → {dateShort(ipo.timeline.closes)}
                  </span>
                  <span className="meta-line">{ipo.timeline.phase}</span>
                </td>
                <td className="num">
                  <span className="num-main">{times(total)}</span>
                  <span className="meta-line">total</span>
                </td>
                <td className="num">
                  <span className={`num-main ${premium === null ? "muted" : premium > 0 ? "pos" : premium < 0 ? "neg" : ""}`}>
                    {premium === null ? "—" : rupees(premium, true)}
                  </span>
                  <span className={`meta-line ${premiumPct !== null && premiumPct > 0 ? "pos" : ""}`}>
                    {premiumPct === null ? "no reading" : pct(premiumPct)}
                  </span>
                </td>
                <td className="num">
                  <span className={`num-main ${estimate === null ? "muted" : estimate > 0 ? "pos" : estimate < 0 ? "neg" : ""}`}>
                    {estimate === null ? "—" : pct(estimate)}
                  </span>
                  <span className="meta-line">{estimate === null ? "no model" : ipo.model?.used === false ? "median" : "model"}</span>
                </td>
                <td className="num">
                  <span className={`num-main ${flagCount ? "neg" : "muted"}`}>{flagCount ? `${flagCount}!` : "—"}</span>
                  <span className="meta-line">{flagCount === 1 ? "flag" : flagCount ? "flags" : "clean"}</span>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
