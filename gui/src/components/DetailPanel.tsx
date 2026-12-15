import { useEffect, useState } from "react";
import { api, type Ipo, type DemandTimeline } from "../lib/api";
import {
  count,
  crore,
  dateLong,
  dateShort,
  driverLabel,
  istTime,
  marketLabel,
  modelValue,
  pct,
  pctAbs,
  rupees,
  times,
} from "../lib/format";
import {
  CopyButton,
  EmptyState,
  RangeGauge,
  SectionHead,
  StatusMark,
} from "./ui";

function points(value: number): string {
  return `${value > 0 ? "+" : ""}${value.toFixed(1).replace("-", "\u2212")}`;
}

export function DetailPanel({ ipo }: { ipo: Ipo | null }) {
  const [demand, setDemand] = useState<DemandTimeline | null>(null);
  const [demandError, setDemandError] = useState<string | null>(null);
  useEffect(() => {
    setDemand(null); setDemandError(null);
    if (!ipo) return;
    const controller = new AbortController();
    api.timeline(ipo.ipo_id, controller.signal).then(setDemand).catch((error: Error) => {
      if (!controller.signal.aborted) setDemandError(error.message);
    });
    return () => controller.abort();
  }, [ipo?.ipo_id]);
  if (!ipo) {
    return (
      <aside className="detail" aria-label="Issue detail">
        <EmptyState>Select an issue to read its profile.</EmptyState>
      </aside>
    );
  }

  const estimate = modelValue(ipo.model);
  const latestSub = ipo.subs.find((sub) => sub.fetched_at)?.fetched_at ?? null;
  const caveats = ipo.model?.caveats ?? [];
  const drivers = (ipo.model?.drivers ?? []).slice(0, 4);
  const flags = ipo.flags ?? [];
  const warnings = ipo.warnings ?? [];

  const priceBand =
    ipo.issue.price_low !== null && ipo.issue.price_high !== null
      ? `${rupees(ipo.issue.price_low)}–${rupees(ipo.issue.price_high)}`
      : "—";

  const facts: [string, string][] = [
    ["Price band", priceBand],
    ["Lot size", ipo.issue.lot_size !== null ? `${count(ipo.issue.lot_size)} sh` : "—"],
    ["Min retail", rupees(ipo.issue.min_retail)],
    ["Issue size", crore(ipo.issue.size_cr)],
    ["Fresh / OFS", `${pctAbs(ipo.issue.fresh_pct)} / ${pctAbs(ipo.issue.ofs_pct)}`],
    ["Listing", dateLong(ipo.timeline.listing)],
  ];

  return (
    <aside className="detail" aria-label="Issue detail">
      <div className="detail-head">
        <div className="detail-kicker">
          <span>Issue profile</span>
          <span>{marketLabel(ipo.market)}</span>
        </div>
        <h2 className="detail-company">{ipo.company}</h2>
        <div className="detail-sub">
          <span>{ipo.symbol || "No symbol"}</span>
          <span aria-hidden="true">·</span>
          <span>{ipo.segment}</span>
          <span aria-hidden="true">·</span>
          <StatusMark status={ipo.status} />
        </div>
        <p className="detail-phase">{ipo.timeline.phase}</p>
      </div>

      <div className="dates">
        {[
          ["Open", ipo.timeline.opens],
          ["Close", ipo.timeline.closes],
          ["Allotment", ipo.timeline.allotment],
          ["Listing", ipo.timeline.listing],
        ].map(([label, value]) => (
          <div key={label}>
            <span className="date-label">{label}</span>
            <span className={`date-value ${value ? "" : "muted"}`}>{dateShort(value)}</span>
          </div>
        ))}
      </div>

      <SectionHead index="01" title="Issue terms" />
      <dl className="facts">
        {facts.map(([label, value]) => (
          <div key={label}>
            <dt>{label}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>

      <SectionHead
        index="02"
        title="Listing-gain model"
        right={ipo.model?.version ? `V ${ipo.model.version}` : undefined}
      />
      {estimate === null ? (
        <p className="muted-line">No model view for this issue.</p>
      ) : (
        <>
          <div className="estimate">
            <strong className={`estimate-big ${estimate > 0 ? "pos" : estimate < 0 ? "neg" : ""}`}>
              {pct(estimate)}
            </strong>
            <span className="estimate-label">
              P50
              <br />
              open gain
            </span>
          </div>
          <RangeGauge p10={ipo.model?.p10 ?? null} p50={ipo.model?.p50 ?? null} p90={ipo.model?.p90 ?? null} />

          <dl className="model-stats">
            <div>
              <dt>P(opens above issue)</dt>
              <dd>{ipo.model?.p_positive !== null && ipo.model?.p_positive !== undefined ? `${Math.round(ipo.model.p_positive * 100)}%` : "—"}</dd>
            </div>
            <div>
              <dt>Close-day P50</dt>
              <dd>{pct(ipo.model?.close_p50)}</dd>
            </div>
            <div>
              <dt>Stage</dt>
              <dd>{ipo.model?.as_of ? ipo.model.as_of.replace(/_/g, " ").toUpperCase() : "—"}</dd>
            </div>
          </dl>

          {ipo.model?.reason ? <p className="note warn-text">{ipo.model.reason}.</p> : null}
          {ipo.model?.reliable === false ? <p className="note warn-text">Model flags this estimate as unreliable.</p> : null}

          {drivers.length ? (
            <div className="drivers">
              <span className="drivers-label">Drivers</span>
              {drivers.map(([key, value]) => (
                <span className="driver" key={key}>
                  {driverLabel(key)} <b>{points(value)}</b>
                </span>
              ))}
            </div>
          ) : null}

          {caveats.length ? (
            <details className="caveats">
              <summary>
                Caveats <span>({caveats.length})</span>
              </summary>
              <ul>
                {caveats.map((caveat) => (
                  <li key={caveat}>{caveat}</li>
                ))}
              </ul>
            </details>
          ) : null}
        </>
      )}

      <SectionHead
        index="03"
        title="Subscription"
        right={latestSub ? `AS OF ${istTime(latestSub)}` : undefined}
      />
      <table className="mini">
        <thead>
          <tr>
            <th>Category</th>
            <th className="num">Now</th>
            <th className="num">D1</th>
            <th className="num">D2</th>
            <th className="num">D3</th>
            <th className="num">Pctl</th>
          </tr>
        </thead>
        <tbody>
          {ipo.subs.map((sub) => (
            <tr key={sub.key} className={sub.key === "sub_total" ? "row-total" : undefined}>
              <td>{sub.label}</td>
              <td className="num">{times(sub.now)}</td>
              {[0, 1, 2].map((index) => (
                <td className="num muted" key={index}>
                  {times(sub.days[index])}
                </td>
              ))}
              <td className="num" title={sub.pctile_n ? `${sub.pctile_n} past IPOs` : undefined}>
                {sub.pctile !== null && sub.pctile !== undefined ? `p${sub.pctile}` : "—"}
              </td>
            </tr>
          ))}
        </tbody>
      </table>

      <SectionHead index="03a" title="Demand timeline" />
      <p className="note">Stored category observations. Velocity suppressed until comparable regular session intervals are established. Missing readings stay missing.</p>
      {demandError ? <p className="note warn-text">Timeline unavailable: {demandError}</p> : !demand ? <p className="muted-line">Loading stored readings…</p> : <>
        <p className="note">{demand.source} · {demand.stale ? "stale cache" : "cache available"} · {demand.coverage_gaps.length} recorded gaps. Unrecorded intervals are not proof of complete coverage.</p>
        {!demand.readings.length ? <p className="muted-line">No stored readings; category history unavailable.</p> : <table className="mini"><thead><tr><th>Category / session</th><th>Reading</th><th>Age / source</th></tr></thead><tbody>
          {demand.readings.slice(-24).map((row, index) => <tr key={index}>
            <td>{row.category}<br />{row.session_ist}<br />{row.observed_at_utc ?? "Unknown time"}</td>
            <td>{row.missing ? "Missing" : `${row.value ?? "—"}${row.unit ?? ""}`}<br />Change: {row.change === null ? "Unavailable" : row.change.toFixed(2)}</td>
            <td>{row.age_seconds === null ? "Unknown age" : `${Math.round(row.age_seconds / 60)} min`}<br />{row.provider}</td>
          </tr>)}
        </tbody></table>}
      </>}
      <SectionHead index="03b" title="Historical peers · not a forecast" />
      {ipo.historical_peers ? <>
        <p className="note">{ipo.historical_peers.stage} · {ipo.historical_peers.count} matches (minimum {ipo.historical_peers.minimum_matches}). {ipo.historical_peers.criteria}</p>
        <p className="note">{ipo.historical_peers.reason}</p>
        {ipo.historical_peers.distribution ? <p className="note">Past listing-open returns: {Object.entries(ipo.historical_peers.distribution).map(([key, value]) => `${key}: ${value.toFixed(1)}%`).join(" · ")}. Negative outcomes: {ipo.historical_peers.negative_count} ({ipo.historical_peers.negative_pct?.toFixed(1)}%). {ipo.historical_peers.subscription_percentile !== null ? `Completed-session total subscription p${ipo.historical_peers.subscription_percentile}.` : "No comparable target subscription reading."}</p> : null}
      </> : <p className="muted-line">Historical comparison unavailable.</p>}

      <SectionHead index="04" title="Risk flags" right={`${flags.length + warnings.length}`} />
      {flags.length || warnings.length ? (
        <ul className="flags">
          {flags.map((flag) => (
            <li className={`flag flag-${flag.level}`} key={`${flag.label}-${flag.text}`}>
              <span className="flag-mark" aria-hidden="true">
                ■
              </span>
              <span>
                <b>{flag.label}</b>
                <br />
                {flag.text}
              </span>
            </li>
          ))}
          {warnings.map((warning) => (
            <li className="flag flag-warn" key={warning}>
              <span className="flag-mark" aria-hidden="true">
                ■
              </span>
              <span>{warning}</span>
            </li>
          ))}
        </ul>
      ) : (
        <p className="muted-line">No flags reported.</p>
      )}

      <SectionHead index="05" title="Read-out" />
      <p className="readout">{ipo.summary}</p>

      <div className="cmd">
        <code>ipo show &quot;{ipo.ipo_id}&quot;</code>
        <CopyButton text={`ipo show "${ipo.ipo_id}"`} />
      </div>
    </aside>
  );
}
