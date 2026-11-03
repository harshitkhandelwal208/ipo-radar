import { useEffect, useState } from "react";
import { api, type Doctor, type Meta } from "../lib/api";
import { istClock } from "../lib/format";
import { CopyButton, ErrorNote, LoadingLine } from "./ui";

const COMMANDS = [
  ["ipo fetch --no-alerts", "Refresh every live source and print the dashboard."],
  ["ipo live", "Dashboard from cache; hits the network only when older than five minutes."],
  ['ipo show "Maxwell"', "Full profile for one issue, by name or symbol."],
  ["ipo history --market in_sme --sort gain", "Browse 4,933 past IPOs with filters and sorting."],
  ["ipo doctor", "Check packages, data files, model and live sources."],
  ["ipo alerts setup", "Create an ntfy topic and print phone subscription steps."],
  ["ipo alerts install-timer", "Run the alert cycle every 15 minutes with systemd."],
];

export function SystemView() {
  const [doctor, setDoctor] = useState<Doctor | null>(null);
  const [meta, setMeta] = useState<Meta | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [checkedAt, setCheckedAt] = useState<Date | null>(null);
  const [reloadKey, setReloadKey] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    Promise.all([api.doctor(controller.signal), api.meta(controller.signal)])
      .then(([doctorResult, metaResult]) => {
        if (controller.signal.aborted) return;
        setDoctor(doctorResult);
        setMeta(metaResult);
        setCheckedAt(new Date());
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : "System check failed");
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [reloadKey]);

  const checks = doctor?.checks ?? [];
  const counts = {
    ok: checks.filter((check) => check.result === "ok").length,
    warn: checks.filter((check) => check.result === "warn").length,
    fail: checks.filter((check) => check.result === "fail").length,
    optional: checks.filter((check) => check.result === "optional").length,
  };

  return (
    <section className="system" aria-label="System check">
      <div className="system-head">
        <div>
          <p className="system-kicker">Installation / diagnostics</p>
          <h2 className={`system-hero ${doctor && !doctor.ok ? "neg" : ""}`}>
            {loading
              ? "READING SYSTEM"
              : doctor?.ok
                ? "ALL REQUIRED CHECKS PASS"
                : doctor
                  ? "CHECKS NEED ATTENTION"
                  : "SYSTEM UNAVAILABLE"}
          </h2>
          <p className="system-sub">
            {checkedAt ? `Checked ${istClock(checkedAt)}` : "Running checks"} · Python · data · model · live sources ·
            alerts
          </p>
        </div>
        <button type="button" className="button" onClick={() => setReloadKey((value) => value + 1)} disabled={loading}>
          {loading ? "Checking…" : "Re-check"}
        </button>
      </div>

      {error ? (
        <ErrorNote title="System check failed" message={error} hint="Run `ipo doctor` in a terminal for the full output." />
      ) : null}

      {loading && !doctor ? <LoadingLine label="Running ipo doctor" /> : null}

      {doctor ? (
        <>
          <div className="system-counts">
            {[
              ["Ok", counts.ok, "ok"],
              ["Warn", counts.warn, "warn"],
              ["Fail", counts.fail, "fail"],
              ["Optional", counts.optional, "optional"],
            ].map(([label, value, tone]) => (
              <div className="system-count" key={String(label)}>
                <span className="tick-label">{label}</span>
                <strong className={`tick-value ${tone === "fail" && Number(value) ? "neg" : ""}`}>
                  {String(value).padStart(2, "0")}
                </strong>
              </div>
            ))}
          </div>

          <div className="table-wrap">
            <table className="ipo-table check-table">
              <thead>
                <tr>
                  <th>Result</th>
                  <th>Check</th>
                  <th>Detail</th>
                  <th>Fix</th>
                </tr>
              </thead>
              <tbody>
                {checks.map((check) => (
                  <tr key={check.name}>
                    <td>
                      <span className={`result result-${check.result}`}>{check.result.toUpperCase()}</span>
                    </td>
                    <td className="check-name">{check.name}</td>
                    <td className="check-detail">{check.detail || "—"}</td>
                    <td className="check-fix">{check.fix || "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      ) : null}

      <section className="system-section">
        <div className="sec-head">
          <span>
            <em>01</em> Terminal commands
          </span>
          <span className="sec-right">Click copy</span>
        </div>
        <ul className="command-list">
          {COMMANDS.map(([command, description]) => (
            <li key={command}>
              <code>{command}</code>
              <span>{description}</span>
              <CopyButton text={command} />
            </li>
          ))}
        </ul>
      </section>

      <section className="system-section">
        <div className="sec-head">
          <span>
            <em>02</em> Paths
          </span>
        </div>
        {meta ? (
          <dl className="paths">
            {[
              ["Repository", meta.repo],
              ["CLI", meta.bin],
              ["Config", meta.config],
            ].map(([label, value]) => (
              <div key={label}>
                <dt>{label}</dt>
                <dd>
                  <code>{value}</code>
                  <CopyButton text={value} />
                </dd>
              </div>
            ))}
          </dl>
        ) : (
          <p className="muted-line">Paths unavailable.</p>
        )}
      </section>

      <p className="system-foot">
        This interface reads the same JSON the CLI prints. It never places orders, never changes alert settings, and
        never writes to the history table.
      </p>
    </section>
  );
}
