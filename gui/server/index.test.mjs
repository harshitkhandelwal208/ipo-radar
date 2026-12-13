import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import {
  CACHE_VERSION,
  createApp,
  isValidSnapshot,
  readSnapshot,
  scrubLegacyGmp,
  writeSnapshot,
} from "./index.mjs";

function withServer(app, fn) {
  return new Promise((resolve, reject) => {
    const server = http.createServer(app);
    server.listen(0, "127.0.0.1", async () => {
      const addr = server.address();
      const baseUrl = `http://127.0.0.1:${addr.port}`;
      try {
        await fn(baseUrl);
        server.close(() => resolve());
      } catch (err) {
        server.close(() => reject(err));
      }
    });
  });
}

test("readSnapshot invalidates legacy unversioned or GMP-bearing snapshots", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ipo-gui-test-"));
  const snapFile = path.join(dir, "dashboard.json");

  fs.writeFileSync(
    snapFile,
    JSON.stringify({
      fetched_at: "2026-10-15T12:00:00+05:30",
      sources: [
        { name: "nse", state: "ok", detail: "" },
        { name: "gmp", state: "ok", detail: "" },
      ],
      ipos: [{ ipo_id: "acme", gmp: { median: 50 }, model: { baseline_gmp_pct: 12 } }],
    }),
  );
  assert.equal(isValidSnapshot(JSON.parse(fs.readFileSync(snapFile, "utf8"))), false);
  assert.equal(readSnapshot(snapFile), null);

  fs.writeFileSync(
    snapFile,
    JSON.stringify({
      cache_version: 1,
      schema_version: 1,
      sources: [],
      ipos: [{ ipo_id: "acme" }],
    }),
  );
  assert.equal(readSnapshot(snapFile), null);

  const written = writeSnapshot(
    {
      fetched_at: "2026-10-15T12:00:00+05:30",
      sources: [{ name: "nse", state: "ok", detail: "" }],
      ipos: [{ ipo_id: "acme", model: { p50: 10.0 } }],
    },
    snapFile,
  );
  assert.equal(written.cache_version, CACHE_VERSION);
  assert.equal(written.schema_version, CACHE_VERSION);
  assert.ok(readSnapshot(snapFile));
});

test("GUI API endpoints invalidate legacy cache and strip GMP fields", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ipo-gui-api-"));
  const snapFile = path.join(dir, "dashboard.json");
  fs.writeFileSync(
    snapFile,
    JSON.stringify({
      fetched_at: "2026-10-15T12:00:00+05:30",
      sources: [{ name: "nse", state: "ok", detail: "" }],
      ipos: [{ ipo_id: "legacy", gmp: { median: 99 } }],
    }),
  );

  const cliCalls = [];
  const app = createApp({
    snapshotFile: snapFile,
    runCli: async (args) => {
      cliCalls.push(args);
      if (args[0] === "live") {
        return {
          schema_version: CACHE_VERSION,
          fetched_at: "2026-12-12T12:00:00+05:30",
          sources: [
            { name: "nse", state: "ok", detail: "" },
            { name: "chittorgarh", state: "ok", detail: "" },
          ],
          model: { message: null, version: "v2" },
          history_note: null,
          ipos: [{ ipo_id: "fresh", company: "Fresh Co", model: { p50: 8.5 } }],
        };
      }
      if (args[0] === "history") {
        return [{ ipo_id: "h1", company: "Hist Co", gmp_last: 10, gmp_pct_last: 5, list_open_gain_pct: 12 }];
      }
      return { checks: [] };
    },
  });

  await withServer(app, async (baseUrl) => {
    const dashRes = await fetch(`${baseUrl}/api/dashboard`);
    const dash = await dashRes.json();
    assert.equal(dash.mode, "cache");
    assert.equal(dash.cache_version, CACHE_VERSION);
    assert.equal(cliCalls.length, 1);
    assert.equal(dash.ipos[0].ipo_id, "fresh");
    assert.equal(JSON.stringify(dash).toLowerCase().includes("gmp"), false);

    // Second request uses the now-valid v2 snapshot without invoking CLI again.
    const cachedRes = await fetch(`${baseUrl}/api/dashboard`);
    const cached = await cachedRes.json();
    assert.equal(cached.mode, "snapshot");
    assert.equal(cliCalls.length, 1);

    const histRes = await fetch(`${baseUrl}/api/history`);
    const hist = await histRes.json();
    assert.equal(hist.rows.length, 1);
    assert.equal("gmp_last" in hist.rows[0], false);
    assert.equal("gmp_pct_last" in hist.rows[0], false);
    assert.equal(JSON.stringify(hist).toLowerCase().includes("gmp"), false);
  });

  const scrubbed = scrubLegacyGmp({ sources: [{ source: "gmp" }, { source: "nse" }], gmp: 10 });
  assert.deepEqual(scrubbed, { sources: [{ source: "nse" }] });
});

test("GUI server coalesces simultaneous refreshes, handles failing doctor JSON, and preserves stale fallback", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ipo-gui-harden-"));
  const snapFile = path.join(dir, "dashboard.json");
  let resolveRefresh;
  let refreshCount = 0;
  let failRefresh = false;

  const app = createApp({
    snapshotFile: snapFile,
    runCli: async (args) => {
      if (args[0] === "fetch") {
        refreshCount += 1;
        if (failRefresh) {
          const err = new Error("GET https://api.telegram.org/bot12345:SECRET/sendMessage timed out");
          err.statusCode = 503;
          throw err;
        }
        await new Promise((r) => {
          resolveRefresh = r;
        });
        return {
          contract_version: CACHE_VERSION,
          schema_version: CACHE_VERSION,
          fetched_at: "2026-10-15T12:00:00+05:30",
          sources: [{ name: "nse", state: "ok", detail: "" }],
          model: { message: null, version: "v2" },
          model_status: { available: true, status: "ready", version: "v2", trained_at: null, n_rows: 10, reason: null, message: null, unused_stages: {} },
          cache: { state: "live", mode: "refresh", stale: false, age_seconds: 0.0 },
          diagnostics: {},
          history_note: null,
          ipos: [{ ipo_id: "acme", company: "Acme Ltd", symbol: "ACME", status: "open", market: "IN_MAIN", issue: {}, subs: [], sources: ["nse"], provenance: { market: "nse" } }],
        };
      }
      if (args[0] === "doctor") {
        return {
          contract_version: CACHE_VERSION,
          schema_version: CACHE_VERSION,
          ok: false,
          checks: [{ name: "model", result: "fail", detail: "not trained", fix: "ipo train" }],
          sources: [{ name: "nse", state: "ok", ok: true, latency_ms: 10, detail: "ok", parser_failures: 0 }],
          diagnostics: { snapshots: { rows: 2 } },
        };
      }
      if (args[0] === "show") {
        return {
          contract_version: CACHE_VERSION,
          schema_version: CACHE_VERSION,
          ipo_id: "acme",
          company: "Acme Ltd",
          market: "IN_MAIN",
          status: "open",
          issue: {},
          subs: [],
          sources: ["nse"],
          provenance: { market: "nse" },
        };
      }
      if (args[0] === "timeline") {
        return {
          contract_version: CACHE_VERSION,
          schema_version: CACHE_VERSION,
          ipo_id: "acme",
          company: "Acme Ltd",
          reading_count: 1,
          readings: [{ category: "sub_total", value: 2.0, unit: "x" }],
          coverage_gaps: [],
          stale: false,
          generated_at: "2026-10-15T12:00:00+05:30",
        };
      }
      if (args[0] === "model") {
        return {
          contract_version: CACHE_VERSION,
          schema_version: CACHE_VERSION,
          available: false,
          status: "missing",
          version: null,
          trained_at: null,
          n_rows: null,
          reason: "not trained",
          message: "not trained",
          unused_stages: {},
        };
      }
      throw new Error(`unexpected cli args: ${args.join(" ")}`);
    },
  });

  await withServer(app, async (baseUrl) => {
    const p1 = fetch(`${baseUrl}/api/dashboard?refresh=1`).then((r) => r.json());
    const p2 = fetch(`${baseUrl}/api/ipos?refresh=1`).then((r) => r.json());
    await new Promise((r) => setTimeout(r, 20));
    resolveRefresh();
    const [d1, d2] = await Promise.all([p1, p2]);
    assert.equal(refreshCount, 1);
    assert.equal(d1.ipos[0].ipo_id, "acme");
    assert.equal(d2.ipos[0].ipo_id, "acme");

    failRefresh = true;
    const staleRes = await fetch(`${baseUrl}/api/dashboard?refresh=1`);
    assert.equal(staleRes.status, 200);
    const staleBody = await staleRes.json();
    assert.equal(staleBody.mode, "stale_fallback");
    assert.equal(staleBody.cache.stale, true);
    assert.equal(staleBody.cache.stale_reason.includes("12345:SECRET"), false);
    assert.equal(staleBody.cache.stale_reason.includes("[REDACTED]"), true);

    const docRes = await fetch(`${baseUrl}/api/doctor`);
    assert.equal(docRes.status, 200);
    const doc = await docRes.json();
    assert.equal(doc.ok, false);

    const health = await fetch(`${baseUrl}/api/health`).then((r) => r.json());
    assert.equal(health.ok, false);

    const detail = await fetch(`${baseUrl}/api/ipos/acme`).then((r) => r.json());
    assert.equal(detail.ipo_id, "acme");

    const tl = await fetch(`${baseUrl}/api/ipos/acme/timeline`).then((r) => r.json());
    assert.equal(tl.reading_count, 1);

    const mdl = await fetch(`${baseUrl}/api/model`).then((r) => r.json());
    assert.equal(mdl.status, "missing");
  });
});

test("GUI bridge matches real Python CLI JSON contracts on shared isolated fixture", async () => {
  const venvIpo = path.resolve(process.cwd(), "..", ".venv", "bin", "ipo");
  if (!fs.existsSync(venvIpo)) return;

  const { execFileSync } = await import("node:child_process");
  const rootDir = path.resolve(process.cwd(), "..");
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ipo-parity-"));
  const cfgDir = path.join(dir, "cfg");
  const cacheDir = path.join(cfgDir, "live-cache");
  fs.mkdirSync(cacheDir, { recursive: true });
  fs.writeFileSync(
    path.join(cacheDir, "merged.json"),
    JSON.stringify({
      schema_version: 2,
      contract_version: 2,
      fetched_at: "2099-01-01T12:00:00+05:30",
      ipos: [
        {
          ipo_id: "parity co",
          market: "IN_MAIN",
          company: "Parity Co Limited",
          symbol: "PARITY",
          status: "open",
          open_date: "2099-01-01",
          close_date: "2099-01-03",
          listing_date: "2099-01-08",
          price_low: 100.0,
          price_high: 105.0,
          lot_size: 14,
          issue_size_m: 1200.0,
          fresh_issue_pct: 100.0,
          sub: {
            sub_total: { value: 3.4, source: "nse", fetched_at: "2099-01-01T12:00:00+05:30", note: "", unit: "x" },
          },
          sub_by_day: {},
          listing: {},
          warnings: [],
          sources: ["nse"],
          provenance: { market: "nse", "sub.sub_total": "nse" },
        },
      ],
      quarantined_aliases: [],
      source_metrics: { nse: { ok: true, latency_ms: 5.0, row_count: 1, parser_failures: 0 } },
    }),
  );

  const savedConfigEnv = process.env.IPO_RADAR_CONFIG;
  const savedBinEnv = process.env.IPO_BIN;
  process.env.IPO_RADAR_CONFIG = cfgDir;
  process.env.IPO_BIN = venvIpo;
  try {
    const cliEnv = { ...process.env, IPO_RADAR_CONFIG: cfgDir, IPO_RADAR_ROOT: rootDir, NO_COLOR: "1", HTTP_PROXY: "http://127.0.0.1:9", HTTPS_PROXY: "http://127.0.0.1:9" };
    const cliLive = JSON.parse(execFileSync(venvIpo, ["live", "--json"], { cwd: rootDir, env: cliEnv, encoding: "utf8" }));
    const cliShow = JSON.parse(execFileSync(venvIpo, ["show", "PARITY", "--json"], { cwd: rootDir, env: cliEnv, encoding: "utf8" }));
    const cliTimeline = JSON.parse(execFileSync(venvIpo, ["timeline", "PARITY", "--json"], { cwd: rootDir, env: cliEnv, encoding: "utf8" }));

    const runReal = async (args) => {
      try {
        const out = execFileSync(venvIpo, args, { cwd: rootDir, env: cliEnv, encoding: "utf8" });
        return JSON.parse(out);
      } catch (err) {
        const parsed = err.stdout ? JSON.parse(String(err.stdout)) : null;
        if (args[0] === "doctor" && parsed && Array.isArray(parsed.checks)) return parsed;
        throw err;
      }
    };

    const app = createApp({ runCli: runReal, snapshotFile: path.join(dir, "gui-snap.json") });
    await withServer(app, async (baseUrl) => {
      const guiList = await fetch(`${baseUrl}/api/ipos`).then((r) => r.json());
      const guiDetail = await fetch(`${baseUrl}/api/ipos/PARITY`).then((r) => r.json());
      const guiTimeline = await fetch(`${baseUrl}/api/ipos/PARITY/timeline`).then((r) => r.json());

      assert.equal(guiList.ipos[0].ipo_id, cliLive.ipos[0].ipo_id);
      assert.deepEqual(guiList.ipos[0].subs, cliLive.ipos[0].subs);
      assert.deepEqual(guiList.ipos[0].provenance, cliLive.ipos[0].provenance);
      assert.deepEqual(guiDetail.issue, cliShow.issue);
      assert.deepEqual(guiDetail.provenance, cliShow.provenance);
      assert.equal(guiTimeline.ipo_id, cliTimeline.ipo_id);
      assert.equal(guiTimeline.reading_count, cliTimeline.reading_count);
    });
  } finally {
    if (savedConfigEnv === undefined) delete process.env.IPO_RADAR_CONFIG;
    else process.env.IPO_RADAR_CONFIG = savedConfigEnv;
    if (savedBinEnv === undefined) delete process.env.IPO_BIN;
    else process.env.IPO_BIN = savedBinEnv;
  }
});
