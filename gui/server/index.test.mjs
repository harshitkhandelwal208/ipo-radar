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
