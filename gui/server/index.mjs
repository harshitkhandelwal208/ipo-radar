import express from "express";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import path from "node:path";
import fs from "node:fs";
import os from "node:os";
import { fileURLToPath } from "node:url";

const execFileAsync = promisify(execFile);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const GUI_ROOT = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(process.env.IPO_RADAR_ROOT || path.join(GUI_ROOT, ".."));
const PORT = Number(process.env.PORT || 8787);

const candidate = path.join(os.homedir(), ".local", "bin", "ipo");
const IPO_BIN = process.env.IPO_BIN || (fs.existsSync(candidate) ? candidate : "ipo");

export const CACHE_VERSION = 2;
const SNAPSHOT_DIR = path.join(GUI_ROOT, ".cache");
const SNAPSHOT_FILE = path.join(SNAPSHOT_DIR, "dashboard.json");

function isLegacyGmpKey(key) {
  const lower = String(key).toLowerCase();
  return lower.includes("gmp");
}

export function scrubLegacyGmp(value) {
  if (Array.isArray(value)) return value.map(scrubLegacyGmp);
  if (value && typeof value === "object") {
    const clean = {};
    for (const [k, v] of Object.entries(value)) {
      if (isLegacyGmpKey(k)) continue;
      if (k === "sources" && Array.isArray(v)) {
        clean[k] = v.filter((src) => src?.source !== "gmp");
        continue;
      }
      clean[k] = scrubLegacyGmp(v);
    }
    return clean;
  }
  return value;
}

export function isValidSnapshot(data) {
  if (!data || typeof data !== "object" || Array.isArray(data)) return false;
  if (data.cache_version !== CACHE_VERSION || data.schema_version !== CACHE_VERSION) return false;
  if (!Array.isArray(data.ipos)) return false;
  if (Array.isArray(data.sources) && data.sources.some((s) => s?.source === "gmp")) return false;
  return !data.ipos.some(
    (ipo) =>
      ipo &&
      typeof ipo === "object" &&
      ("gmp" in ipo || (ipo.model && typeof ipo.model === "object" && "baseline_gmp_pct" in ipo.model)),
  );
}

export function readSnapshot(snapshotFile = SNAPSHOT_FILE) {
  try {
    const parsed = JSON.parse(fs.readFileSync(snapshotFile, "utf8"));
    return isValidSnapshot(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

export function writeSnapshot(data, snapshotFile = SNAPSHOT_FILE) {
  try {
    fs.mkdirSync(path.dirname(snapshotFile), { recursive: true });
    const clean = scrubLegacyGmp(data);
    const versioned = { ...clean, cache_version: CACHE_VERSION, schema_version: CACHE_VERSION };
    fs.writeFileSync(snapshotFile, JSON.stringify(versioned));
    return versioned;
  } catch {
    /* a read-only checkout still works, it just re-fetches */
    return scrubLegacyGmp(data);
  }
}

const MARKETS = new Set(["in_main", "in_sme", "us", "hk", "other"]);
const SORTS = new Set(["date", "gain", "subscription", "size", "name"]);

async function runIpo(args, { timeout = 240_000 } = {}) {
  try {
    const { stdout } = await execFileAsync(IPO_BIN, args, {
      cwd: REPO_ROOT,
      timeout,
      maxBuffer: 64 * 1024 * 1024,
      env: { ...process.env, IPO_RADAR_ROOT: REPO_ROOT, NO_COLOR: "1" },
    });
    const text = stdout.trim();
    if (!text) throw new Error("ipo returned no output");
    return JSON.parse(text);
  } catch (error) {
    const stderr = typeof error?.stderr === "string" ? error.stderr.trim() : "";
    const detail = stderr || error?.message || "ipo command failed";
    const wrapped = new Error(detail);
    wrapped.code = error?.code;
    throw wrapped;
  }
}

export function createApp({ runCli = runIpo, snapshotFile = SNAPSHOT_FILE } = {}) {
  const app = express();
  app.disable("x-powered-by");

  app.get("/api/meta", (_req, res) => {
    res.json({
      repo: REPO_ROOT,
      bin: IPO_BIN,
      config: process.env.IPO_RADAR_CONFIG || path.join(os.homedir(), ".config", "ipo-radar"),
      cache_version: CACHE_VERSION,
    });
  });

  app.get("/api/dashboard", async (req, res, next) => {
    try {
      const refresh = req.query.refresh === "1";

      // Opening the GUI should not wait on network scrapers. Serve the last good
      // versioned snapshot instantly; the user can press "Fetch live" for a refresh.
      if (!refresh) {
        const snapshot = readSnapshot(snapshotFile);
        if (snapshot) return res.json({ ...snapshot, mode: "snapshot" });
      }

      const args = refresh ? ["fetch", "--no-alerts", "--json"] : ["live", "--json"];
      const data = await runCli(args, { timeout: refresh ? 300_000 : 180_000 });
      const versioned = writeSnapshot(data, snapshotFile);
      res.json({ ...versioned, mode: refresh ? "refresh" : "cache" });
    } catch (error) {
      next(error);
    }
  });

  app.get("/api/history", async (req, res, next) => {
    try {
      const args = ["history", "--json"];
      const market = String(req.query.market || "").toLowerCase();
      if (MARKETS.has(market)) args.push("--market", market);
      const sort = String(req.query.sort || "").toLowerCase();
      if (SORTS.has(sort)) args.push("--sort", sort);
      const search = String(req.query.search || "").trim();
      if (search) args.push("--search", search);
      const since = String(req.query.since || "").trim();
      if (/^\d{4}-\d{2}-\d{2}$/.test(since)) args.push("--since", since);
      const requested = Number(req.query.limit || 100);
      const limit = Math.min(1000, Math.max(1, Number.isFinite(requested) ? Math.floor(requested) : 100));
      args.push("--limit", String(limit));
      const rows = scrubLegacyGmp(await runCli(args, { timeout: 120_000 }));
      res.json({ rows, limit });
    } catch (error) {
      next(error);
    }
  });

  app.get("/api/doctor", async (_req, res, next) => {
    try {
      const data = scrubLegacyGmp(await runCli(["doctor", "--json"]));
      res.json(data);
    } catch (error) {
      next(error);
    }
  });

  const dist = path.join(GUI_ROOT, "dist");
  if (fs.existsSync(dist)) {
    app.use(express.static(dist, { index: false, maxAge: "1h" }));
    app.get("*", (req, res, next) => {
      if (req.path.startsWith("/api/")) return next();
      res.sendFile(path.join(dist, "index.html"));
    });
  }

  app.use((error, _req, res, _next) => {
    const message = error instanceof Error ? error.message : "Unknown error";
    res.status(500).json({
      error: message,
      hint: "Run `ipo doctor` in a terminal. The GUI needs the ipo CLI and its data files.",
    });
  });

  return app;
}

const isEntrypoint = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isEntrypoint) {
  const app = createApp();
  app.listen(PORT, "127.0.0.1", () => {
    console.log(`ipo-radar api  http://127.0.0.1:${PORT}`);
    console.log(`repo          ${REPO_ROOT}`);
    console.log(`cli           ${IPO_BIN}`);
    if (!fs.existsSync(distPathForLog())) console.log("web           dev mode (vite on :5173)");
  });
}

function distPathForLog() {
  return path.join(GUI_ROOT, "dist");
}
