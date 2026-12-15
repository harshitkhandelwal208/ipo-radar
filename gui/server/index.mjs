import express from "express";
import { execFile } from "node:child_process";
import crypto from "node:crypto";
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
export const CONTRACT_VERSION = 2;
const SNAPSHOT_DIR = path.join(GUI_ROOT, ".cache");
const SNAPSHOT_FILE = path.join(SNAPSHOT_DIR, "dashboard.json");

function isLegacyGmpKey(key) {
  const lower = String(key).toLowerCase();
  return lower.includes("gmp");
}

export function scrubText(value) {
  let out = String(value ?? "");
  out = out.replace(/(\/bot)([^/\s?]+)/g, "$1[REDACTED]");
  out = out.replace(/(Bearer\s+)([A-Za-z0-9._~+/=-]+)/gi, "$1[REDACTED]");
  out = out.replace(/([?&](?:token|key|secret|auth|password|topic|sig|signature)=)([^&\s]+)/gi, "$1[REDACTED]");
  const home = os.homedir();
  if (home && home !== "/") out = out.replaceAll(home, "~");
  return out;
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

export function snapshotAgeSeconds(snapshot, nowMs = Date.now()) {
  if (!snapshot?.fetched_at) return null;
  const parsedMs = Date.parse(snapshot.fetched_at);
  if (!Number.isFinite(parsedMs)) return null;
  return Math.max(0, Math.round(((nowMs - parsedMs) / 1000) * 10) / 10);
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
    const dir = path.dirname(snapshotFile);
    fs.mkdirSync(dir, { recursive: true });
    const clean = scrubLegacyGmp(data);
    const versioned = {
      ...clean,
      cache_version: CACHE_VERSION,
      schema_version: CACHE_VERSION,
      contract_version: CONTRACT_VERSION,
    };
    const tmp = path.join(dir, `.tmp.${process.pid}.${crypto.randomUUID().slice(0, 8)}.json`);
    fs.writeFileSync(tmp, JSON.stringify(versioned), "utf8");
    fs.renameSync(tmp, snapshotFile);
    return versioned;
  } catch {
    /* a read-only checkout still works, it just re-fetches */
    return scrubLegacyGmp(data);
  }
}

const MARKETS = new Set(["in_main", "in_sme", "us", "hk", "other"]);
const SORTS = new Set(["date", "gain", "subscription", "size", "name"]);

function parseJsonSafe(raw) {
  if (typeof raw !== "string" || !raw.trim()) return null;
  try {
    return JSON.parse(raw.trim());
  } catch {
    return null;
  }
}

async function runIpo(args, { timeout = 240_000 } = {}) {
  try {
    const { stdout } = await execFileAsync(IPO_BIN, args, {
      cwd: REPO_ROOT,
      timeout,
      maxBuffer: 64 * 1024 * 1024,
      env: { ...process.env, IPO_RADAR_ROOT: REPO_ROOT, NO_COLOR: "1" },
    });
    const parsed = parseJsonSafe(stdout);
    if (parsed === null) throw new Error("ipo returned invalid or empty JSON output");
    return parsed;
  } catch (error) {
    const parsed = parseJsonSafe(error?.stdout);
    if (parsed && typeof parsed === "object") {
      if (args[0] === "doctor" && Array.isArray(parsed.checks)) {
        return parsed;
      }
      if (typeof parsed.error === "string") {
        const wrapped = new Error(scrubText(parsed.error));
        wrapped.code = error?.code;
        wrapped.payload = scrubLegacyGmp(parsed);
        wrapped.statusCode =
          parsed.error_code === "not_found" ? 404 : parsed.error_code === "ambiguous_query" ? 409 : 503;
        throw wrapped;
      }
    }
    const stderr = typeof error?.stderr === "string" ? error.stderr.trim() : "";
    const detail = scrubText(stderr || error?.message || "ipo command failed");
    const wrapped = new Error(detail);
    wrapped.code = error?.code;
    throw wrapped;
  }
}

function matchIssueInSnapshot(snapshot, query) {
  const needle = String(query || "").trim().toLowerCase();
  if (!needle || !Array.isArray(snapshot?.ipos)) return null;
  const exact = snapshot.ipos.filter(
    (ipo) =>
      String(ipo.ipo_id || "").toLowerCase() === needle ||
      String(ipo.symbol || "").toLowerCase() === needle ||
      String(ipo.company || "").toLowerCase() === needle,
  );
  if (exact.length === 1) return exact[0];
  const partial = snapshot.ipos.filter(
    (ipo) =>
      String(ipo.ipo_id || "").toLowerCase().includes(needle) ||
      String(ipo.company || "").toLowerCase().includes(needle),
  );
  return partial.length === 1 ? partial[0] : null;
}

export function createApp({ runCli = runIpo, snapshotFile = SNAPSHOT_FILE } = {}) {
  const app = express();
  app.disable("x-powered-by");
  const inFlight = new Map();

  function coalesce(key, fn) {
    const existing = inFlight.get(key);
    if (existing) return existing;
    const promise = Promise.resolve().then(fn);
    const cleanup = () => {
      if (inFlight.get(key) === promise) inFlight.delete(key);
    };
    promise.then(cleanup, cleanup);
    inFlight.set(key, promise);
    return promise;
  }

  async function loadList({ refresh }) {
    if (!refresh) {
      const snapshot = readSnapshot(snapshotFile);
      if (snapshot) {
        const age = snapshotAgeSeconds(snapshot);
        return {
          ...snapshot,
          contract_version: CONTRACT_VERSION,
          schema_version: CACHE_VERSION,
          mode: "snapshot",
          cache: {
            state: snapshot.cache?.stale ? "stale" : "fresh",
            mode: "snapshot",
            stale: Boolean(snapshot.cache?.stale),
            age_seconds: age ?? snapshot.cache?.age_seconds ?? null,
            fetched_at: snapshot.fetched_at ?? snapshot.cache?.fetched_at ?? null,
            stale_reason: snapshot.cache?.stale_reason ?? null,
            cache_schema_version: CACHE_VERSION,
          },
        };
      }
    }

    const cliKey = refresh ? "list:refresh" : "list:live";
    const args = refresh ? ["fetch", "--no-alerts", "--json"] : ["live", "--json"];
    const timeout = refresh ? 300_000 : 180_000;
    try {
      const data = await coalesce(cliKey, () => runCli(args, { timeout }));
      const versioned = writeSnapshot(data, snapshotFile);
      const stale = Boolean(versioned?.cache?.stale);
      const mode = refresh ? (stale ? "stale_fallback" : "refresh") : stale ? "stale_fallback" : "cache";
      return { ...versioned, contract_version: CONTRACT_VERSION, schema_version: CACHE_VERSION, mode };
    } catch (error) {
      const snapshot = readSnapshot(snapshotFile);
      if (snapshot) {
        const age = snapshotAgeSeconds(snapshot);
        const reason = scrubText(error instanceof Error ? error.message : String(error));
        return {
          ...snapshot,
          contract_version: CONTRACT_VERSION,
          schema_version: CACHE_VERSION,
          mode: "stale_fallback",
          cache: {
            state: "stale",
            mode: "stale_fallback",
            stale: true,
            age_seconds: age,
            fetched_at: snapshot.fetched_at ?? null,
            stale_reason: reason,
            cache_schema_version: CACHE_VERSION,
          },
        };
      }
      throw error;
    }
  }

  app.get("/api/meta", (_req, res) => {
    res.json({
      repo: scrubText(REPO_ROOT),
      bin: scrubText(IPO_BIN),
      config: scrubText(process.env.IPO_RADAR_CONFIG || "~/.config/ipo-radar"),
      cache_version: CACHE_VERSION,
      contract_version: CONTRACT_VERSION,
    });
  });

  app.get("/api/dashboard", async (req, res, next) => {
    try {
      res.json(await loadList({ refresh: req.query.refresh === "1" }));
    } catch (error) {
      next(error);
    }
  });

  app.get("/api/ipos", async (req, res, next) => {
    try {
      res.json(await loadList({ refresh: req.query.refresh === "1" }));
    } catch (error) {
      next(error);
    }
  });

  app.get("/api/ipos/:id", async (req, res, next) => {
    const query = String(req.params.id || "").trim();
    try {
      const data = scrubLegacyGmp(await coalesce(`show:${query}`, () => runCli(["show", query, "--json"])));
      res.json({ contract_version: CONTRACT_VERSION, schema_version: CACHE_VERSION, ...data });
    } catch (error) {
      if (!error?.statusCode || error.statusCode >= 500) {
        const snapshot = readSnapshot(snapshotFile);
        const fallback = matchIssueInSnapshot(snapshot, query);
        if (fallback) {
          const reason = scrubText(error instanceof Error ? error.message : "live backend unavailable");
          return res.json({
            contract_version: CONTRACT_VERSION,
            schema_version: CACHE_VERSION,
            ...fallback,
            warnings: [...(fallback.warnings || []), `stale snapshot fallback: ${reason}`],
          });
        }
      }
      next(error);
    }
  });

  app.get("/api/ipos/:id/timeline", async (req, res, next) => {
    const query = String(req.params.id || "").trim();
    try {
      const data = scrubLegacyGmp(
        await coalesce(`timeline:${query}`, () => runCli(["timeline", query, "--json"])),
      );
      res.json({ contract_version: CONTRACT_VERSION, schema_version: CACHE_VERSION, ...data });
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
      const rows = scrubLegacyGmp(await coalesce(`history:${args.join(" ")}`, () => runCli(args, { timeout: 120_000 })));
      res.json({ rows, limit });
    } catch (error) {
      next(error);
    }
  });

  app.get("/api/doctor", async (_req, res, next) => {
    try {
      const data = scrubLegacyGmp(await coalesce("doctor", () => runCli(["doctor", "--json"])));
      res.json({ contract_version: CONTRACT_VERSION, schema_version: CACHE_VERSION, ...data });
    } catch (error) {
      next(error);
    }
  });

  app.get("/api/health", async (_req, res, next) => {
    try {
      const data = scrubLegacyGmp(await coalesce("doctor", () => runCli(["doctor", "--json"])));
      res.json({ contract_version: CONTRACT_VERSION, schema_version: CACHE_VERSION, ...data });
    } catch (error) {
      next(error);
    }
  });

  app.get("/api/model", async (_req, res, next) => {
    try {
      const data = scrubLegacyGmp(await coalesce("model", () => runCli(["model", "--json"])));
      res.json({ contract_version: CONTRACT_VERSION, schema_version: CACHE_VERSION, ...data });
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
    const status = Number.isInteger(error?.statusCode) ? error.statusCode : 500;
    const message = scrubText(error instanceof Error ? error.message : "Unknown error");
    const body = {
      ...(error?.payload && typeof error.payload === "object" ? error.payload : {}),
      contract_version: CONTRACT_VERSION,
      schema_version: CACHE_VERSION,
      error: message,
      hint: "Run `ipo doctor` in a terminal. The GUI needs the ipo CLI and its data files.",
    };
    res.status(status).json(body);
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
