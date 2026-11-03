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

const SNAPSHOT_DIR = path.join(GUI_ROOT, ".cache");
const SNAPSHOT_FILE = path.join(SNAPSHOT_DIR, "dashboard.json");

function readSnapshot() {
  try {
    return JSON.parse(fs.readFileSync(SNAPSHOT_FILE, "utf8"));
  } catch {
    return null;
  }
}

function writeSnapshot(data) {
  try {
    fs.mkdirSync(SNAPSHOT_DIR, { recursive: true });
    fs.writeFileSync(SNAPSHOT_FILE, JSON.stringify(data));
  } catch {
    /* a read-only checkout still works, it just re-fetches */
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

const app = express();
app.disable("x-powered-by");

app.get("/api/meta", (_req, res) => {
  res.json({
    repo: REPO_ROOT,
    bin: IPO_BIN,
    config: process.env.IPO_RADAR_CONFIG || path.join(os.homedir(), ".config", "ipo-radar"),
  });
});

app.get("/api/dashboard", async (req, res, next) => {
  try {
    const refresh = req.query.refresh === "1";

    // Opening the GUI should not wait on six scraped sites. Serve the last good
    // snapshot instantly; the user can press "Fetch live" for a network refresh.
    if (!refresh) {
      const snapshot = readSnapshot();
      if (snapshot) return res.json({ ...snapshot, mode: "snapshot" });
    }

    const args = refresh ? ["fetch", "--no-alerts", "--json"] : ["live", "--json"];
    const data = await runIpo(args, { timeout: refresh ? 300_000 : 180_000 });
    writeSnapshot(data);
    res.json({ ...data, mode: refresh ? "refresh" : "cache" });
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
    const rows = await runIpo(args, { timeout: 120_000 });
    res.json({ rows, limit });
  } catch (error) {
    next(error);
  }
});

app.get("/api/doctor", async (_req, res, next) => {
  try {
    const data = await runIpo(["doctor", "--json"]);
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

app.listen(PORT, "127.0.0.1", () => {
  console.log(`ipo-radar api  http://127.0.0.1:${PORT}`);
  console.log(`repo          ${REPO_ROOT}`);
  console.log(`cli           ${IPO_BIN}`);
  if (!fs.existsSync(dist)) console.log("web           dev mode (vite on :5173)");
});
