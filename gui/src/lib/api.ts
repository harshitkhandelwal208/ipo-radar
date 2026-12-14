export interface Timeline {
  opens: string | null;
  closes: string | null;
  allotment: string | null;
  listing: string | null;
  today: string | null;
  phase: string;
}

export interface Issue {
  price_low: number | null;
  price_high: number | null;
  lot_size: number | null;
  min_retail: number | null;
  size_cr: number | null;
  fresh_pct: number | null;
  ofs_pct: number | null;
  ofs_cr: number | null;
}

export interface Sub {
  key: string;
  label: string;
  now: number | null;
  days: (number | null)[];
  pctile: number | null;
  pctile_n: number;
  source: string;
  fetched_at: string | null;
}

export interface Model {
  as_of?: string;
  p10: number | null;
  p50: number | null;
  p90: number | null;
  used: boolean;
  headline: number | null;
  median: number | null;
  reason: string | null;
  no_skill?: boolean;
  p_positive: number | null;
  close_p50: number | null;
  reliable?: boolean;
  drivers?: [string, number][];
  caveats?: string[];
  version?: string;
}

export interface Flag {
  level: string;
  text: string;
  label: string;
}

export interface Ipo {
  ipo_id: string;
  company: string;
  symbol: string;
  market: string;
  segment: string;
  status: string;
  as_of: string;
  timeline: Timeline;
  issue: Issue;
  subs: Sub[];
  model: Model | null;
  flags: Flag[];
  warnings: string[];
  sources: string[];
  historical_peers?: { stage: string; count: number; minimum_matches: number; criteria: string; reason: string | null; distribution: Record<string, number> | null; negative_count: number | null; negative_pct: number | null; subscription_percentile: number | null };
  summary: string;
}

export interface SourceState {
  name: string;
  state: string;
  detail: string;
  ok?: boolean | null;
  latency_ms?: number | null;
  row_count?: number | null;
  parser_failures?: number;
}

export interface CacheState {
  state: string;
  mode: string;
  stale: boolean;
  age_seconds: number | null;
  fetched_at: string | null;
  stale_reason: string | null;
  cache_schema_version?: number;
}

export interface ModelAvailability {
  available: boolean;
  status: string;
  version: string | null;
  trained_at: string | null;
  n_rows: number | null;
  reason: string | null;
  message: string | null;
  unused_stages: Record<string, string>;
}

export interface Dashboard {
  contract_version?: number;
  schema_version?: number;
  cache_version?: number;
  fetched_at: string;
  sources: SourceState[];
  model: { message: string | null; version: string | null };
  model_status?: ModelAvailability;
  cache?: CacheState;
  diagnostics?: Record<string, unknown>;
  history_note: string | null;
  ipos: Ipo[];
  alerts: unknown;
  mode?: "cache" | "refresh" | "snapshot" | "stale_fallback";
}

export interface HistoryRow {
  ipo_id: string;
  market: string;
  country: string;
  exchange: string;
  company: string;
  symbol: string | null;
  sector: string | null;
  open_date: string | null;
  close_date: string | null;
  listing_date: string | null;
  currency: string;
  price_low: number | null;
  price_high: number | null;
  issue_price: number | null;
  lot_size: number | null;
  issue_size_m: number | null;
  fresh_issue_pct: number | null;
  ofs_pct: number | null;
  sub_qib: number | null;
  sub_nii: number | null;
  sub_snii: number | null;
  sub_bnii: number | null;
  sub_retail: number | null;
  sub_employee: number | null;
  sub_shareholder: number | null;
  sub_total: number | null;
  list_open_gain_pct: number | null;
  list_high_gain_pct: number | null;
  list_low_gain_pct: number | null;
  list_close_gain_pct: number | null;
  [key: string]: string | number | null;
}

export interface DoctorCheck {
  name: string;
  result: string;
  detail: string;
  fix: string;
}

export interface Doctor {
  ok: boolean;
  checks: DoctorCheck[];
}

export interface Meta {
  repo: string;
  bin: string;
  config: string;
}

async function request<T>(url: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(url, { signal, headers: { Accept: "application/json" } });
  const body = (await response.json().catch(() => null)) as { error?: string } | null;
  if (!response.ok) throw new Error(body?.error || `Request failed (${response.status})`);
  return body as T;
}

export interface DemandTimeline {
  readings: { category: string; value: number | null; unit: string; provider: string; observed_at_utc: string | null; session_ist: string; age_seconds: number | null; missing: boolean; change: number | null }[];
  coverage_gaps: unknown[]; stale: boolean; source: string;
}

export const api = {
  timeline: (id: string, signal?: AbortSignal) => request<DemandTimeline>(`/api/ipos/${encodeURIComponent(id)}/timeline`, signal),
  dashboard: (refresh = false, signal?: AbortSignal) =>
    request<Dashboard>(`/api/dashboard${refresh ? "?refresh=1" : ""}`, signal),
  history: (
    params: { market?: string; sort?: string; search?: string; limit?: number },
    signal?: AbortSignal,
  ) => {
    const search = new URLSearchParams();
    if (params.market && params.market !== "all") search.set("market", params.market);
    if (params.sort) search.set("sort", params.sort);
    if (params.search) search.set("search", params.search);
    if (params.limit) search.set("limit", String(params.limit));
    return request<{ rows: HistoryRow[]; limit: number }>(`/api/history?${search}`, signal);
  },
  doctor: (signal?: AbortSignal) => request<Doctor>("/api/doctor", signal),
  meta: (signal?: AbortSignal) => request<Meta>("/api/meta", signal),
};
