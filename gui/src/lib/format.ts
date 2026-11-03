import type { Gmp, Ipo, Issue, Model } from "./api";

const MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"];

const MINUS = "\u2212";

export function statusLabel(status: string): string {
  switch (status) {
    case "open":
      return "OPEN";
    case "listing_today":
      return "LISTS TODAY";
    case "upcoming":
      return "UPCOMING";
    case "closed":
      return "CLOSED";
    case "listed":
      return "LISTED";
    default:
      return status.toUpperCase();
  }
}

export function statusRank(status: string): number {
  switch (status) {
    case "open":
      return 0;
    case "listing_today":
      return 1;
    case "upcoming":
      return 2;
    case "closed":
      return 3;
    case "listed":
      return 4;
    default:
      return 5;
  }
}

export function marketLabel(market: string): string {
  switch (market) {
    case "IN_MAIN":
      return "MAIN";
    case "IN_SME":
      return "SME";
    case "US":
      return "US";
    case "HK":
      return "HK";
    case "OTHER":
      return "OTHER";
    default:
      return market;
  }
}

function clean(value: number): string {
  return String(value).replace("-", MINUS);
}

export function pct(value: number | null | undefined, digits = 0): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  const body = Number(value).toFixed(digits);
  return `${Number(value) > 0 ? "+" : ""}${clean(Number(body))}%`;
}

export function pctAbs(value: number | null | undefined, digits = 0): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return `${clean(Number(value.toFixed(digits)))}%`;
}

export function times(value: number | null | undefined, digits?: number): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  const fixed = digits ?? (Math.abs(value) >= 10 ? 1 : 2);
  return `${clean(Number(value.toFixed(fixed)))}x`;
}

export function rupees(value: number | null | undefined, signed = false): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  const body = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 2 }).format(Math.abs(value));
  const sign = value < 0 ? MINUS : signed && value > 0 ? "+" : "";
  return `${sign}₹${body}`;
}

export function crore(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return `₹${clean(Number(value.toFixed(digits)))} cr`;
}

export function millionToCrore(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return crore(value / 10, 0);
}

export function count(value: number): string {
  return new Intl.NumberFormat("en-IN").format(value);
}

export function dateShort(iso: string | null | undefined, withYear = false): string {
  if (!iso) return "—";
  const raw = iso.slice(0, 10);
  const [year, month, day] = raw.split("-");
  const index = Number(month) - 1;
  if (!year || !day || index < 0 || index > 11) return "—";
  return `${day} ${MONTHS[index]}${withYear ? ` ${year.slice(2)}` : ""}`;
}

export function dateLong(iso: string | null | undefined): string {
  if (!iso) return "—";
  const raw = iso.slice(0, 10);
  const [year, month, day] = raw.split("-");
  const index = Number(month) - 1;
  if (!year || !day || index < 0 || index > 11) return "—";
  return `${day} ${MONTHS[index]} ${year}`;
}

export function istTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "—";
  return `${new Intl.DateTimeFormat("en-GB", {
    timeZone: "Asia/Kolkata",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  }).format(date)} IST`;
}

export function istClock(date: Date): string {
  return `${new Intl.DateTimeFormat("en-GB", {
    timeZone: "Asia/Kolkata",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  }).format(date)} IST`;
}

export function istStamp(date: Date): string {
  const text = new Intl.DateTimeFormat("en-GB", {
    timeZone: "Asia/Kolkata",
    weekday: "short",
    day: "2-digit",
    month: "short",
    year: "numeric",
  })
    .format(date)
    .toUpperCase()
    .replace(/,/g, "");
  return text;
}

export function ageShort(iso: string | null | undefined, now = Date.now()): string {
  if (!iso) return "—";
  const time = new Date(iso).getTime();
  if (Number.isNaN(time)) return "—";
  const minutes = Math.max(0, Math.floor((now - time) / 60_000));
  if (minutes < 1) return "NOW";
  if (minutes < 60) return `${minutes}M`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours}H`;
  return `${Math.floor(hours / 24)}D`;
}

export function subTotal(ipo: Ipo): number | null {
  return ipo.subs.find((sub) => sub.key === "sub_total")?.now ?? null;
}

export function gmpPct(gmp: Gmp | null | undefined, issue: Issue | null | undefined): number | null {
  if (!gmp) return null;
  if (gmp.pct_of_top !== null && gmp.pct_of_top !== undefined) return gmp.pct_of_top;
  if (gmp.median !== null && gmp.median !== undefined && issue?.price_high) {
    return (gmp.median / issue.price_high) * 100;
  }
  return null;
}

export function modelValue(model: Model | null | undefined): number | null {
  if (!model) return null;
  if (model.headline !== null && model.headline !== undefined) return model.headline;
  return model.p50 ?? null;
}

export function driverLabel(key: string): string {
  return key
    .replace(/^log_/, "")
    .replace(/_/g, " ")
    .replace(/\bsub\b/g, "SUB")
    .replace(/\bgmp\b/g, "GMP")
    .replace(/\bidx\b/g, "IDX")
    .toUpperCase();
}

export function shortName(company: string, max = 22): string {
  if (company.length <= max) return company;
  return `${company.slice(0, max - 1).trimEnd()}…`;
}

export function todayIST(): string {
  return new Intl.DateTimeFormat("en-CA", {
    timeZone: "Asia/Kolkata",
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
  }).format(new Date());
}
