import type { Dict } from "./i18n";

export function langName(t: Dict, code: string | null): string {
  if (!code) return t.unknownLang;
  return t.langNames[code] ?? code;
}

export function formatDate(t: Dict, d: string | null): string {
  if (!d) return t.unknownDate;
  const [y, m, day] = d.split("-");
  if (!y || !m || !day) return d;
  const dt = new Date(Date.UTC(Number(y), Number(m) - 1, Number(day)));
  if (isNaN(dt.getTime())) return d;
  return new Intl.DateTimeFormat(t.dateLocale, { day: "numeric", month: "numeric", year: "numeric", timeZone: "UTC" }).format(dt);
}

export function domainOf(url: string | null): string | null {
  if (!url) return null;
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return null;
  }
}

export function scoreLevel(t: Dict, score: number): { label: string; tone: "high" | "mid" | "low"; pct: number } {
  const pct = Math.max(0, Math.min(100, Math.round(((score - 0.7) / 0.25) * 100)));
  if (score >= 0.9) return { label: t.levels.high, tone: "high", pct };
  if (score >= 0.85) return { label: t.levels.mid, tone: "mid", pct };
  return { label: t.levels.low, tone: "low", pct };
}
