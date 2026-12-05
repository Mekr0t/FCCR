export interface Result {
  rank: number;
  fact_check_id: number;
  score: number;
  date: string | null;
  url: string | null;
  lang: string | null;
}

export interface SearchResponse {
  results: Result[];
  timing_ms: { encode: number; search: number };
}

export interface Health {
  ok: boolean;
  n: number;
  model: string;
  languages: string[];
}

export interface Config {
  feedback_url: string | null;
  n: number;
  model: string;
}

export async function getConfig(): Promise<Config> {
  const r = await fetch("/api/config");
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

export async function getHealth(): Promise<Health> {
  const r = await fetch("/api/health");
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

export async function search(q: string, lang: string, signal?: AbortSignal): Promise<SearchResponse> {
  const params = new URLSearchParams({ q, k: "10" });
  if (lang) params.set("lang", lang);
  const r = await fetch(`/api/search?${params}`, { signal });
  if (r.status === 422) throw new Error("Dopyt musí mať 3 až 1000 znakov.");
  if (r.status === 429) throw new Error("Príliš veľa dopytov za minútu. Počkajte chvíľu a skúste to znova.");
  if (r.status === 503) throw new Error("Server je momentálne vyťažený. Skúste to prosím o chvíľu.");
  if (!r.ok) throw new Error(`Server vrátil chybu (HTTP ${r.status}). Skúste to prosím neskôr.`);
  return r.json();
}
