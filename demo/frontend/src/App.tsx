import { FormEvent, KeyboardEvent, useEffect, useRef, useState } from "react";
import { getConfig, getHealth, search, Result, SearchResponse } from "./api";

// runtime value from /api/config; the build-time variable is only a fallback
const BUILD_FEEDBACK_URL: string | undefined = import.meta.env.VITE_FEEDBACK_URL || undefined;
const MIN_LEN = 3;
const MAX_LEN = 1000;

function formatDate(d: string | null): string {
  if (!d) return "bez dátumu";
  const [y, m, day] = d.split("-");
  return `${Number(day)}. ${Number(m)}. ${y}`;
}

function ResultItem({ r }: { r: Result }) {
  const pct = Math.max(0, Math.min(100, Math.round(r.score * 100)));
  return (
    <li className="result">
      <span className="rank" aria-label={`Poradie ${r.rank}`}>
        {r.rank}
      </span>
      <div className="result-body">
        <div className="meta">
          <span className="score" title="Kosínusová podobnosť dopytu a fact-checku">
            skóre {r.score.toFixed(4)}
          </span>
          <span className="bar" role="presentation">
            <span className="bar-fill" style={{ width: `${pct}%` }} />
          </span>
        </div>
        <div className="meta secondary">
          <span>{formatDate(r.date)}</span>
          <span className="chip" title="Jazyk fact-checku">
            {r.lang ?? "jazyk neznámy"}
          </span>
          <span className="id">ID {r.fact_check_id}</span>
        </div>
        {r.url ? (
          <a className="open" href={r.url} target="_blank" rel="noopener noreferrer">
            Otvoriť fact-check
          </a>
        ) : (
          <span className="nolink">bez verejného odkazu</span>
        )}
      </div>
    </li>
  );
}

export default function App() {
  const [query, setQuery] = useState("");
  const [lang, setLang] = useState("");
  const [languages, setLanguages] = useState<string[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [data, setData] = useState<SearchResponse | null>(null);
  const [tookMs, setTookMs] = useState<number | null>(null);
  const [feedbackUrl, setFeedbackUrl] = useState<string | undefined>(BUILD_FEEDBACK_URL);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    getConfig()
      .then((c) => setFeedbackUrl(c.feedback_url || BUILD_FEEDBACK_URL))
      .catch(() => undefined);
  }, []);

  useEffect(() => {
    getHealth()
      .then((h) => setLanguages(h.languages))
      .catch(() => setLanguages([]));
  }, []);

  const trimmed = query.trim();
  const valid = trimmed.length >= MIN_LEN && trimmed.length <= MAX_LEN;

  async function run() {
    if (!valid || loading) return;
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setLoading(true);
    setError(null);
    const t0 = performance.now();
    try {
      const res = await search(trimmed, lang, ctrl.signal);
      setData(res);
      setTookMs(Math.round(performance.now() - t0));
    } catch (e) {
      if ((e as Error).name === "AbortError") return;
      setData(null);
      setError(e instanceof TypeError ? "Nepodarilo sa spojiť so serverom." : (e as Error).message);
    } finally {
      if (abortRef.current === ctrl) setLoading(false);
    }
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    void run();
  }

  function onKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      void run();
    }
  }

  return (
    <div className="page">
      <header>
        <h1>Vyhľadávanie overených tvrdení</h1>
        <p className="lead">
          Systém z projektu SemEval-2025 Task 7 (predmet NLP). Zadajte tvrdenie alebo príspevok z
          sociálnej siete v ľubovoľnom jazyku a zobrazí sa 10 najpodobnejších už overených tvrdení
          (fact-checkov). Výsledky sú odkazy na existujúce fact-checky; text fact-checkov sa z licenčných
          dôvodov nezobrazuje.
        </p>
      </header>

      <main>
        <form onSubmit={onSubmit} className="search">
          <label htmlFor="q">Tvrdenie alebo príspevok</label>
          <textarea
            id="q"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={onKeyDown}
            rows={4}
            maxLength={MAX_LEN}
            placeholder="Sem vložte text, napr. tvrdenie zo sociálnej siete…"
          />
          <div className="controls">
            <div className="filter">
              <label htmlFor="lang">Jazyk fact-checku</label>
              <select id="lang" value={lang} onChange={(e) => setLang(e.target.value)}>
                <option value="">všetky jazyky</option>
                {languages.map((l) => (
                  <option key={l} value={l}>
                    {l}
                  </option>
                ))}
              </select>
            </div>
            <span className="count" aria-live="off">
              {trimmed.length}/{MAX_LEN}
            </span>
            <button type="submit" disabled={!valid || loading}>
              {loading ? "Hľadám…" : "Hľadať"}
            </button>
          </div>
          <p className="hint">Enter odošle dopyt, Shift+Enter vloží nový riadok. Minimálne {MIN_LEN} znaky.</p>
        </form>

        <section aria-live="polite" aria-busy={loading} className="results">
          {loading && <p className="status">Hľadám najpodobnejšie fact-checky…</p>}
          {error && (
            <p className="status error" role="alert">
              {error}
            </p>
          )}
          {!loading && data && data.results.length === 0 && (
            <p className="status">Nenašli sa žiadne výsledky pre zvolený jazyk.</p>
          )}
          {data && data.results.length > 0 && (
            <>
              <ol className="result-list">
                {data.results.map((r) => (
                  <ResultItem key={r.fact_check_id} r={r} />
                ))}
              </ol>
              <p className="latency">
                Vyhľadávanie trvalo {tookMs} ms (kódovanie {Math.round(data.timing_ms.encode)} ms, hľadanie{" "}
                {Math.round(data.timing_ms.search)} ms).
              </p>
            </>
          )}
        </section>
      </main>

      <footer>
        <span>Demo pre vzdelávacie účely; skóre je kosínusová podobnosť, nie dôkaz pravdivosti.</span>
        {feedbackUrl && (
          <a href={feedbackUrl} target="_blank" rel="noopener noreferrer">
            Dať spätnú väzbu
          </a>
        )}
      </footer>
    </div>
  );
}
