import { useEffect, useRef, useState } from "react";
import { ApiError, getConfig, getHealth, search, SearchResponse } from "./api";
import { DICTS, I18nContext, initialLocale, Locale, saveLocale } from "./i18n";
import EmptyState from "./components/EmptyState";
import ResultCard, { SkeletonCard } from "./components/ResultCard";
import SearchForm, { MAX_LEN, MIN_LEN } from "./components/SearchForm";
import { ChatIcon, LogoIcon } from "./components/icons";

// runtime value from /api/config; the build-time variable is only a fallback
const BUILD_FEEDBACK_URL: string | undefined = import.meta.env.VITE_FEEDBACK_URL || undefined;
const REPO_URL = "https://github.com/Mekr0t/FCCR";

export default function App() {
  const [locale, setLocale] = useState<Locale>(initialLocale);
  const t = DICTS[locale];
  const [query, setQuery] = useState("");
  const [lang, setLang] = useState("");
  const [languages, setLanguages] = useState<string[]>([]);
  const [poolSize, setPoolSize] = useState<number | null>(null);
  const [loading, setLoading] = useState(false);
  // store the error as a key so it is re-rendered in the current UI language
  const [error, setError] = useState<{ status: number | null } | null>(null);
  const [data, setData] = useState<SearchResponse | null>(null);
  const [tookMs, setTookMs] = useState<number | null>(null);
  const [feedbackUrl, setFeedbackUrl] = useState<string | undefined>(BUILD_FEEDBACK_URL);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    document.documentElement.lang = t.htmlLang;
    saveLocale(locale);
  }, [locale, t.htmlLang]);

  useEffect(() => {
    document.title = t.title;
  }, [t.title]);

  useEffect(() => {
    getConfig()
      .then((c) => {
        setFeedbackUrl(c.feedback_url || BUILD_FEEDBACK_URL);
        if (c.n) setPoolSize((p) => p ?? c.n);
      })
      .catch(() => undefined);
  }, []);

  useEffect(() => {
    getHealth()
      .then((h) => {
        setLanguages(h.languages);
        if (h.n) setPoolSize(h.n);
      })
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
      setError({ status: e instanceof ApiError ? e.status : null });
    } finally {
      if (abortRef.current === ctrl) setLoading(false);
    }
  }

  function errorText(status: number | null): string {
    if (status === null) return t.errors.network;
    if (status === 422) return t.errors.e422;
    if (status === 429) return t.errors.e429;
    if (status === 503) return t.errors.e503;
    return t.errors.other(status);
  }

  const searched = data !== null || error !== null || loading;
  const lead = poolSize
    ? t.leadPool(new Intl.NumberFormat(t.numberLocale).format(poolSize), languages.length || null)
    : t.leadPlain;

  return (
    <I18nContext.Provider value={t}>
      <div className="page">
        <header className="hero">
          <div className="topbar">
            <div className="brand">
              <span className="logo">
                <LogoIcon width={28} height={28} />
              </span>
              <span className="brand-tag">{t.tag}</span>
            </div>
            <div className="langsw" role="group" aria-label={t.switchLabel}>
              {(["en", "sk"] as Locale[]).map((l) => (
                <button
                  key={l}
                  type="button"
                  lang={l}
                  aria-pressed={locale === l}
                  aria-label={`${l.toUpperCase()} – ${t.switchTo[l]}`}
                  title={t.switchTo[l]}
                  onClick={() => setLocale(l)}
                >
                  {l.toUpperCase()}
                </button>
              ))}
            </div>
          </div>
          <h1>{t.title}</h1>
          <p className="lead">{lead}</p>
        </header>

        <main>
          <SearchForm
            query={query}
            setQuery={setQuery}
            lang={lang}
            setLang={setLang}
            languages={languages}
            loading={loading}
            valid={valid}
            length={query.length}
            onSubmit={() => void run()}
          />

          <section aria-live="polite" aria-busy={loading} className="results">
            {loading && (
              <>
                <p className="status">{t.statusSearching}</p>
                <ol className="result-list">
                  {Array.from({ length: 4 }, (_, i) => (
                    <SkeletonCard key={i} />
                  ))}
                </ol>
              </>
            )}
            {error && (
              <p className="status error" role="alert">
                {errorText(error.status)}
              </p>
            )}
            {!loading && data && data.results.length === 0 && (
              <div className="status empty">
                <strong>{t.noResultsTitle}</strong>
                <span>{t.noResultsText}</span>
              </div>
            )}
            {!loading && data && data.results.length > 0 && (
              <>
                <h2 className="results-title">
                  {t.resultsTitle} <span className="count-badge">{data.results.length}</span>
                </h2>
                <ol className="result-list">
                  {data.results.map((r) => (
                    <ResultCard key={r.fact_check_id} r={r} />
                  ))}
                </ol>
              </>
            )}
          </section>

          {!searched && <EmptyState />}
        </main>

        <footer>
          <p>{t.footer}</p>
          <div className="foot-row">
            <a href={REPO_URL} target="_blank" rel="noopener noreferrer">
              {t.github}
            </a>
            {feedbackUrl && (
              <a className="feedback" href={feedbackUrl} target="_blank" rel="noopener noreferrer">
                <ChatIcon width={16} height={16} /> {t.feedback}
              </a>
            )}
            {data && tookMs !== null && !loading && (
              <span className="latency">
                {t.latency(tookMs, Math.round(data.timing_ms.encode), Math.round(data.timing_ms.search))}
              </span>
            )}
          </div>
        </footer>
      </div>
    </I18nContext.Provider>
  );
}
