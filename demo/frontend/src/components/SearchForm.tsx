import { FormEvent, KeyboardEvent } from "react";
import { useT } from "../i18n";
import { langName } from "../lang";
import { SearchIcon, Spinner } from "./icons";

export const MIN_LEN = 3;
export const MAX_LEN = 1000;


interface Props {
  query: string;
  setQuery: (v: string) => void;
  lang: string;
  setLang: (v: string) => void;
  languages: string[];
  loading: boolean;
  valid: boolean;
  length: number;
  onSubmit: () => void;
}

export default function SearchForm(p: Props) {
  const t = useT();
  function submit(e: FormEvent) {
    e.preventDefault();
    p.onSubmit();
  }
  function onKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      p.onSubmit();
    }
  }
  const over = p.length > MAX_LEN * 0.9;
  return (
    <form onSubmit={submit} className="search">
      <label htmlFor="q" className="field-label">
        {t.queryLabel}
      </label>
      <div className="ta-wrap">
        <textarea
          id="q"
          value={p.query}
          onChange={(e) => p.setQuery(e.target.value)}
          onKeyDown={onKeyDown}
          rows={4}
          maxLength={MAX_LEN}
          placeholder={t.placeholder}
          aria-describedby="hint"
        />
        <span className={`count${over ? " count-warn" : ""}`}>
          {p.length}/{MAX_LEN}
        </span>
      </div>

      <div className="examples">
        <span className="examples-label">{t.tryLabel}</span>
        {t.examples.map((ex) => (
          <button key={ex} type="button" className="chip-btn" onClick={() => p.setQuery(ex)}>
            {ex}
          </button>
        ))}
      </div>

      <div className="controls">
        <div className="filter">
          <label htmlFor="lang" className="small-label">
            {t.langFilter}
          </label>
          <div className="select-wrap">
            <select id="lang" value={p.lang} onChange={(e) => p.setLang(e.target.value)}>
              <option value="">{t.allLanguages}</option>
              {p.languages.map((l) => (
                <option key={l} value={l}>
                  {langName(t, l)}
                </option>
              ))}
            </select>
          </div>
        </div>
        <button type="submit" className="primary" disabled={!p.valid || p.loading}>
          {p.loading ? <Spinner /> : <SearchIcon />}
          {p.loading ? t.searching : t.submit}
        </button>
      </div>
      <p className="hint" id="hint">
        {t.hint(MIN_LEN)}
      </p>
    </form>
  );
}
