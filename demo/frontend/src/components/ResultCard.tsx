import type { Result } from "../api";
import { useT } from "../i18n";
import { domainOf, formatDate, langName } from "../lang";
import { ExternalIcon } from "./icons";
import ScoreMeter from "./ScoreMeter";

export default function ResultCard({ r }: { r: Result }) {
  const t = useT();
  const domain = domainOf(r.url);
  return (
    <li className="result">
      <span className="rank" aria-label={t.rankLabel(r.rank)}>
        {r.rank}
      </span>
      <div className="result-body">
        <div className="result-top">
          <h3 className="domain">{domain ?? t.unknownSource}</h3>
          <div className="pills">
            <span className="pill">{formatDate(t, r.date)}</span>
            <span className="pill pill-lang" title={t.langTitle}>
              {langName(t, r.lang)}
            </span>
            <span className="pill pill-id">ID {r.fact_check_id}</span>
          </div>
        </div>
        <ScoreMeter score={r.score} />
        {r.url ? (
          <a className="open" href={r.url} target="_blank" rel="noopener noreferrer">
            {t.openCheck} <ExternalIcon width={16} height={16} />
          </a>
        ) : (
          <span className="nolink">{t.noLink}</span>
        )}
      </div>
    </li>
  );
}

export function SkeletonCard() {
  return (
    <li className="result skeleton" aria-hidden="true">
      <span className="rank sk-block" />
      <div className="result-body">
        <div className="sk-line" style={{ width: "40%", height: 18 }} />
        <div className="sk-line" style={{ width: "70%" }} />
        <div className="sk-line" style={{ width: "100%", height: 8 }} />
      </div>
    </li>
  );
}
