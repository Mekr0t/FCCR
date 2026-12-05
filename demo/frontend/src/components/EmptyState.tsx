import { useT } from "../i18n";
import { LinkIcon, PasteIcon, SparkIcon } from "./icons";

const ICONS = [<PasteIcon />, <SparkIcon />, <LinkIcon />];

export default function EmptyState() {
  const t = useT();
  return (
    <section className="how" aria-labelledby="how-h">
      <h2 id="how-h">{t.howTitle}</h2>
      <ol className="steps">
        {t.steps.map((s, i) => (
          <li key={i} className="step">
            <span className="step-icon">{ICONS[i]}</span>
            <div>
              <strong>
                {i + 1}. {s.title}
              </strong>
              <p>{s.text}</p>
            </div>
          </li>
        ))}
      </ol>
      <p className="note">{t.anyLanguageNote}</p>
    </section>
  );
}
