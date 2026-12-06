import { scoreLevel } from "../lang";
import { useT } from "../i18n";
import { InfoIcon } from "./icons";

export default function ScoreMeter({ score }: { score: number }) {
  const t = useT();
  const lv = scoreLevel(t, score);
  return (
    <div className="meter">
      <div className="meter-head">
        <span className="meter-score">{score.toFixed(3)}</span>
        <span className={`tone tone-${lv.tone}`}>{lv.label}</span>
        <span className="info" tabIndex={0} role="img" aria-label={t.scoreInfo} data-tip={t.scoreInfoShort}>
          <InfoIcon width={15} height={15} />
        </span>
      </div>
      <div className="bar" role="presentation">
        <span className={`bar-fill fill-${lv.tone}`} style={{ width: `${Math.max(lv.pct, 3)}%` }} />
      </div>
    </div>
  );
}
